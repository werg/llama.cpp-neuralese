#!/usr/bin/env python3
"""Convert Shared-Basis LoRA (U, V) basis files and/or per-site core (C) files to GGUF.

Supports:
  1. Basis conversion: exports `adapter.type = "shared_basis"` GGUF containing `<gguf_weight>.lora_a`
     (= V^T, shape [r_r, in_dim] in PyTorch / [in_dim, r_r] in GGML), `<gguf_weight>.lora_b`
     (= U, shape [out_dim, r_l] in PyTorch / [r_l, out_dim] in GGML), and optional `<gguf_weight>.lora_c`
     (= C, shape [r_l, r_r] in PyTorch / [r_r, r_l] in GGML).
  2. Core-only conversion (`--cores-only`): exports `<gguf_weight>.lora_c` GGUF for dynamic
     per-request `shared_basis_cores` dispatch (note: llama-server and wllama also load raw
     `.safetensors` core files directly with zero conversion!).

Accepts both unfused (`layers.L.self_attn.q_proj.{U,V,C}`) and SGLang fused
(`layers.L.self_attn.qkv_proj.{U,V,C}` + `layout_json`, `layers.L.feed_forward.gate_up_proj.{U,V,C}`)
safetensors inputs as well as direct GGUF tensor names (`blk.L.attn_q.weight.{U,V,C}`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

# Allow importing vendored gguf-py
_HERE = Path(__file__).resolve().parent
_GGUF_PY = _HERE / "gguf-py"
if _GGUF_PY.is_dir() and str(_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY))

import gguf  # noqa: E402

_HF_LAYER_RE = re.compile(r"^(?:port\.hf\.)?(?:model\.)?layers\.(\d+)\.(.+?)(?:\.weight)?$")

_HF_TO_GGUF = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.out_proj": "attn_output",
    "self_attn.o_proj": "attn_output",
    "self_attn.gate": "attn_gate",
    "self_attn.gate_proj": "attn_gate",
    "conv.in_proj": "shortconv.in_proj",
    "shortconv.in_proj": "shortconv.in_proj",
    "conv.out_proj": "shortconv.out_proj",
    "shortconv.out_proj": "shortconv.out_proj",
    "feed_forward.w1": "ffn_gate",
    "mlp.gate_proj": "ffn_gate",
    "feed_forward.w3": "ffn_up",
    "mlp.up_proj": "ffn_up",
    "feed_forward.w2": "ffn_down",
    "mlp.down_proj": "ffn_down",
}


def map_target_to_gguf(name: str) -> str:
    if name.startswith("blk."):
        return name if name.endswith(".weight") else f"{name}.weight"
    m = _HF_LAYER_RE.fullmatch(name)
    if m is None:
        return name if name.endswith(".weight") else f"{name}.weight"
    layer, sub = m.group(1), m.group(2)
    mapped = _HF_TO_GGUF.get(sub)
    if mapped is None:
        raise ValueError(f"Unsupported shared-basis target module: {name}")
    return f"blk.{layer}.{mapped}.weight"


def _load_safetensors_numpy(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    from safetensors import safe_open
    import torch

    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = dict(handle.metadata() or {})
        for k in handle.keys():
            tensors[k] = handle.get_tensor(k).detach().to(torch.float32).contiguous().numpy()
    return tensors, meta


def convert_shared_basis(
    basis_path: str | Path,
    out_path: str | Path,
    *,
    arch: str = "lfm3",
    alpha: float = 0.0,
    cores_path: str | Path | None = None,
    out_type: str = "f32",
) -> Path:
    """Export a Shared-Basis LoRA `(U, V[, C])` safetensors file into GGUF."""
    tensors, meta = _load_safetensors_numpy(Path(basis_path))
    layout = json.loads(meta["layout_json"]) if meta.get("layout_json") else None

    core_tensors: dict[str, np.ndarray] = {}
    if cores_path is not None:
        core_tensors, _ = _load_safetensors_numpy(Path(cores_path))

    # Unpack fused modules if layout_json is present
    u_by_gguf: dict[str, np.ndarray] = {}
    v_by_gguf: dict[str, np.ndarray] = {}
    c_by_gguf: dict[str, np.ndarray] = {}

    if layout:
        for mod, parts in layout.items():
            u_mod = tensors.get(f"{mod}.U")
            v_mod = tensors.get(f"{mod}.V")
            if u_mod is None or v_mod is None:
                continue
            c_mod = core_tensors.get(f"{mod}.C", tensors.get(f"{mod}.C"))
            for p in parts:
                gname = map_target_to_gguf(p["target"])
                off, out_d, col, rank = int(p["offset"]), int(p["out"]), int(p["col"]), int(p["rank"])
                u_by_gguf[gname] = np.ascontiguousarray(u_mod[off : off + out_d, col : col + rank])
                v_by_gguf[gname] = np.ascontiguousarray(v_mod[:, col : col + rank])
                if c_mod is not None:
                    c_by_gguf[gname] = np.ascontiguousarray(c_mod[col : col + rank, col : col + rank])
    else:
        for k, arr in tensors.items():
            if k.endswith(".U"):
                u_by_gguf[map_target_to_gguf(k[:-2])] = arr
            elif k.endswith(".V"):
                v_by_gguf[map_target_to_gguf(k[:-2])] = arr
            elif k.endswith(".C"):
                c_by_gguf[map_target_to_gguf(k[:-2])] = arr
        for k, arr in core_tensors.items():
            base = k[:-2] if k.endswith(".C") else (k[:-7] if k.endswith(".lora_c") else k)
            c_by_gguf[map_target_to_gguf(base)] = arr

    if not u_by_gguf or set(u_by_gguf) != set(v_by_gguf):
        raise ValueError(f"Shared basis {basis_path} must contain matching .U and .V tensors")

    dtype = np.float16 if out_type == "f16" else np.float32
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(dest), arch=arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "shared_basis")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
    if meta.get("basis_id"):
        writer.add_string("adapter.shared_basis.id", str(meta["basis_id"]))
    if meta.get("basis_content_sha256"):
        writer.add_string("adapter.shared_basis.content_sha256", str(meta["basis_content_sha256"]))

    for gname in sorted(u_by_gguf):
        u_arr = u_by_gguf[gname]  # [out_dim, r_l]
        v_arr = v_by_gguf[gname]  # [in_dim, r_r]
        # llama.cpp stores lora_a as [r_r, in_dim] row-major (= V^T, GGML ne=[in_dim, r_r])
        # and lora_b as [out_dim, r_l] row-major (= U, GGML ne=[r_l, out_dim]).
        lora_a = np.ascontiguousarray(v_arr.T, dtype=dtype)
        lora_b = np.ascontiguousarray(u_arr, dtype=dtype)
        writer.add_tensor(f"{gname}.lora_a", lora_a)
        writer.add_tensor(f"{gname}.lora_b", lora_b)
        if gname in c_by_gguf:
            lora_c = np.ascontiguousarray(c_by_gguf[gname], dtype=np.float32)  # [r_l, r_r] -> GGML [r_r, r_l]
            writer.add_tensor(f"{gname}.lora_c", lora_c)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dest


def convert_shared_basis_cores(
    cores_path: str | Path,
    out_path: str | Path,
    *,
    arch: str = "lfm3",
    basis_path: str | Path | None = None,
) -> Path:
    """Export per-site shared-basis cores `{target}.C` safetensors into a GGUF core file."""
    core_tensors, core_meta = _load_safetensors_numpy(Path(cores_path))
    layout = None
    basis_meta: dict[str, str] = {}
    if basis_path is not None:
        _, basis_meta = _load_safetensors_numpy(Path(basis_path))
        if basis_meta.get("layout_json"):
            layout = json.loads(basis_meta["layout_json"])

    c_by_gguf: dict[str, np.ndarray] = {}
    if layout:
        for mod, parts in layout.items():
            c_mod = core_tensors.get(f"{mod}.C")
            if c_mod is None:
                continue
            for p in parts:
                gname = map_target_to_gguf(p["target"])
                col, rank = int(p["col"]), int(p["rank"])
                c_by_gguf[gname] = np.ascontiguousarray(c_mod[col : col + rank, col : col + rank], dtype=np.float32)
    else:
        for k, arr in core_tensors.items():
            base = k[:-2] if k.endswith(".C") else (k[:-7] if k.endswith(".lora_c") else k)
            c_by_gguf[map_target_to_gguf(base)] = np.ascontiguousarray(arr, dtype=np.float32)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(dest), arch=arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "shared_basis_cores")
    content_sha = core_meta.get("basis_content_sha256") or basis_meta.get("basis_content_sha256")
    if content_sha:
        writer.add_string("adapter.shared_basis.content_sha256", str(content_sha))
    for gname in sorted(c_by_gguf):
        writer.add_tensor(f"{gname}.lora_c", c_by_gguf[gname])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Shared-Basis LoRA (U, V) / cores (C) to GGUF")
    ap.add_argument("input", help="Input safetensors path (shared basis U/V or cores C with --cores-only)")
    ap.add_argument("--outfile", "-o", required=True, help="Output GGUF file path")
    ap.add_argument("--arch", default="lfm3", help="Target GGUF architecture (default: lfm3)")
    ap.add_argument("--alpha", type=float, default=0.0, help="Optional LoRA alpha (0 = no alpha/rank scaling)")
    ap.add_argument("--cores", help="Optional default cores safetensors to embed into basis GGUF")
    ap.add_argument("--basis", help="Optional shared basis safetensors (supplies layout_json for --cores-only)")
    ap.add_argument("--cores-only", action="store_true", help="Convert a per-site core file instead of a basis file")
    ap.add_argument("--outtype", choices=("f32", "f16"), default="f32")
    args = ap.parse_args(argv)

    if args.cores_only:
        out = convert_shared_basis_cores(args.input, args.outfile, arch=args.arch, basis_path=args.basis)
    else:
        out = convert_shared_basis(
            args.input, args.outfile, arch=args.arch, alpha=args.alpha, cores_path=args.cores, out_type=args.outtype
        )
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
