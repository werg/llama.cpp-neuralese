#!/usr/bin/env python3
"""Export a `hindsight-kb` Position-Memory directory (`position-memory.pt` + `kb.sqlite` + optional
`memory-token-reader.pt`) into a self-contained `position-memory.gguf` (and optional flat binary
`kb.bin`) consumable by both `llama-server` and browser `wllama` with zero SQLite dependency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_GGUF_PY = _HERE / "gguf-py"
if _GGUF_PY.is_dir() and str(_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY))

import gguf  # noqa: E402


def _ensure_hindsight_kb_importable() -> None:
    try:
        import hindsight_kb  # noqa: F401
        return
    except ImportError:
        pass
    candidates: list[Path] = []
    env_root = os.environ.get("NATLANG_HINDSIGHT_KB")
    if env_root:
        candidates.append(Path(env_root) / "src")
        candidates.append(Path(env_root))
    candidates.append(_HERE.parent / "hindsight-kb" / "src")
    for cand in candidates:
        if (cand / "hindsight_kb").is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            return
    raise ImportError("hindsight_kb is required to read SQLiteKB; install it or set NATLANG_HINDSIGHT_KB")


def _write_kb_bin(
    path: Path,
    keys: np.ndarray,
    values: np.ndarray,
    usefulness: np.ndarray | None,
) -> Path:
    n_rec, key_dim = keys.shape
    val_dim = values.shape[1]
    flags = 1 if usefulness is not None else 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"NLKB")
        f.write(struct.pack("<5I", 1, n_rec, key_dim, val_dim, flags))
        f.write(np.ascontiguousarray(keys, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(values, dtype=np.float32).tobytes())
        if usefulness is not None:
            f.write(np.ascontiguousarray(usefulness, dtype=np.float32).tobytes())
    return path


def export_position_memory_to_gguf(
    src_dir_or_pt: str | Path,
    out_gguf: str | Path | None = None,
    *,
    scope: str | None = None,
    top_k: int | None = None,
    threshold: float | None = None,
    separate_kb_bin: bool = False,
    num_decoder_layers: int | None = None,
    arch: str = "lfm3",
) -> Path:
    """Convert `position-memory.pt` + `kb.sqlite` [+ optional `memory-token-reader.pt`] to GGUF."""
    _ensure_hindsight_kb_importable()
    from hindsight_kb.kb.sqlite import SQLiteKB

    resolved = Path(src_dir_or_pt).resolve(strict=True)
    if resolved.is_dir():
        ckpt_path = resolved / "position-memory.pt"
        directory = resolved
    else:
        ckpt_path = resolved
        directory = resolved.parent
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"position-memory.pt not found at {ckpt_path}")

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "reader" not in saved:
        raise ValueError(f"{ckpt_path} is not a valid position-memory.pt export")
    reader_sd: dict[str, torch.Tensor] = saved["reader"]

    key_dim = int(reader_sd["address.weight"].shape[0])
    value_dim = None
    for k, v in reader_sd.items():
        if (k.startswith("residual.") or k.startswith("kv.")) and k.endswith(".weight"):
            value_dim = int(v.shape[1])
            break
    if value_dim is None:
        raise ValueError(f"Could not infer value_dim from {ckpt_path}")

    kb_name = saved.get("kb") or "kb.sqlite"
    kb_path = (directory / kb_name).resolve()
    if not kb_path.is_file():
        for cand in ("knowledge-best.sqlite", "kb.sqlite"):
            if (directory / cand).is_file():
                kb_path = (directory / cand).resolve()
                break
        else:
            raise FileNotFoundError(f"Position-Memory SQLite KB not found in {directory}")

    kb = SQLiteKB(kb_path, key_dim, value_dim, index="exact", readonly=True)
    try:
        scopes = kb.scopes()
        if not scopes:
            raise ValueError(f"KB {kb_path} has zero scopes")
        raw_scope = (scope or "").strip() if isinstance(scope, str) else ""
        if not raw_scope or raw_scope in ("*", "all"):
            selected_scopes = list(scopes)
            chosen_scope = scopes[0] if len(scopes) == 1 else "*"
        else:
            parts = [p.strip() for p in raw_scope.split(",") if p.strip()]
            missing = [p for p in parts if p not in scopes]
            if missing:
                raise ValueError(f"Scope {missing!r} not in {scopes}")
            selected_scopes = list(dict.fromkeys(parts))
            chosen_scope = selected_scopes[0] if len(selected_scopes) == 1 else ",".join(selected_scopes)

        eff_top_k = int(saved["top_k"]) if top_k is None else int(top_k)
        if threshold is not None:
            eff_threshold = float(threshold)
        else:
            meta_thr = None
            try:
                from hindsight_kb.recipe.position_memory import read_calibrated_threshold
                for cand_sc in (chosen_scope, *selected_scopes):
                    meta_thr, _ = read_calibrated_threshold(kb, scope=cand_sc)
                    if meta_thr is not None:
                        break
            except Exception:
                meta_thr = None
            eff_threshold = float(meta_thr) if meta_thr is not None else float(saved["threshold"])

        keys_list: list[torch.Tensor] = []
        vals_list: list[torch.Tensor] = []
        use_list: list[float] = []
        scope_ids_list: list[int] = []
        scope_table = list(selected_scopes)
        has_usefulness = False
        with kb.read_snapshot():
            db_id, db_gen = kb.database_id, kb.generation
            for sc_idx, sc_name in enumerate(scope_table):
                for records in kb.iter_records(scope=sc_name):
                    for r in records:
                        keys_list.append(r.key.detach().float())
                        vals_list.append(r.value.detach().float())
                        scope_ids_list.append(sc_idx)
                        raw_u = r.metadata.get("slot_usefulness") if r.metadata else None
                        if raw_u is not None:
                            has_usefulness = True
                            use_list.append(float(raw_u))
                        else:
                            use_list.append(1.0)
    finally:
        kb.close()

    if keys_list:
        keys_np = F.normalize(torch.stack(keys_list, dim=0), dim=-1).numpy().astype(np.float32)
        vals_np = torch.stack(vals_list, dim=0).numpy().astype(np.float32)
        use_np = np.asarray(use_list, dtype=np.float32) if has_usefulness else None
        scope_ids_np = np.asarray(scope_ids_list, dtype=np.int32)
    else:
        keys_np = np.zeros((0, key_dim), dtype=np.float32)
        vals_np = np.zeros((0, value_dim), dtype=np.float32)
        use_np = None
        scope_ids_np = np.zeros((0,), dtype=np.int32)

    # Optional FWEM UncertaintyGatedMemoryTokenReader
    mtr_payload = saved.get("memory_token_reader")
    sidecar_mtr = directory / "memory-token-reader.pt"
    if not (isinstance(mtr_payload, dict) and "state_dict" in mtr_payload) and sidecar_mtr.is_file():
        mtr_payload = torch.load(sidecar_mtr, map_location="cpu", weights_only=True)
    has_mtr = isinstance(mtr_payload, dict) and "state_dict" in mtr_payload and "config" in mtr_payload

    # Infer FFN HyperLoRA config and upper layer indices
    ffn_rank = int(saved.get("ffn_lora_rank", 0) or 0)
    if ffn_rank <= 0 and "ffn_hyperlora.rank_mod_up_a" in reader_sd:
        ffn_rank = int(reader_sd["ffn_hyperlora.rank_mod_up_a"].shape[1])
    ffn_upper = 0
    ffn_ctx = 0
    ffn_layer_indices: list[int] = []
    if ffn_rank > 0 and "ffn_hyperlora.rank_mod_up_a" in reader_sd:
        mod_shape = reader_sd["ffn_hyperlora.rank_mod_up_a"].shape
        ffn_upper = int(mod_shape[0])
        ffn_ctx = int(mod_shape[2])
        if "ffn_lora_layer_indices" in saved and saved["ffn_lora_layer_indices"]:
            ffn_layer_indices = [int(i) for i in saved["ffn_lora_layer_indices"]]
        else:
            # Infer total layer count from max layer index in residual/kv or explicit num_decoder_layers
            layer_ids = [
                int(k.split(".")[1])
                for k in reader_sd
                if (k.startswith("residual.") or k.startswith("kv.")) and k.endswith(".weight")
            ]
            n_layers = int(num_decoder_layers) if num_decoder_layers else (max(layer_ids) + 1 if layer_ids else int(saved["query_layer"]) + ffn_upper)
            ffn_layer_indices = list(range(n_layers - ffn_upper, n_layers))

    # Verifier config
    has_verifier = "match_verifier.head.0.weight" in reader_sd
    verifier_trained = bool(reader_sd.get("verifier_trained", torch.tensor(False)).item()) if has_verifier else False
    verifier_coarse = float(reader_sd.get("verifier_coarse_threshold", torch.tensor(0.35)).item())
    verifier_mode = str(saved.get("verifier_mode") or ("hybrid" if "match_verifier.h_proj.weight" in reader_sd else "score_only"))
    verifier_proj_dim = int(saved.get("verifier_proj_dim") or (reader_sd["match_verifier.h_proj.weight"].shape[0] if "match_verifier.h_proj.weight" in reader_sd else 16))

    embed_rms_target = saved.get("embed_rms_target")
    cache_fields: dict[str, Any] = {
        "checkpoint_path": str(ckpt_path),
        "database_id": db_id,
        "generation": db_gen,
        "scope": chosen_scope,
        "loaded_scopes": scope_table,
        "top_k": eff_top_k,
        "threshold": eff_threshold,
        "ffn_lora_rank": ffn_rank,
        "embed_rms_target": embed_rms_target,
    }
    if has_mtr:
        cache_fields["memory_token_reader_active"] = True
    cache_identity = hashlib.sha256(
        json.dumps(cache_fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    dest = Path(out_gguf) if out_gguf is not None else (directory / "position-memory.gguf")
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(dest), arch=arch)
    writer.add_string("general.type", "position_memory")
    writer.add_int32("posmem.query_layer", int(saved["query_layer"]))
    writer.add_int32("posmem.top_k", eff_top_k)
    writer.add_float32("posmem.threshold", eff_threshold)
    writer.add_bool("posmem.sliding", bool(saved.get("sliding", False)))
    writer.add_bool("posmem.pre_address_norm", bool(saved.get("pre_address_norm", False)))
    writer.add_string("posmem.scope", chosen_scope)
    if scope_table:
        writer.add_array("posmem.scope_table", scope_table)
    writer.add_string("posmem.decoder_identity", str(saved.get("decoder_identity") or ""))
    writer.add_string("posmem.cache_identity", cache_identity)
    writer.add_string("posmem.database_id", str(db_id or ""))
    writer.add_int32("posmem.generation", int(db_gen or 0))
    writer.add_bool("posmem.use_match_verifier", has_verifier)
    writer.add_bool("posmem.verifier_trained", verifier_trained)
    writer.add_float32("posmem.verifier_coarse_threshold", verifier_coarse)
    writer.add_string("posmem.verifier_mode", verifier_mode)
    writer.add_int32("posmem.verifier_proj_dim", verifier_proj_dim)
    writer.add_int32("posmem.ffn_lora_rank", ffn_rank)
    writer.add_int32("posmem.ffn_lora_upper_layers", ffn_upper)
    writer.add_int32("posmem.ffn_lora_context_dim", ffn_ctx)
    if ffn_layer_indices:
        writer.add_array("posmem.ffn_lora_layer_indices", ffn_layer_indices)
    writer.add_float32("posmem.embed_rms_target", -1.0 if embed_rms_target is None else float(embed_rms_target))
    writer.add_bool("posmem.has_usefulness", has_usefulness)
    writer.add_bool("posmem.has_memory_token_reader", has_mtr)

    if has_mtr:
        cfg = mtr_payload["config"]
        writer.add_float32("posmem.mtr.tau", float(cfg.get("tau", 0.0)))
        writer.add_int32("posmem.mtr.max_consecutive_reads", int(cfg.get("max_consecutive_reads", 16)))
        writer.add_int32("posmem.mtr.max_total_reads", int(cfg.get("max_total_reads", 64)))
        trig = cfg.get("memory_trigger_token_id")
        writer.add_int32("posmem.mtr.memory_trigger_token_id", -1 if trig is None else int(trig))
        trms = cfg.get("target_embed_rms")
        writer.add_float32("posmem.mtr.target_embed_rms", -1.0 if trms is None else float(trms))
        writer.add_float32("posmem.mtr.eps", float(cfg.get("eps", 1e-6)))

    # Write KB tensors (either embedded in GGUF or external kb.bin)
    if separate_kb_bin:
        _write_kb_bin(dest.parent / "kb.bin", keys_np, vals_np, use_np)
    else:
        writer.add_tensor("kb.keys", keys_np)
        writer.add_tensor("kb.values", vals_np)
        if use_np is not None:
            writer.add_tensor("kb.usefulness", use_np)
    if scope_ids_np.size > 0 and len(scope_table) > 0:
        writer.add_tensor("kb.scope_ids", scope_ids_np)

    # Write PositionReader tensors (all FP32)
    skip_buffers = {"verifier_trained", "verifier_coarse_threshold"}
    for name in sorted(reader_sd):
        if name in skip_buffers:
            continue
        arr = reader_sd[name].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if arr.ndim == 0:
            arr = arr.reshape(1)
        writer.add_tensor(f"reader.{name}", arr)

    # Write optional FWEM MemoryTokenReader tensors
    if has_mtr:
        mtr_sd = mtr_payload["state_dict"]
        for name in sorted(mtr_sd):
            if name == "target_embed_rms":
                continue
            arr = mtr_sd[name].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            if arr.ndim == 0:
                arr = arr.reshape(1)
            writer.add_tensor(f"mtr.{name}", arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Position-Memory directory (position-memory.pt + kb.sqlite) to GGUF")
    ap.add_argument("src", help="Position-Memory directory or position-memory.pt path")
    ap.add_argument("--outfile", "-o", help="Output GGUF path (default: <src>/position-memory.gguf)")
    ap.add_argument("--scope", help="KB scope override")
    ap.add_argument("--top-k", type=int, help="top_k override")
    ap.add_argument("--threshold", type=float, help="threshold override")
    ap.add_argument("--num-decoder-layers", type=int, help="Total decoder layer count (for FFN HyperLoRA upper indices)")
    ap.add_argument("--arch", default="lfm3", help="Target GGUF architecture (default: lfm3)")
    ap.add_argument("--separate-kb-bin", action="store_true", help="Write KB vectors to sibling kb.bin instead of embedding in GGUF")
    args = ap.parse_args(argv)

    out = export_position_memory_to_gguf(
        args.src,
        args.outfile,
        scope=args.scope,
        top_k=args.top_k,
        threshold=args.threshold,
        separate_kb_bin=args.separate_kb_bin,
        num_decoder_layers=args.num_decoder_layers,
        arch=args.arch,
    )
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
