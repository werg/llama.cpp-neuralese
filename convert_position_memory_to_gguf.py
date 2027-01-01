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


def _ensure_natlang_and_lattice_importable() -> None:
    candidates: list[Path] = []
    env_repo = os.environ.get("NATLANG_REPO")
    if env_repo:
        candidates.append(Path(env_repo) / "training" / "neuralese")
        candidates.append(Path(env_repo).parent / "lattice-memory" / "src")
    candidates.append(_HERE.parent / "natlang" / "training" / "neuralese")
    candidates.append(_HERE.parent / "lattice-memory" / "src")
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def _discover_lattice_kb_path(directory: Path, saved: dict[str, Any]) -> Path | None:
    for key in ("lattice_kb", "lattice_memory"):
        raw = saved.get(key)
        if isinstance(raw, str) and raw.strip():
            cand = Path(raw) if Path(raw).is_absolute() else (directory / raw)
            if cand.is_file():
                return cand.resolve()
    for fname in ("lattice_kb.pt", "lattice-kb.pt", "lattice-memory.pt"):
        cand = directory / fname
        if cand.is_file():
            return cand.resolve()
    return None


def _load_optional_sidecar(saved: dict[str, Any], directory: Path, inline_key: str, filenames: tuple[str, ...]) -> dict[str, Any] | None:
    inline = saved.get(inline_key)
    if isinstance(inline, dict) and "state_dict" in inline and "config" in inline:
        return inline
    for fname in filenames:
        cand = directory / fname
        if cand.is_file():
            data = torch.load(cand, map_location="cpu", weights_only=True)
            if isinstance(data, dict) and "state_dict" in data and "config" in data:
                return data
    return None


def _write_sparse_lattice_bank_to_gguf(
    writer: gguf.GGUFWriter,
    mem: Any,
    prefix: str,
) -> None:
    """Export active sparse rows of a DifferentiableLatticeMemory into GGUF (preserving int4/int8/f32)."""
    is_int4 = bool(mem.config.is_int4)
    is_int8 = bool(mem.config.is_int8)
    for lvl in range(mem.num_levels):
        idx = mem.active_indices(lvl, eps=0.0, device=torch.device("cpu"))
        u = int(idx.numel())
        if u == 0:
            continue
        m_u, v_u = mem.read_rows_fp32(lvl, idx, device=torch.device("cpu"))
        writer.add_tensor(f"{prefix}.lvl.{lvl}.indices", idx.to(torch.int32).contiguous().numpy())
        writer.add_tensor(f"{prefix}.lvl.{lvl}.masses", m_u.float().contiguous().numpy())
        if is_int4:
            from lattice_memory.core import quantize_int4_rows

            q_u8, sc = quantize_int4_rows(v_u)
            writer.add_tensor(f"{prefix}.lvl.{lvl}.val_bytes", q_u8.contiguous().numpy().view(np.int8))
            writer.add_tensor(f"{prefix}.lvl.{lvl}.val_scales", sc.float().contiguous().numpy())
        elif is_int8:
            from lattice_memory.core import _quantize_int8_rows

            q_i8, sc = _quantize_int8_rows(v_u)
            writer.add_tensor(f"{prefix}.lvl.{lvl}.val_bytes", q_i8.contiguous().numpy())
            writer.add_tensor(f"{prefix}.lvl.{lvl}.val_scales", sc.float().contiguous().numpy())
        else:
            writer.add_tensor(f"{prefix}.lvl.{lvl}.val_f32", v_u.float().contiguous().numpy())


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
    """Convert Position-Memory directory (`position-memory.pt` + `lattice_kb.pt` or `kb.sqlite` +
    optional `kv_editor.pt`, `control_projector.pt`, `memory-token-reader.pt`) to GGUF."""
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

    lattice_path = _discover_lattice_kb_path(directory, saved)
    kv_editor_payload = _load_optional_sidecar(saved, directory, "kv_editor", ("kv_editor.pt", "kv-editor.pt"))
    control_payload = _load_optional_sidecar(
        saved, directory, "control_projector", ("control_projector.pt", "control-projector.pt")
    )

    lkb = None
    keys_np = np.zeros((0, key_dim), dtype=np.float32)
    vals_np = np.zeros((0, value_dim), dtype=np.float32)
    use_np = None
    scope_ids_np = np.zeros((0,), dtype=np.int32)
    has_usefulness = False
    db_id = ""
    db_gen = 0

    if lattice_path is not None:
        _ensure_natlang_and_lattice_importable()
        from natlang_neuralese.serve.lattice_memory import LatticePositionKB

        lkb = LatticePositionKB.load(lattice_path, device="cpu").eval()
        all_scopes = list(lkb.scopes)
        raw_scope = (scope or "").strip() if isinstance(scope, str) else ""
        if not raw_scope or raw_scope in ("*", "all"):
            scope_table = all_scopes or ["default"]
            chosen_scope = scope_table[0] if len(scope_table) == 1 else "*"
        else:
            parts = list(dict.fromkeys(p.strip() for p in raw_scope.split(",") if p.strip()))
            scope_table = parts
            chosen_scope = scope_table[0] if len(scope_table) == 1 else ",".join(scope_table)
        eff_top_k = int(saved.get("top_k", 4)) if top_k is None else int(top_k)
        eff_threshold = float(saved.get("threshold", 0.0)) if threshold is None else float(threshold)
    else:
        _ensure_hindsight_kb_importable()
        from hindsight_kb.kb.sqlite import SQLiteKB

        kb_name = saved.get("kb") or "kb.sqlite"
        kb_path = (directory / kb_name).resolve()
        if not kb_path.is_file():
            for cand in ("knowledge-best.sqlite", "kb.sqlite"):
                if (directory / cand).is_file():
                    kb_path = (directory / cand).resolve()
                    break
            else:
                raise FileNotFoundError(f"Position-Memory KB not found in {directory}")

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
        "backend": "lattice" if lkb is not None else "sqlite",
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
    if lkb is not None:
        cache_fields["lattice_router_fingerprint"] = lkb.router_fingerprint()
        cache_fields["lattice_kb_generation"] = lkb.kb_generation_token()
    if has_mtr:
        cache_fields["memory_token_reader_active"] = True
    if kv_editor_payload is not None:
        cache_fields["kv_editor_active"] = True
    if control_payload is not None:
        cache_fields["control_projector_active"] = True
    cache_identity = hashlib.sha256(
        json.dumps(cache_fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    dest = Path(out_gguf) if out_gguf is not None else (directory / "position-memory.gguf")
    dest.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(dest), arch=arch)
    writer.add_string("general.type", "position_memory")
    writer.add_string("posmem.backend", "lattice" if lkb is not None else "sqlite")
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
    writer.add_bool("posmem.has_kv_editor", kv_editor_payload is not None)
    writer.add_bool("posmem.has_control_projector", control_payload is not None)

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

    # Write Lattice KB v4.6 metadata & tensors OR legacy flat cosine KB
    if lkb is not None:
        lcfg = lkb.config
        mem = lkb.bank
        ccfg = mem.config
        writer.add_int32("posmem.lattice.key_dim", int(ccfg.key_dim))
        writer.add_int32("posmem.lattice.value_dim", int(ccfg.value_dim))
        writer.add_int32("posmem.lattice.simplex_dim", int(ccfg.simplex_dim))
        writer.add_int32("posmem.lattice.num_paths", int(ccfg.num_paths))
        writer.add_int32("posmem.lattice.num_levels", int(mem.num_levels))
        writer.add_int32("posmem.lattice.router_hidden_dim", int(mem.router.hidden_dim))
        writer.add_int32("posmem.lattice.router_num_layers", int(ccfg.router_num_layers))
        writer.add_int32("posmem.lattice.scratchpad_dim", int(mem.walker.scratchpad_dim))
        writer.add_int32("posmem.lattice.num_node_facets", int(mem.walker.num_node_facets if mem.walker.facet_router is not None else 0))
        writer.add_int32("posmem.lattice.facet_rank", int(mem.walker.facet_rank))
        writer.add_int32("posmem.lattice.num_queries", int(lcfg.num_queries if lkb.query_projector is not None else 1))
        writer.add_int32("posmem.lattice.step_top_k", int(mem.router.step_top_k))
        writer.add_float32("posmem.lattice.alpha", float(ccfg.alpha))
        writer.add_float32("posmem.lattice.router_temp", float(ccfg.router_temp))
        writer.add_float32("posmem.lattice.nav_logit_bound", float(ccfg.nav_logit_bound))
        writer.add_float32("posmem.lattice.early_exit_threshold", float(ccfg.early_exit_threshold))
        writer.add_float32("posmem.lattice.min_hit_confidence", float(lcfg.min_hit_confidence))
        writer.add_array("posmem.lattice.dyadic_depths", [int(d) for d in mem.depths])
        writer.add_array("posmem.lattice.level_value_dims", [int(ccfg.level_value_dim(i)) for i in range(mem.num_levels)])
        writer.add_array("posmem.lattice.table_sizes", [int(s) for s in mem.table_sizes])
        writer.add_string("posmem.lattice.dtype", "int4" if ccfg.is_int4 else ("int8" if ccfg.is_int8 else "float32"))
        writer.add_int64("posmem.lattice.num_records", int(lkb.num_records))

        scope_bank_names = sorted(lkb._scope_banks.keys())
        if scope_bank_names:
            writer.add_array("posmem.lattice.scope_bank_names", scope_bank_names)

        # Shared router, walker, level_logits, and optional multi-query projector
        writer.add_tensor("lattice.level_logits", mem.level_logits.detach().cpu().float().contiguous().numpy())
        for name, tensor in sorted(mem.router.state_dict().items()):
            arr = tensor.detach().cpu().float().contiguous().numpy()
            if arr.ndim == 0:
                arr = arr.reshape(1)
            writer.add_tensor(f"lattice.router.{name}", arr)
        for name, tensor in sorted(mem.walker.state_dict().items()):
            arr = tensor.detach().cpu().float().contiguous().numpy()
            if arr.ndim == 0:
                arr = arr.reshape(1)
            writer.add_tensor(f"lattice.walker.{name}", arr)
        if lkb.query_projector is not None:
            writer.add_tensor(
                "lattice.mq.proj.weight",
                lkb.query_projector.proj.weight.detach().cpu().float().contiguous().numpy(),
            )
        _write_sparse_lattice_bank_to_gguf(writer, mem, "lattice.main")
        for s_idx, sc_name in enumerate(scope_bank_names):
            _write_sparse_lattice_bank_to_gguf(writer, lkb._scope_banks[sc_name], f"lattice.scope.{s_idx}")
    else:
        if separate_kb_bin:
            _write_kb_bin(dest.parent / "kb.bin", keys_np, vals_np, use_np)
        else:
            writer.add_tensor("kb.keys", keys_np)
            writer.add_tensor("kb.values", vals_np)
            if use_np is not None:
                writer.add_tensor("kb.usefulness", use_np)
        if scope_ids_np.size > 0 and len(scope_table) > 0:
            writer.add_tensor("kb.scope_ids", scope_ids_np)

    # Optional PositionMemoryKVEditor (Channel 2)
    if kv_editor_payload is not None:
        kcfg = kv_editor_payload["config"]
        writer.add_int32("posmem.kv_editor.context_dim", int(kcfg["context_dim"]))
        writer.add_int32("posmem.kv_editor.num_kv_prefix_tokens", int(kcfg.get("num_kv_prefix_tokens", 0)))
        writer.add_int32("posmem.kv_editor.max_slots", int(kcfg.get("max_slots", 128)))
        writer.add_float32("posmem.kv_editor.max_gate_scale", float(kcfg.get("max_gate_scale", 0.25)))
        writer.add_array("posmem.kv_editor.target_layers", [int(i) for i in kcfg["target_layers"]])
        for name, tensor in sorted(kv_editor_payload["state_dict"].items()):
            arr = tensor.detach().cpu().float().contiguous().numpy()
            if arr.ndim == 0:
                arr = arr.reshape(1)
            writer.add_tensor(f"kv_editor.{name}", arr)

    # Optional PositionMemoryControlProjector (Channel 4)
    if control_payload is not None:
        ccfg = control_payload["config"]
        writer.add_int32("posmem.control_projector.context_dim", int(ccfg["context_dim"]))
        writer.add_int32("posmem.control_projector.max_slots", int(ccfg.get("max_slots", 128)))
        writer.add_float32("posmem.control_projector.max_gate_scale", float(ccfg.get("max_gate_scale", 0.25)))
        writer.add_array("posmem.control_projector.target_layers", [int(i) for i in ccfg["target_layers"]])
        for name, tensor in sorted(control_payload["state_dict"].items()):
            arr = tensor.detach().cpu().float().contiguous().numpy()
            if arr.ndim == 0:
                arr = arr.reshape(1)
            writer.add_tensor(f"control_projector.{name}", arr)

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
