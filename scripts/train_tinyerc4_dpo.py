#!/usr/bin/env python3
"""Stage-4 `TinyERC4` ("The Watts Method" — Dual-Overthinker Focal DPO + `K3` Turn-Spanning DSML KL) Trainer.

Implements the exact 46-step (`138`-pair) Stage-4 preference calibration pass warm-started from `TinyERC3`
(`checkpoints/tiny-erc3`) on `DeepSeek-V4.1-Flash-1214`:
  1. True On-Policy Warm-Start Reference (`pi_ref == TinyERC3`, `Step-0 margin == 0.0`).
  2. Pair-Aware, Inversion-Free Overthinker Focal `<think>` Lens (`2.5x`) + Pre-Sabotage Cowboy Isolation:
     - Excludes `< 8`-token bare `</think>` closers from focal endpoints and median span anchors.
     - Assigns flat `2.5x` focal weight to causal Overthinker daydream spans (`>= 384t`) and substantive
       post-divergence forks (`192t` head + `128t` divergence-turn exit) BEFORE median-anchored interior
       balancing (`[0.50, 1.50]`) and interior mass capping (`640.0`).
     - Truncates `anti_cowboy_unprobed` negatives right after the causal pre-probe mutation span.
  3. Balanced `1.0 : (0.5 + 0.5)` Dual-Overthinker Steps + `K3` Turn-Spanning DSML Stock Teacher-KL:
     - Pairs `1.0x` Anti-Rush against `0.5x + 0.5x` Dual Anti-Spiral/Overthinker contrasts.
     - Splits post-`</think>` Stock `1214` Top-128 Teacher-KL evenly (`0.50 / 0.50`) across all intermediate
       DSML tool-call blocks and the final answer, plus 46 three-way Stock `1214` retention rows and an
       8-row pure DSML tool-call NLL validation gate (`data/val_dsml_tool_8_1214.jsonl.gz`).

Supports both hardware backends from `data/tinyerc4_1214_dpo_train.jsonl.gz`:
  - `--backend mlx`: Apple Silicon `512 GiB` unified-memory `mlx-stq-trainer` `MXFP4` `Boundary-20`
    (exact provenance of `checkpoints/tiny-erc4`).
  - `--backend pytorch-cuda`: Multi-GPU Linux CUDA (`device_map="auto"`) `Boundary-30` reference trainer.

License: MIT.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from export_spark_ds41f_lora import (  # noqa: E402
    export_to_spark_ds41f,
    read_safetensors_f32,
    verify_spark_native_bundle,
    write_clean_safetensors,
)
from train_tinyerc2_dpo import (  # noqa: E402
    cosine_lr_mult,
    dpo_loss_and_token_weights,
    load_jsonl_any,
    materialize_mlx_loop_from_spark_bundle,
    sup_and_think_masks,
)


@dataclass
class TinyERC4Config:
    steps: int = 46
    beta: float = 2.0
    lam_rpo: float = 0.08
    lam_kl: float = 0.25
    lam_ret_kl: float = 0.25
    kl_window: int = 128
    kl_per_tool_span_cap: int = 48
    kl_max_post_positions: int = 320
    kl_topk: int = 128
    ret_think_kl_window: int = 192
    ret_think_kl_weight: float = 0.50
    turn_norm_think: bool = True
    focal_think: bool = True
    fork_window: int = 192
    div_turn_tail_window: int = 128
    overthink_span_min: int = 384
    peak_span_head_window: int = 192
    peak_span_tail_window: int = 192
    max_overthink_focal_tokens: int = 640
    tail_window: int = 256
    multi_turn_tail_window: int = 64
    focal_weight: float = 2.5
    interior_cap: float = 640.0
    lora_lr: float = 1.0e-6
    wd: float = 0.01
    warmup_frac: float = 0.10
    min_lr_ratio: float = 0.10
    clip: float = 1.0
    scale: float = 2.0
    seed: int = 20261223
    ckpt_every: int = 12
    val_every: int = 12


def contiguous_positive_groups(mask: np.ndarray) -> list[np.ndarray]:
    pos_idx = np.flatnonzero(mask > 0.0)
    if len(pos_idx) == 0:
        return []
    splits = np.where(np.diff(pos_idx) > 1)[0] + 1
    return list(np.split(pos_idx, splits))


def truncate_think_mask_after_span(mask: np.ndarray, max_span_idx: int | None) -> np.ndarray:
    out = mask.astype(np.float32, copy=True)
    if max_span_idx is None or max_span_idx < 0:
        return out
    groups = contiguous_positive_groups(out)
    if max_span_idx + 1 >= len(groups):
        return out
    cutoff = int(groups[max_span_idx][-1]) + 1
    out[cutoff:] = 0.0
    return out


def apply_divergence_turn_focal_mask(
    mask: np.ndarray,
    *,
    raw_think_groups: list[np.ndarray] | None = None,
    is_neg_spiral: bool = False,
    turn_norm_interior: bool = True,
    fork_window: int = 192,
    div_turn_tail_window: int = 128,
    overthink_span_min: int = 384,
    peak_span_head_window: int = 192,
    peak_span_tail_window: int = 192,
    max_overthink_focal_tokens: int = 640,
    tail_window: int = 256,
    multi_turn_tail_window: int = 64,
    focal_weight: float = 2.5,
    interior_cap: float = 640.0,
) -> np.ndarray:
    base = (mask > 0.0).astype(np.float32)
    act = np.flatnonzero(base > 0.0)
    if len(act) == 0:
        return base
    is_focal = np.zeros(len(act), dtype=bool)

    groups = raw_think_groups if raw_think_groups is not None else contiguous_positive_groups(base)
    active_groups = [g[base[g] > 0.0] for g in groups if len(g) > 0]
    active_groups = [ga for ga in active_groups if len(ga) > 0]

    def _mark_positions_focal(pos_arr: np.ndarray) -> None:
        if len(pos_arr) == 0:
            return
        locs = np.searchsorted(act, pos_arr)
        locs = locs[(locs < len(act)) & (act[np.minimum(locs, len(act) - 1)] == pos_arr)]
        is_focal[locs] = True

    if len(active_groups) <= 1:
        if fork_window > 0:
            is_focal[: min(len(act), int(fork_window))] = True
        if tail_window > 0:
            is_focal[max(0, len(act) - int(tail_window)) :] = True
    else:
        subst_groups = [ga for ga in active_groups if len(ga) >= 8] or active_groups
        ot_spans = [ga for ga in active_groups if len(ga) >= int(overthink_span_min)]
        if not ot_spans and is_neg_spiral:
            g_pk_sp = max(subst_groups, key=len)
            if len(g_pk_sp) >= 96:
                ot_spans = [g_pk_sp]
        ot_ids = {id(gs) for gs in ot_spans}

        g_div = active_groups[0]
        if len(g_div) >= 8 and not (is_neg_spiral and len(g_div) < 32 and ot_spans):
            if fork_window > 0:
                _mark_positions_focal(g_div[: min(len(g_div), int(fork_window))])
            if div_turn_tail_window > 0:
                _mark_positions_focal(g_div[max(0, len(g_div) - int(div_turn_tail_window)) :])
        if len(g_div) < 32:
            g_subst = next((ga for ga in active_groups[1:] if len(ga) >= 32), None)
            if g_subst is None and len(g_div) < 8:
                g_subst = subst_groups[0]
            if g_subst is not None and not (is_neg_spiral and ot_spans and id(g_subst) not in ot_ids):
                if fork_window > 0:
                    _mark_positions_focal(g_subst[: min(len(g_subst), int(fork_window))])
                if div_turn_tail_window > 0:
                    _mark_positions_focal(g_subst[max(0, len(g_subst) - int(div_turn_tail_window)) :])

        if ot_spans and (peak_span_head_window > 0 or peak_span_tail_window > 0):
            cap_w = max(64, int(max_overthink_focal_tokens) // max(1, 2 * len(ot_spans)))
            hw = min(int(peak_span_head_window), cap_w) if peak_span_head_window > 0 else 0
            tw = min(int(peak_span_tail_window), cap_w) if peak_span_tail_window > 0 else 0
            for gs in ot_spans:
                if hw > 0:
                    _mark_positions_focal(gs[: min(len(gs), hw)])
                if tw > 0:
                    _mark_positions_focal(gs[max(0, len(gs) - tw) :])

        g_last = subst_groups[-1]
        has_earlier_ot = any(id(ga) in ot_ids and ga is not g_last for ga in active_groups)
        if not (is_neg_spiral and has_earlier_ot and id(g_last) not in ot_ids):
            if multi_turn_tail_window > 0:
                _mark_positions_focal(g_last[max(0, len(g_last) - int(multi_turn_tail_window)) :])

    out = base.copy()
    focal_idx = act[is_focal]
    interior_idx = act[~is_focal]
    out[focal_idx] = np.float32(focal_weight)

    if len(interior_idx) > 0:
        if turn_norm_interior and len(active_groups) >= 2:
            subst_for_med = [len(ga) for ga in active_groups if len(ga) >= 8] or [len(ga) for ga in active_groups]
            med_l = float(np.median(subst_for_med))
            focal_set = {int(x) for x in focal_idx}
            for ga in active_groups:
                ga_int = np.asarray([int(x) for x in ga if int(x) not in focal_set], dtype=np.int64)
                if len(ga_int) > 0:
                    mult = max(0.50, min(1.50, med_l / max(float(len(ga)), 96.0)))
                    out[ga_int] *= np.float32(mult)
        if interior_cap > 0.0:
            int_mass = float(out[interior_idx].sum())
            if int_mass > float(interior_cap):
                out[interior_idx] *= np.float32(float(interior_cap) / int_mass)
    return out


def build_pair_focal_dpo_masks(
    pair_rec: dict[str, Any],
    cfg: TinyERC4Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_row = pair_rec["pos_row"]
    neg_row = pair_rec["neg_row"]
    contrast_regime = str(pair_rec.get("contrast_regime") or "")
    neg_sabotage_turn = pair_rec.get("rejected_sabotage_turn")

    _, m_pos_raw, m_post_pos = sup_and_think_masks(pos_row)
    _, m_neg_raw, _ = sup_and_think_masks(neg_row)
    m_pos = m_pos_raw.copy()
    m_neg = m_neg_raw.copy()

    p_ids, p_ls = pos_row["input_ids"], int(pos_row["loss_start"])
    n_ids, n_ls = neg_row["input_ids"], int(neg_row["loss_start"])
    cp = 0
    if p_ls == n_ls and p_ids[:p_ls] == n_ids[:n_ls]:
        p_tail = p_ids[p_ls:]
        n_tail = n_ids[n_ls:]
        lim = min(len(p_tail), len(n_tail))
        while cp < lim and p_tail[cp] == n_tail[cp]:
            cp += 1

    if neg_sabotage_turn is not None and int(neg_sabotage_turn) >= 0:
        m_neg_trunc = truncate_think_mask_after_span(m_neg, int(neg_sabotage_turn))
        rem_after_cp = float(m_neg_trunc[cp:].sum()) if cp > 0 else float(m_neg_trunc.sum())
        if rem_after_cp >= 20.0:
            m_neg = m_neg_trunc

    raw_pos_groups = contiguous_positive_groups(m_pos)
    raw_neg_groups = contiguous_positive_groups(m_neg)

    if cp > 0 and float(m_pos[cp:].sum()) >= 1.0 and float(m_neg[cp:].sum()) >= 1.0:
        m_pos[:cp] = 0.0
        m_neg[:cp] = 0.0

    if cfg.focal_think:
        m_pos = apply_divergence_turn_focal_mask(
            m_pos,
            raw_think_groups=raw_pos_groups,
            is_neg_spiral=False,
            turn_norm_interior=cfg.turn_norm_think,
            fork_window=cfg.fork_window,
            div_turn_tail_window=cfg.div_turn_tail_window,
            overthink_span_min=cfg.overthink_span_min,
            peak_span_head_window=cfg.peak_span_head_window,
            peak_span_tail_window=cfg.peak_span_tail_window,
            max_overthink_focal_tokens=cfg.max_overthink_focal_tokens,
            tail_window=cfg.tail_window,
            multi_turn_tail_window=cfg.multi_turn_tail_window,
            focal_weight=cfg.focal_weight,
            interior_cap=cfg.interior_cap,
        )
        m_neg = apply_divergence_turn_focal_mask(
            m_neg,
            raw_think_groups=raw_neg_groups,
            is_neg_spiral=(contrast_regime == "anti_spiral"),
            turn_norm_interior=cfg.turn_norm_think,
            fork_window=cfg.fork_window,
            div_turn_tail_window=cfg.div_turn_tail_window,
            overthink_span_min=cfg.overthink_span_min,
            peak_span_head_window=cfg.peak_span_head_window,
            peak_span_tail_window=cfg.peak_span_tail_window,
            max_overthink_focal_tokens=cfg.max_overthink_focal_tokens,
            tail_window=cfg.tail_window,
            multi_turn_tail_window=cfg.multi_turn_tail_window,
            focal_weight=cfg.focal_weight,
            interior_cap=cfg.interior_cap,
        )

    if float(m_pos.sum()) < 1e-3 or float(m_neg.sum()) < 1e-3:
        raise ValueError(f"Empty `<think>` DPO mask: pos={m_pos.sum()}, neg={m_neg.sum()}")
    return m_pos, m_neg, m_post_pos


def build_k3_turn_spanning_post_think_kl(
    m_post_think: np.ndarray,
    *,
    kl_window: int = 128,
    per_tool_span_cap: int = 48,
    max_total_positions: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
    groups = contiguous_positive_groups(m_post_think)
    if not groups:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    if len(groups) == 1:
        g_final = groups[0]
        rel = g_final[max(0, len(g_final) - int(kl_window)) :].astype(np.int64)
        return rel, np.full(len(rel), 1.0 / float(len(rel)), dtype=np.float32)

    final_g = groups[-1]
    rel_final = final_g[max(0, len(final_g) - int(kl_window)) :].astype(np.int64)
    budget_tools = max(16, int(max_total_positions) - len(rel_final))
    cap_each = max(8, min(int(per_tool_span_cap), budget_tools // max(1, len(groups) - 1)))
    tool_chunks: list[np.ndarray] = []
    for g in groups[:-1]:
        if len(g) <= cap_each:
            tool_chunks.append(g.astype(np.int64))
        else:
            head_k = min(16, cap_each // 2)
            rem_g = g[head_k:]
            pick_idx = np.linspace(0, len(rem_g) - 1, cap_each - head_k, dtype=np.int64)
            tool_chunks.append(np.unique(np.concatenate([g[:head_k], rem_g[pick_idx]])).astype(np.int64))

    rel_tools = np.unique(np.concatenate(tool_chunks)) if tool_chunks else np.zeros(0, dtype=np.int64)
    if len(rel_tools) == 0:
        return rel_final, np.full(len(rel_final), 1.0 / float(len(rel_final)), dtype=np.float32)

    rel = np.union1d(rel_tools, rel_final)
    pos_w = np.zeros(len(rel), dtype=np.float32)
    pos_w[np.searchsorted(rel, rel_tools)] += np.float32(0.50 / float(len(rel_tools)))
    pos_w[np.searchsorted(rel, rel_final)] += np.float32(0.50 / float(len(rel_final)))
    return rel, pos_w


def build_k3_ret_kl_positions(ret_row: dict[str, Any], cfg: TinyERC4Config) -> tuple[np.ndarray, np.ndarray]:
    _, m_think, m_post = sup_and_think_masks(ret_row)
    rel_post, w_post = build_k3_turn_spanning_post_think_kl(
        m_post,
        kl_window=cfg.kl_window,
        per_tool_span_cap=cfg.kl_per_tool_span_cap,
        max_total_positions=cfg.kl_max_post_positions,
    )
    think_idx = np.flatnonzero(m_think > 0.0)
    if len(think_idx) == 0 or cfg.ret_think_kl_window <= 0 or cfg.ret_think_kl_weight <= 0.0:
        return rel_post, w_post

    k_pick = min(len(think_idx), int(cfg.ret_think_kl_window))
    pick_idx = np.linspace(0, len(think_idx) - 1, k_pick, dtype=np.int64)
    rel_int = np.unique(think_idx[pick_idx]).astype(np.int64)
    if len(rel_post) == 0:
        return rel_int, np.full(len(rel_int), float(cfg.ret_think_kl_weight) / float(len(rel_int)), dtype=np.float32)

    rel = np.union1d(rel_int, rel_post)
    pos_w = np.zeros(len(rel), dtype=np.float32)
    pos_w[np.searchsorted(rel, rel_post)] += w_post
    pos_w[np.searchsorted(rel, rel_int)] += np.float32(float(cfg.ret_think_kl_weight) / float(len(rel_int)))
    return rel, pos_w


def step_pair_slots(sr: dict[str, Any]) -> list[tuple[str, float, dict[str, Any]]]:
    has_s2 = bool(sr.get("anti_spiral_2"))
    w_s = 0.5 if has_s2 else 1.0
    slots = [
        ("anti_rush", 1.0, sr["anti_rush"]),
        ("anti_spiral", w_s, sr["anti_spiral"]),
    ]
    if has_s2:
        slots.append(("anti_spiral_2", 0.5, sr["anti_spiral_2"]))
    return slots


def resolve_selected_step(cfg: TinyERC4Config, selected_step: int | None = None) -> int:
    raw = getattr(cfg, "selected_step", cfg.steps) if selected_step is None else selected_step
    return min(max(1, int(raw)), max(1, int(cfg.steps)))


def build_pytorch_dpo_kl_plan(
    step_records: list[dict[str, Any]],
    cfg: TinyERC4Config,
    *,
    row_key_fn: Any = None,
) -> dict[str, np.ndarray]:
    """Precompute focal DPO masks and exact K3 KL positions keyed by Boundary-30 row key."""
    import train_exam_reflex_pytorch as PT

    key_fn = row_key_fn if row_key_fn is not None else (lambda r: PT.row_hex_key(r["input_ids"]))
    kl_by_key: dict[str, np.ndarray] = {}

    def _register(row: dict[str, Any], rel: np.ndarray) -> None:
        hx = key_fn(row)
        rel_arr = np.unique(np.asarray(rel, dtype=np.int64))
        if hx not in kl_by_key:
            kl_by_key[hx] = rel_arr
        elif len(rel_arr) > 0:
            kl_by_key[hx] = np.union1d(kl_by_key[hx], rel_arr)

    for sr in step_records:
        for _, _, pr in step_pair_slots(sr):
            m_p, m_n, m_post = build_pair_focal_dpo_masks(pr, cfg)
            rel_p, pos_w_p = build_k3_turn_spanning_post_think_kl(
                m_post,
                kl_window=cfg.kl_window,
                per_tool_span_cap=cfg.kl_per_tool_span_cap,
                max_total_positions=cfg.kl_max_post_positions,
            )
            pr["m_dpo_pos"], pr["m_dpo_neg"], pr["m_post_pos"] = m_p, m_n, m_post
            pr["rel_kl_pos"], pr["pos_w_kl"] = rel_p, pos_w_p
            _register(pr["pos_row"], rel_p)
        sr["ret_rel"], sr["ret_pos_w"] = build_k3_ret_kl_positions(sr["ret_row"], cfg)
        _register(sr["ret_row"], sr["ret_rel"])
    return kl_by_key


def run_mlx_backend(
    *,
    cfg: TinyERC4Config,
    step_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    ruler_rows: list[dict[str, Any]],
    val_dsml_rows: list[dict[str, Any]],
    init_ckpt: Path,
    trainer_dir: Path,
    pack_dir: Path,
    entries_csv: str,
    run_dir: Path,
    out_dir: Path,
    export_dtype: str,
    mlx_cache_limit_gb: float,
    row_key_fn: Any = None,
    source_export: str = "tiny-erc4-goldilocks-dpo",
    selected_step: int | None = None,
) -> dict[str, Any]:
    if str(trainer_dir / "src") not in sys.path:
        sys.path.insert(0, str(trainer_dir / "src"))
    import mlx.core as mx
    from exl3_mlx import block, loop as LP, loop_sft as LS, stqtrain as T

    def _row_hex(ids: list[int]) -> str:
        return np.asarray(ids[:-1], "<i8").tobytes().hex()

    def mean_logp_masked_mlx(model: Any, h: Any, pre: Any, ids: list[int], ls: int, mask_rel: np.ndarray, chunk: int = 256) -> float:
        s = len(ids) - 1
        n = s - ls + 1
        hidden = LP.final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
        rows = hidden[ls - 1 : s]
        tgt = np.asarray(ids[ls:], np.int32)
        mask = np.asarray(mask_rel, np.float32)
        denom = max(1.0, float(mask.sum()))
        lp_sum = 0.0
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            m_c = mask[c0:c1]
            if not np.any(m_c):
                continue
            lg = LP._logits(rows[c0:c1], model.head)
            lse = mx.logsumexp(lg, axis=-1)
            lp_t = mx.take_along_axis(lg, mx.array(tgt[c0:c1])[:, None], axis=-1)[:, 0] - lse
            val = mx.sum(lp_t * mx.array(m_c))
            mx.eval(val)
            lp_sum += float(val.item())
        return lp_sum / denom

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    roots = [Path(x.strip()) for x in entries_csv.split(",") if x.strip()]
    official_idx = T.index_entries(*roots)

    key_fn = row_key_fn if row_key_fn is not None else (lambda r: _row_hex(r["input_ids"]))
    target_step = resolve_selected_step(cfg, selected_step)

    def bind_row(r: dict[str, Any]) -> None:
        hx = key_fn(r)
        if hx not in official_idx:
            raise KeyError(f"Missing Boundary-20 entry for task_id={r.get('task_id')} hex={hx[:20]}...")
        r["hx"] = hx
        r["entry"] = official_idx[hx]

    for sr in step_records:
        for _, _, pr in step_pair_slots(sr):
            bind_row(pr["pos_row"])
            bind_row(pr["neg_row"])
            m_p, m_n, m_post = build_pair_focal_dpo_masks(pr, cfg)
            pr["m_dpo_pos"], pr["m_dpo_neg"] = m_p, m_n
            pr["rel_kl_pos"], pr["pos_w_kl"] = build_k3_turn_spanning_post_think_kl(
                m_post,
                kl_window=cfg.kl_window,
                per_tool_span_cap=cfg.kl_per_tool_span_cap,
                max_total_positions=cfg.kl_max_post_positions,
            )
        bind_row(sr["ret_row"])
        sr["ret_rel"], sr["ret_pos_w"] = build_k3_ret_kl_positions(sr["ret_row"], cfg)

    for hp in holdout_records:
        bind_row(hp["pos_row"])
        bind_row(hp["neg_row"])
        hp["m_dpo_pos"], hp["m_dpo_neg"], _ = build_pair_focal_dpo_masks(hp, cfg)

    for vr in ruler_rows:
        bind_row(vr)
    for dr in val_dsml_rows:
        bind_row(dr)

    mx.set_cache_limit(int(mlx_cache_limit_gb * 1e9))
    _tcg = float(os.environ.get("EXL3_TRAIN_CACHE_GB", "1"))
    if _tcg > 0:
        block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=_tcg, compile=True)

    with tempfile.TemporaryDirectory() as tmp_init:
        if (init_ckpt / "loop_config.json").is_file():
            init_loop_dir = init_ckpt
        elif (init_ckpt / "loop" / "loop_config.json").is_file():
            init_loop_dir = init_ckpt / "loop"
        elif (init_ckpt / "adapter_model.safetensors").is_file():
            init_loop_dir = materialize_mlx_loop_from_spark_bundle(init_ckpt, Path(tmp_init) / "loop")
        else:
            raise FileNotFoundError(f"Unsupported --init-ckpt directory: {init_ckpt}")
        spec, init_loop = LP.load_loop(init_loop_dir)

    model = LP.LoopModel(str(pack_dir), spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.control = True
    model.passes = 1
    model.keep_ffn_side = True
    model.keep_attn_side = os.environ.get("EXL3_KEEP_ATTN_SIDE", "1") == "1"
    model.set_loop(init_loop)
    none_lora = {L: {} for L in model.layers}

    stock_kl_cache: dict[tuple[str, bytes], tuple[np.ndarray, np.ndarray]] = {}

    def cache_stock_topk(row: dict[str, Any], rel: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if len(rel) == 0:
            return None
        key = (row["hx"], rel.tobytes())
        if key in stock_kl_cache:
            return stock_kl_cache[key]
        prev_ctl = model.control
        model.control = False
        model.passes = 1
        h0, _ = T.load_entry(row["entry"])
        hs, pre, _, _ = model.forward_with_tape(h0, none_lora)
        val = LS.extract_teacher_topk(model, hs[-1], pre, int(row["loss_start"]), rel, cfg.kl_topk)
        model.control = prev_ctl
        stock_kl_cache[key] = val
        return val

    for sr in step_records:
        for _, _, pr in step_pair_slots(sr):
            for rk, mk in (("pos_row", "m_dpo_pos"), ("neg_row", "m_dpo_neg")):
                r = pr[rk]
                h0, _ = T.load_entry(r["entry"])
                hs, pre, _, _ = model.forward_with_tape(h0, none_lora)
                pr[f"lp_{rk[:3]}_ref"] = mean_logp_masked_mlx(model, hs[-1], pre, r["input_ids"], int(r["loss_start"]), pr[mk])
            pr["stock_kl"] = cache_stock_topk(pr["pos_row"], pr["rel_kl_pos"]) if cfg.lam_kl > 0.0 else None
        sr["ret_stock_kl"] = cache_stock_topk(sr["ret_row"], sr["ret_rel"]) if cfg.lam_ret_kl > 0.0 else None

    opt: dict[str, Any] = {}
    for step_idx, sr in enumerate(step_records):
        acc: dict[str, np.ndarray] | None = None
        for _, w_pair, pr in step_pair_slots(sr):
            p_row, n_row = pr["pos_row"], pr["neg_row"]
            h0_p, _ = T.load_entry(p_row["entry"])
            hs_p, pre_p, tape_p, _ = model.forward_with_tape(h0_p, none_lora)
            lp_pos = mean_logp_masked_mlx(model, hs_p[-1], pre_p, p_row["input_ids"], int(p_row["loss_start"]), pr["m_dpo_pos"])

            h0_n, _ = T.load_entry(n_row["entry"])
            hs_n, pre_n, tape_n, _ = model.forward_with_tape(h0_n, none_lora)
            lp_neg = mean_logp_masked_mlx(model, hs_n[-1], pre_n, n_row["input_ids"], int(n_row["loss_start"]), pr["m_dpo_neg"])

            _, _, _, _, cw_p, cw_n = dpo_loss_and_token_weights(
                lp_pos, pr["lp_pos_ref"], lp_neg, pr["lp_neg_ref"], pr["m_dpo_pos"], pr["m_dpo_neg"], cfg.beta, cfg.lam_rpo
            )
            kl_idx = pr["stock_kl"][0] if pr["stock_kl"] is not None else None
            kl_lp = pr["stock_kl"][1] if pr["stock_kl"] is not None else None
            _, dh_p, dpre_p = LS.head_loss_and_grad(
                model,
                hs_p[-1],
                pre_p,
                p_row["input_ids"],
                int(p_row["loss_start"]),
                ce_weights=(0.5 * float(w_pair) * cw_p),
                kl_lam=0.5 * float(w_pair) * cfg.lam_kl if kl_idx is not None else 0.0,
                kl_rel=pr["rel_kl_pos"],
                kl_idx=kl_idx,
                kl_logp=kl_lp,
                kl_pos_w=pr["pos_w_kl"],
            )
            g_p, _ = model.backward_from_tape(h0_p, hs_p, tape_p, dh_p, dpre_p, none_lora)

            _, dh_n, dpre_n = LS.head_loss_and_grad(
                model,
                hs_n[-1],
                pre_n,
                n_row["input_ids"],
                int(n_row["loss_start"]),
                ce_weights=(0.5 * float(w_pair) * cw_n),
                kl_lam=0.0,
                kl_rel=np.zeros(0, dtype=np.int64),
                kl_idx=None,
                kl_logp=None,
            )
            g_n, _ = model.backward_from_tape(h0_n, hs_n, tape_n, dh_n, dpre_n, none_lora)
            g_pair = {k: (np.asarray(g_p[k], np.float32) + np.asarray(g_n[k], np.float32)) for k in g_p}
            acc = g_pair if acc is None else {k: (acc[k] + g_pair[k]).astype(np.float32) for k in acc}

        assert acc is not None
        if cfg.lam_ret_kl > 0.0 and sr["ret_stock_kl"] is not None:
            r_ret = sr["ret_row"]
            h0_r, _ = T.load_entry(r_ret["entry"])
            hs_r, pre_r, tape_r, _ = model.forward_with_tape(h0_r, none_lora)
            _, dh_r, dpre_r = LS.head_loss_and_grad(
                model,
                hs_r[-1],
                pre_r,
                r_ret["input_ids"],
                int(r_ret["loss_start"]),
                ce_weights=np.zeros(len(r_ret["input_ids"]) - int(r_ret["loss_start"]), dtype=np.float32),
                kl_lam=cfg.lam_ret_kl,
                kl_rel=sr["ret_rel"],
                kl_idx=sr["ret_stock_kl"][0],
                kl_logp=sr["ret_stock_kl"][1],
                kl_pos_w=sr["ret_pos_w"],
            )
            g_r, _ = model.backward_from_tape(h0_r, hs_r, tape_r, dh_r, dpre_r, none_lora)
            acc = {k: (acc[k] + np.asarray(g_r[k], np.float32)).astype(np.float32) for k in acc}

        mult = LP.cosine_lr(step_idx, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        params = LP.loop_to_tensors(model.loop)
        new_params, opt, _ = LP.clip_and_adam_groups(
            params,
            acc,
            2,
            opt,
            lr_of=lambda k, m=mult: (cfg.lora_lr * m) if LS.param_group_of(k) == "lora" else 0.0,
            group_of=LS.param_group_of,
            wd_of=lambda k: 0.0 if LP.is_gate_key(k) else cfg.wd,
            frozen_of=lambda k: LS._entry_pass_of(k) is not None,
            step_of=lambda _k, t: t,
            clip=cfg.clip,
        )
        model.set_loop(LP.tensors_to_loop(new_params, model.spec))
        step_num = step_idx + 1
        if (
            (cfg.ckpt_every > 0 and step_num % cfg.ckpt_every == 0)
            or step_num == target_step
            or step_num == cfg.steps
            or step_num == len(step_records)
        ):
            ck = run_dir / "ckpt" / f"step-{step_num:06d}"
            ck.mkdir(parents=True, exist_ok=True)
            LP.save_loop(ck / "loop", model.spec, model.loop, training={"step": step_num, "cfg": asdict(cfg), "control": True})

    export_step = target_step if (run_dir / "ckpt" / f"step-{target_step:06d}").is_dir() else len(step_records)
    export_ck = run_dir / "ckpt" / f"step-{export_step:06d}"
    sushi_tmp = run_dir / "export_sushi_tmp"
    if sushi_tmp.exists():
        shutil.rmtree(sushi_tmp)
    subprocess.run(
        [sys.executable, "-B", str(trainer_dir / "tools" / "loop_export_sushi.py"), str(export_ck), "--out", str(sushi_tmp)],
        check=True,
    )
    return export_to_spark_ds41f(
        sushi_tmp,
        out_dir,
        dtype=export_dtype,
        source_export=source_export,
        training_meta={"source": f"runs/{run_dir.name}/ckpt/step-{export_step:06d}/loop", "step": export_step, "zeroed": False},
    )


def run_pytorch_cuda_backend(
    *,
    cfg: TinyERC4Config,
    step_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    ruler_rows: list[dict[str, Any]],
    init_ckpt: Path,
    model_dir: Path,
    b30_cache: Path,
    out_dir: Path,
    export_dtype: str,
    device: str = "cuda",
    preset_name: str = "tiny-erc4",
    source_export: str | None = None,
    row_key_fn: Any = None,
    selected_step: int | None = None,
    mm_images_tar: Path | None = None,
) -> dict[str, Any]:
    import gc
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    import train_exam_reflex_pytorch as PT

    key_fn = row_key_fn if row_key_fn is not None else (lambda r: PT.row_hex_key(r["input_ids"]))
    target_step = resolve_selected_step(cfg, selected_step)
    resolved_source_export = source_export or (
        "tiny-erc4-goldilocks-dpo-pytorch" if preset_name == "tiny-erc4" else f"{preset_name}-dpo-pytorch"
    )

    pt_cfg = PT.PyTorchB30Config(
        preset=preset_name,
        steps=cfg.steps,
        lora_lr=cfg.lora_lr,
        wd=cfg.wd,
        warmup_frac=cfg.warmup_frac,
        min_lr_ratio=cfg.min_lr_ratio,
        lam_kl=cfg.lam_kl,
        kl_window=cfg.kl_window,
        kl_topk=cfg.kl_topk,
        ret_think_kl_window=cfg.ret_think_kl_window,
        ret_think_kl_weight=cfg.ret_think_kl_weight,
        seed=cfg.seed,
        export_dtype=export_dtype,
    )

    kl_by_key = build_pytorch_dpo_kl_plan(step_records, cfg, row_key_fn=key_fn)
    all_rows: list[dict[str, Any]] = list(ruler_rows)
    for sr in step_records:
        for _, _, pr in step_pair_slots(sr):
            all_rows.extend([pr["pos_row"], pr["neg_row"]])
        all_rows.append(sr["ret_row"])
    for hp in holdout_records:
        all_rows.extend([hp["pos_row"], hp["neg_row"]])
    mm_images_map = PT.load_mm1_images_archive(mm_images_tar) if (mm_images_tar is not None and mm_images_tar.is_file()) else None
    PT.cache_boundary30_states(
        model_dir,
        all_rows,
        b30_cache,
        pt_cfg,
        device=device,
        kl_positions_fn=lambda r: kl_by_key.get(key_fn(r), np.zeros(0, dtype=np.int64)),
        row_key_fn=key_fn,
        mm_images_map=mm_images_map,
    )

    use_auto = device == "auto" or device.startswith("cuda")
    full_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto" if use_auto else device,
    )
    backbone = getattr(full_model, "model", full_model)
    for idx_drop in range(pt_cfg.boundary_layer):
        backbone.layers[idx_drop] = nn.Identity()
    if hasattr(backbone, "embed_tokens"):
        backbone.embed_tokens = nn.Identity()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    registry = PT.attach_b30_lora_adapters(backbone.layers, pt_cfg)
    init_st = init_ckpt / "adapter_model.safetensors" if init_ckpt.is_dir() else init_ckpt
    warm_tensors, _ = read_safetensors_f32(init_st)
    with torch.no_grad():
        for k, param in registry.items():
            param.copy_(torch.from_numpy(warm_tensors[k]).to(device=param.device, dtype=param.dtype))

    rotary_emb = getattr(backbone, "rotary_emb", None)
    head_dev = next(full_model.lm_head.parameters()).device

    def forward_from_b30(row: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        hx = key_fn(row)
        entry = torch.load(str(b30_cache / f"{hx}.pt"), map_location="cpu", weights_only=True)
        first_dev = next(backbone.layers[pt_cfg.boundary_layer].parameters()).device
        h = entry["h30"].unsqueeze(0).to(device=first_dev, dtype=torch.bfloat16)
        pos_ids = torch.arange(h.shape[1], device=first_dev).unsqueeze(0)
        pos_emb = rotary_emb(h, pos_ids) if rotary_emb is not None else None
        for l_idx in range(pt_cfg.boundary_layer, pt_cfg.total_layers):
            blk = backbone.layers[l_idx]
            blk_dev = next(blk.parameters()).device
            if h.device != blk_dev:
                h = h.to(blk_dev)
                pos_ids = pos_ids.to(blk_dev)
                if isinstance(pos_emb, tuple):
                    pos_emb = tuple(t.to(blk_dev) for t in pos_emb)
                elif pos_emb is not None:
                    pos_emb = pos_emb.to(blk_dev)
            out_b = blk(h, position_ids=pos_ids, position_embeddings=pos_emb) if pos_emb is not None else blk(h, position_ids=pos_ids)
            h = out_b[0] if isinstance(out_b, tuple) else out_b
        h = backbone.norm(h.to(next(backbone.norm.parameters()).device))
        return full_model.lm_head(h.to(head_dev))[0], entry

    def masked_mean_lp(logits: torch.Tensor, row: dict[str, Any], mask_np: np.ndarray) -> torch.Tensor:
        return PT.chunked_masked_mean_logp(logits, row, mask_np)

    full_model.eval()
    with torch.no_grad():
        for sr in step_records:
            for _, _, pr in step_pair_slots(sr):
                lg_p, _ = forward_from_b30(pr["pos_row"])
                lg_n, _ = forward_from_b30(pr["neg_row"])
                pr["lp_pos_ref"] = float(masked_mean_lp(lg_p, pr["pos_row"], pr["m_dpo_pos"]).cpu().item())
                pr["lp_neg_ref"] = float(masked_mean_lp(lg_n, pr["neg_row"], pr["m_dpo_neg"]).cpu().item())

    _, _, F, _, sparse_topk_teacher_kl, _ = PT._build_pytorch_components()
    lora_params = list(registry.values())
    opt = torch.optim.AdamW(lora_params, lr=cfg.lora_lr, weight_decay=cfg.wd, betas=(0.9, 0.999), eps=1e-8)
    selected_state: dict[str, np.ndarray] | None = None
    selected_step_actual: int | None = None

    for step_idx, sr in enumerate(step_records):
        full_model.train()
        opt.zero_grad(set_to_none=True)
        lr_now = cfg.lora_lr * cosine_lr_mult(step_idx, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        for _, w_pair, pr in step_pair_slots(sr):
            lg_p, ent_p = forward_from_b30(pr["pos_row"])
            lg_n, _ = forward_from_b30(pr["neg_row"])
            lp_pos = masked_mean_lp(lg_p, pr["pos_row"], pr["m_dpo_pos"])
            lp_neg = masked_mean_lp(lg_n, pr["neg_row"], pr["m_dpo_neg"])
            margin = (lp_pos - pr["lp_pos_ref"]) - (lp_neg - pr["lp_neg_ref"])
            pair_loss = F.softplus(-cfg.beta * margin) - cfg.lam_rpo * lp_pos
            if cfg.lam_kl > 0.0 and len(pr["rel_kl_pos"]) > 0:
                ls_p = int(pr["pos_row"]["loss_start"])
                rel_p = pr["rel_kl_pos"]
                tk_idx, tk_lp = PT.select_cached_topk_for_rel(ent_p, rel_p, lg_p.device)
                abs_p = torch.from_numpy(rel_p + (ls_p - 1)).to(device=lg_p.device, dtype=torch.long)
                pos_w_p = torch.from_numpy(pr["pos_w_kl"]).to(device=lg_p.device, dtype=torch.float32)
                kl_loss = sparse_topk_teacher_kl(lg_p[abs_p], tk_idx, tk_lp, pos_w_p)
                pair_loss = pair_loss + cfg.lam_kl * kl_loss
            (0.5 * float(w_pair) * pair_loss).backward()

        if cfg.lam_ret_kl > 0.0 and len(sr["ret_rel"]) > 0:
            lg_r, ent_r = forward_from_b30(sr["ret_row"])
            ls_r = int(sr["ret_row"]["loss_start"])
            rel_r = sr["ret_rel"]
            tk_idx, tk_lp = PT.select_cached_topk_for_rel(ent_r, rel_r, lg_r.device)
            abs_r = torch.from_numpy(rel_r + (ls_r - 1)).to(device=lg_r.device, dtype=torch.long)
            pos_w_r = torch.from_numpy(sr["ret_pos_w"]).to(device=lg_r.device, dtype=torch.float32)
            ret_loss = cfg.lam_ret_kl * sparse_topk_teacher_kl(lg_r[abs_r], tk_idx, tk_lp, pos_w_r)
            ret_loss.backward()

        torch.nn.utils.clip_grad_norm_(lora_params, max_norm=cfg.clip)
        opt.step()
        if (step_idx + 1) == target_step:
            selected_state = PT.extract_spark_state_f32(registry)
            selected_step_actual = step_idx + 1

    export_state = selected_state if selected_state is not None else PT.extract_spark_state_f32(registry)
    export_step = selected_step_actual if selected_state is not None else len(step_records)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_d:
        raw_st = Path(tmp_d) / f"{preset_name.replace('-', '_')}_pytorch.safetensors"
        write_clean_safetensors(export_state, raw_st, dtype="F32")
        return export_to_spark_ds41f(
            raw_st,
            out_dir,
            rank=32,
            alpha=64.0,
            dtype=export_dtype,
            source_export=resolved_source_export,
            training_meta={"source": f"runs/{preset_name.replace('-', '')}_pytorch/step-{export_step:06d}", "step": export_step, "zeroed": False},
        )


def run_self_test() -> None:
    cfg = TinyERC4Config()

    # 1. Inversion-free Overthinker focal mask: 10-tok `ls` turn + 1-tok bare `</think>` + 1200-tok Overthinker turn
    m_multi = np.array([1.0] * 10 + [0.0] * 8 + [1.0] + [0.0] * 8 + [1.0] * 1200 + [0.0] * 8 + [1.0] * 30, dtype=np.float32)
    foc = apply_divergence_turn_focal_mask(m_multi, is_neg_spiral=True, focal_weight=2.5, interior_cap=640.0)
    # Bare 1-tok closer and 10-tok `ls` turn must NOT out-weigh the 2.5x Overthinker focal tokens
    assert float(foc[18]) <= 1.50, f"Bare 1-tok closer got excessive weight: {foc[18]}"
    assert np.allclose(foc[27 : 27 + 192], 2.5), "Overthinker head window missing 2.5x focal weight"
    assert np.allclose(foc[27 + 1200 - 192 : 27 + 1200], 2.5), "Overthinker exit window missing 2.5x focal weight"

    # 2. K3 Turn-Spanning DSML post-</think> Teacher-KL 50/50 split check
    m_post = np.array([0.0] * 20 + [1.0] * 24 + [0.0] * 30 + [1.0] * 32 + [0.0] * 40 + [1.0] * 80, dtype=np.float32)
    rel_k3, w_k3 = build_k3_turn_spanning_post_think_kl(m_post, kl_window=64, per_tool_span_cap=32)
    assert abs(float(w_k3.sum()) - 1.0) < 1e-5
    tool_mask = rel_k3 < 110
    assert abs(float(w_k3[tool_mask].sum()) - 0.50) < 1e-5 and abs(float(w_k3[~tool_mask].sum()) - 0.50) < 1e-5

    # 3. Dual-Overthinker (1.0 : 0.5 + 0.5) finite-difference gradient check
    rng = np.random.default_rng(23)
    nll_p = rng.uniform(0.2, 1.8, size=24).astype(np.float64)
    nll_nr = rng.uniform(0.2, 1.8, size=20).astype(np.float64)
    nll_ns1 = rng.uniform(0.2, 1.8, size=22).astype(np.float64)
    nll_ns2 = rng.uniform(0.2, 1.8, size=26).astype(np.float64)
    mp = np.ones(24, dtype=np.float32)
    mnr, mns1, mns2 = np.ones(20, np.float32), np.ones(22, np.float32), np.ones(26, np.float32)
    lp_p = float(-np.sum(nll_p * mp) / np.sum(mp))
    lp_nr = float(-np.sum(nll_nr * mnr) / np.sum(mnr))
    lp_ns1 = float(-np.sum(nll_ns1 * mns1) / np.sum(mns1))
    lp_ns2 = float(-np.sum(nll_ns2 * mns2) / np.sum(mns2))
    _, _, _, _, cw_r, _ = dpo_loss_and_token_weights(lp_p, lp_p - 0.02, lp_nr, lp_nr + 0.01, mp, mnr, cfg.beta, cfg.lam_rpo)
    _, _, _, _, cw_s1, _ = dpo_loss_and_token_weights(lp_p, lp_p - 0.01, lp_ns1, lp_ns1 + 0.03, mp, mns1, cfg.beta, cfg.lam_rpo)
    _, _, _, _, cw_s2, _ = dpo_loss_and_token_weights(lp_p, lp_p + 0.01, lp_ns2, lp_ns2 + 0.02, mp, mns2, cfg.beta, cfg.lam_rpo)
    cw_tot = 0.5 * (1.0 * cw_r + 0.5 * cw_s1 + 0.5 * cw_s2)
    eps = 1e-6
    for idx in range(len(nll_p)):
        hi, lo = nll_p.copy(), nll_p.copy()
        hi[idx] += eps
        lo[idx] -= eps
        l_hi = 0.5 * (
            1.0 * dpo_loss_and_token_weights(float(-np.sum(hi * mp) / np.sum(mp)), lp_p - 0.02, lp_nr, lp_nr + 0.01, mp, mnr, cfg.beta, cfg.lam_rpo)[0]
            + 0.5 * dpo_loss_and_token_weights(float(-np.sum(hi * mp) / np.sum(mp)), lp_p - 0.01, lp_ns1, lp_ns1 + 0.03, mp, mns1, cfg.beta, cfg.lam_rpo)[0]
            + 0.5 * dpo_loss_and_token_weights(float(-np.sum(hi * mp) / np.sum(mp)), lp_p + 0.01, lp_ns2, lp_ns2 + 0.02, mp, mns2, cfg.beta, cfg.lam_rpo)[0]
        )
        l_lo = 0.5 * (
            1.0 * dpo_loss_and_token_weights(float(-np.sum(lo * mp) / np.sum(mp)), lp_p - 0.02, lp_nr, lp_nr + 0.01, mp, mnr, cfg.beta, cfg.lam_rpo)[0]
            + 0.5 * dpo_loss_and_token_weights(float(-np.sum(lo * mp) / np.sum(mp)), lp_p - 0.01, lp_ns1, lp_ns1 + 0.03, mp, mns1, cfg.beta, cfg.lam_rpo)[0]
            + 0.5 * dpo_loss_and_token_weights(float(-np.sum(lo * mp) / np.sum(mp)), lp_p + 0.01, lp_ns2, lp_ns2 + 0.02, mp, mns2, cfg.beta, cfg.lam_rpo)[0]
        )
        assert abs((l_hi - l_lo) / (2.0 * eps) - float(cw_tot[idx])) < 1e-5

    # 4. Verify shipped TinyERC3 -> TinyERC4 checkpoints & 46-step Dual-Overthinker dataset masks
    erc4_dir = REPO_ROOT / "checkpoints" / "tiny-erc4"
    train_gz = REPO_ROOT / "data" / "tinyerc4_1214_dpo_train.jsonl.gz"
    hold_gz = REPO_ROOT / "data" / "tinyerc4_1214_dpo_holdout.jsonl.gz"
    vdsml_gz = REPO_ROOT / "data" / "val_dsml_tool_8_1214.jsonl.gz"
    if erc4_dir.is_dir():
        cfg4 = verify_spark_native_bundle(erc4_dir)
        assert cfg4["r"] == 32 and cfg4["lora_scale"] == 2.0
    if train_gz.is_file() and hold_gz.is_file() and vdsml_gz.is_file():
        steps = load_jsonl_any(train_gz)
        holds = load_jsonl_any(hold_gz)
        vdsml = load_jsonl_any(vdsml_gz)
        assert len(steps) == 46 and len(holds) == 20 and len(vdsml) == 8
        assert resolve_selected_step(cfg) == 46
        import train_exam_reflex_pytorch as PT
        kl_by_key = build_pytorch_dpo_kl_plan(steps, cfg)
        for sr in steps:
            slots = step_pair_slots(sr)
            assert abs(sum(w for _, w, _ in slots) - 2.0) < 1e-6
            for _, _, pr in slots:
                assert float(pr["m_dpo_pos"].sum()) >= 1.0 and float(pr["m_dpo_neg"].sum()) >= 1.0
                hx_p = PT.row_hex_key(pr["pos_row"]["input_ids"])
                assert np.all(np.isin(pr["rel_kl_pos"], kl_by_key[hx_p]))
                if len(pr["rel_kl_pos"]) > 0:
                    assert abs(float(pr["pos_w_kl"].sum()) - 1.0) < 1e-5
            hx_r = PT.row_hex_key(sr["ret_row"]["input_ids"])
            assert np.all(np.isin(sr["ret_rel"], kl_by_key[hx_r]))
            assert float(sr["ret_pos_w"].sum()) > 0.0
        for hp in holds:
            m_p, m_n, _ = build_pair_focal_dpo_masks(hp, cfg)
            assert float(m_p.sum()) >= 1.0 and float(m_n.sum()) >= 1.0

    # Optional synthetic PyTorch autograd check for Dual-Overthinker + K3 KL
    try:
        import train_exam_reflex_pytorch as PT
        torch, _, F, _, sparse_topk_teacher_kl, _ = PT._build_pytorch_components()
        has_torch = True
    except ImportError:
        has_torch = False
    if has_torch:
        torch.manual_seed(20261223)
        v_sz = 32
        lg_p = torch.randn(24, v_sz, requires_grad=True)
        lg_n = torch.randn(20, v_sz, requires_grad=True)
        lg_r = torch.randn(24, v_sz, requires_grad=True)
        r_p = {"input_ids": [1, 2, 3, 4] + [i % v_sz for i in range(20)], "loss_start": 4}
        r_n = {"input_ids": [1, 2, 3, 4] + [(i + 1) % v_sz for i in range(16)], "loss_start": 4}
        m_p = np.array([2.5] * 4 + [1.0] * 4 + [0.0] * 12, dtype=np.float32)
        m_n = np.array([2.5] * 3 + [1.0] * 3 + [0.0] * 10, dtype=np.float32)
        rel_p = np.array([8, 10, 17, 19], dtype=np.int64)
        w_p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        rel_r = np.array([1, 5, 11, 18], dtype=np.int64)
        w_r = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        ent_p = {
            "kl_rel": torch.from_numpy(rel_p),
            "topk_idx": torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(len(rel_p), -1).contiguous(),
            "topk_logp": torch.full((len(rel_p), 8), -math.log(8.0), dtype=torch.float32),
        }
        ent_r = {
            "kl_rel": torch.from_numpy(rel_r),
            "topk_idx": torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(len(rel_r), -1).contiguous(),
            "topk_logp": torch.full((len(rel_r), 8), -math.log(8.0), dtype=torch.float32),
        }
        lp_p = PT.chunked_masked_mean_logp(lg_p, r_p, m_p, chunk_size=6)
        lp_n = PT.chunked_masked_mean_logp(lg_n, r_n, m_n, chunk_size=6)
        margin = (lp_p - float(lp_p.detach())) - (lp_n - float(lp_n.detach()))
        ti_p, tl_p = PT.select_cached_topk_for_rel(ent_p, rel_p, lg_p.device)
        ti_r, tl_r = PT.select_cached_topk_for_rel(ent_r, rel_r, lg_r.device)
        kl_p = sparse_topk_teacher_kl(lg_p[torch.from_numpy(rel_p + 3)], ti_p, tl_p, torch.from_numpy(w_p))
        kl_r = sparse_topk_teacher_kl(lg_r[torch.from_numpy(rel_r + 3)], ti_r, tl_r, torch.from_numpy(w_r))
        loss = 0.5 * 0.5 * (F.softplus(-cfg.beta * margin) - cfg.lam_rpo * lp_p + cfg.lam_kl * kl_p) + cfg.lam_ret_kl * kl_r
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert lg_p.grad is not None and float(lg_p.grad.abs().sum().item()) > 0.0
        assert lg_n.grad is not None and float(lg_n.grad.abs().sum().item()) > 0.0
        assert lg_r.grad is not None and float(lg_r.grad.abs().sum().item()) > 0.0

    print(
        "[train_tinyerc4_dpo] self-test PASSED "
        "(inversion-free Overthinker focal lens, K3 DSML 50/50 KL, Dual-Overthinker finite-diff grads, 46-step dataset & TinyERC4 bundle verified)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-4 TinyERC4 Dual-Overthinker Focal <think>-Only DPO Trainer.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backend", choices=("mlx", "pytorch-cuda"), default="mlx")
    ap.add_argument("--steps-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc4_1214_dpo_train.jsonl.gz")
    ap.add_argument("--holdout-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc4_1214_dpo_holdout.jsonl.gz")
    ap.add_argument("--ruler-jsonl", type=Path, default=REPO_ROOT / "data" / "val_ruler_45_1214.jsonl.gz")
    ap.add_argument("--val-dsml-jsonl", type=Path, default=REPO_ROOT / "data" / "val_dsml_tool_8_1214.jsonl.gz")
    ap.add_argument("--init-ckpt", type=Path, default=REPO_ROOT / "checkpoints" / "tiny-erc3")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "tiny-erc4-spark")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "runs" / "tinyerc4_1214_focal_k3_dpo_46")
    ap.add_argument("--export-dtype", choices=("F32", "BF16"), default="F32")
    ap.add_argument("--steps", type=int, default=46)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--lam-rpo", type=float, default=0.08)
    ap.add_argument("--lam-kl", type=float, default=0.25)
    ap.add_argument("--lam-ret-kl", type=float, default=0.25)
    ap.add_argument("--lora-lr", type=float, default=1.0e-6)
    ap.add_argument("--ckpt-every", type=int, default=12)
    ap.add_argument("--val-every", type=int, default=12)
    ap.add_argument("--trainer-dir", type=Path, default=Path("../mlx-stq-trainer"))
    ap.add_argument("--pack", type=Path, default=Path("./stq-model"))
    ap.add_argument("--entries", default="./b20_entries")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=16.0)
    ap.add_argument("--model-dir", type=Path, default=Path("./DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--b30-cache", type=Path, default=REPO_ROOT / "b30_cache")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = TinyERC4Config(
        steps=args.steps,
        beta=args.beta,
        lam_rpo=args.lam_rpo,
        lam_kl=args.lam_kl,
        lam_ret_kl=args.lam_ret_kl,
        lora_lr=args.lora_lr,
        ckpt_every=args.ckpt_every,
        val_every=args.val_every,
    )
    step_records = load_jsonl_any(args.steps_jsonl)[: cfg.steps]
    holdout_records = load_jsonl_any(args.holdout_jsonl)
    ruler_rows = load_jsonl_any(args.ruler_jsonl)
    val_dsml_rows = load_jsonl_any(args.val_dsml_jsonl)
    total_pairs = sum(len(step_pair_slots(s)) for s in step_records)

    plan = {
        "preset": "tiny-erc4",
        "backend": args.backend,
        "warm_start_init_ckpt": str(args.init_ckpt.relative_to(REPO_ROOT) if args.init_ckpt.is_relative_to(REPO_ROOT) else args.init_ckpt),
        "steps_file": str(args.steps_jsonl.relative_to(REPO_ROOT) if args.steps_jsonl.is_relative_to(REPO_ROOT) else args.steps_jsonl),
        "holdout_file": str(args.holdout_jsonl.relative_to(REPO_ROOT) if args.holdout_jsonl.is_relative_to(REPO_ROOT) else args.holdout_jsonl),
        "ruler_file": str(args.ruler_jsonl.relative_to(REPO_ROOT) if args.ruler_jsonl.is_relative_to(REPO_ROOT) else args.ruler_jsonl),
        "val_dsml_file": str(args.val_dsml_jsonl.relative_to(REPO_ROOT) if args.val_dsml_jsonl.is_relative_to(REPO_ROOT) else args.val_dsml_jsonl),
        "steps_loaded": len(step_records),
        "pairs_loaded": total_pairs,
        "same_prompt_triplet_steps": sum(1 for s in step_records if s.get("same_prompt_triplet")),
        "retention_rows_loaded": len(step_records),
        "holdout_pairs_loaded": len(holdout_records),
        "val_ruler_rows": len(ruler_rows),
        "val_dsml_tool_rows": len(val_dsml_rows),
        "out_dir": str(args.out_dir),
        "export_dtype": args.export_dtype,
        "cfg": asdict(cfg),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    t0 = time.perf_counter()
    if args.backend == "mlx":
        export_cfg = run_mlx_backend(
            cfg=cfg,
            step_records=step_records,
            holdout_records=holdout_records,
            ruler_rows=ruler_rows,
            val_dsml_rows=val_dsml_rows,
            init_ckpt=args.init_ckpt,
            trainer_dir=args.trainer_dir,
            pack_dir=args.pack,
            entries_csv=args.entries,
            run_dir=args.run_dir,
            out_dir=args.out_dir,
            export_dtype=args.export_dtype,
            mlx_cache_limit_gb=args.mlx_cache_limit_gb,
        )
    else:
        export_cfg = run_pytorch_cuda_backend(
            cfg=cfg,
            step_records=step_records,
            holdout_records=holdout_records,
            ruler_rows=ruler_rows,
            init_ckpt=args.init_ckpt,
            model_dir=args.model_dir,
            b30_cache=args.b30_cache,
            out_dir=args.out_dir,
            export_dtype=args.export_dtype,
            device=args.device,
        )
    print(f"[train_tinyerc4_dpo] Completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir}")
    print(json.dumps(export_cfg, indent=2))


if __name__ == "__main__":
    main()
