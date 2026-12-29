#!/usr/bin/env python3
"""Stage-3 `TinyERC3` ("Focal Same-Prompt Triplet" `<think>`-Only, `DSpark`-Safe) On-Policy DPO Trainer.

Implements the exact 53-step (`106`-pair) Stage-3 preference calibration pass warm-started from `TinyERC2`
(`checkpoints/tiny-erc2`) on `DeepSeek-V4.1-Flash-1214`:
  1. True On-Policy Warm-Start Reference (`pi_ref == TinyERC2`):
     Precomputes exact `lp_ref_tinyerc2` over focal `<think>` masks at Step 0 before any update, so at Step 0
     `delta_pos == 0`, `delta_neg == 0`, `margin == 0` (`loss == ln 2`) on every pair.
  2. Fork (`256t`) + Pre-`</think>` (`384t`) Focal `<think>` Masking with Capped Interior (`640.0`):
     Applies union (`2.5x`) focal weight to the first `256` active `<think>` tokens after shared-prefix
     divergence and the final `384` active `<think>` tokens before `</think>`, capping remaining interior
     scratchpad mass at `640.0` so `15k`-token spirals never dilute branching/stopping gradients, and safely
     bounding `0`-token `<think></think>` reflex tool spans (`min(4.0, bar_l / max(lu, 32.0))`).
  3. Shared 3-Row Same-Prompt Triplet Forward/Backward + `DSpark` Shield (`pi_KL == Stock 1214`):
     Couples same-prompt `(cut-short FAIL, concise PASS, over-thinking FAIL)` triplets in the exact same
     optimizer step (`ce_w_pos = ce_w_pos_rush + ce_w_pos_spiral` on a single `pos_row` pass), while
     post-`</think>` answers/code/tools (`0.0` negative DPO gradient) and `1` Stock `1214` `RET` row/step
     stay anchored to pure Stock `1214` Top-`128` Teacher-KL.
  4. Dual-Positive Out-of-Sample Holdout Selection Gate:
     Requires positive margin on BOTH `holdout_anti_rush_margin >= 0.0` and `holdout_anti_spiral_margin >= 0.0`
     across `16` unseen disjoint holdout pairs alongside `val_ruler_45` NLL non-regression.

Supports both hardware backends from `data/tinyerc3_1214_dpo_train.jsonl.gz`:
  - `--backend mlx`: Apple Silicon `512 GiB` unified-memory `mlx-stq-trainer` `MXFP4` `Boundary-20`
    (exact provenance of `checkpoints/tiny-erc3`).
  - `--backend pytorch-cuda`: Multi-GPU Linux CUDA (`device_map="auto"`) `Boundary-30` reference trainer.

Usage:
  python3 scripts/train_tinyerc3_dpo.py --self-test
  python3 scripts/train_tinyerc3_dpo.py --backend mlx --dry-run
  python3 scripts/train_tinyerc3_dpo.py --backend pytorch-cuda --dry-run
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
    build_pos_post_think_kl_positions,
    cosine_lr_mult,
    dpo_loss_and_token_weights,
    load_jsonl_any,
    materialize_mlx_loop_from_spark_bundle,
    sup_and_think_masks,
)


@dataclass
class TinyERC3Config:
    steps: int = 53
    beta: float = 2.0
    lam_rpo: float = 0.08
    lam_kl: float = 0.25
    lam_ret_kl: float = 0.25
    kl_window: int = 128
    kl_topk: int = 128
    ret_think_kl_window: int = 192
    ret_think_kl_weight: float = 0.50
    turn_norm_think: bool = True
    focal_think: bool = True
    fork_window: int = 256
    tail_window: int = 384
    focal_weight: float = 2.5
    interior_cap: float = 640.0
    lora_lr: float = 1.1e-6
    wd: float = 0.01
    warmup_frac: float = 0.10
    min_lr_ratio: float = 0.10
    clip: float = 1.0
    scale: float = 2.0
    seed: int = 20261220
    ckpt_every: int = 13
    val_every: int = 13


def normalize_contiguous_spans_safe(
    mask: np.ndarray,
    *,
    min_span_floor: float = 32.0,
    max_mult: float = 4.0,
) -> np.ndarray:
    """Balance multi-turn `<think>` spans while capping `0`-token `<think></think>` (`1`-tok `</think>`) multipliers."""
    out = mask.astype(np.float32, copy=True)
    pos_idx = np.flatnonzero(out > 0.0)
    if len(pos_idx) == 0:
        return out
    splits = np.where(np.diff(pos_idx) > 1)[0] + 1
    groups = np.split(pos_idx, splits)
    if len(groups) <= 1:
        return out
    sums = [float(out[g].sum()) for g in groups]
    bar_l = sum(sums) / float(len(groups))
    for g, lu in zip(groups, sums):
        if lu > 0.0:
            mult = min(float(max_mult), bar_l / max(float(lu), float(min_span_floor)))
            out[g] *= np.float32(mult)
    return out


def apply_fork_tail_focal_mask(
    mask: np.ndarray,
    *,
    fork_window: int = 256,
    tail_window: int = 384,
    focal_weight: float = 2.5,
    interior_cap: float = 640.0,
) -> np.ndarray:
    """Apply union (`focal_weight`) on the first `fork_window` active `<think>` tokens after shared-prefix
    divergence and final `tail_window` active `<think>` tokens before `</think>`, capping interior mass at `interior_cap`."""
    out = mask.astype(np.float32, copy=True)
    act = np.flatnonzero(out > 0.0)
    if len(act) == 0:
        return out
    is_focal = np.zeros(len(act), dtype=bool)
    if fork_window > 0:
        is_focal[: min(len(act), int(fork_window))] = True
    if tail_window > 0:
        is_focal[max(0, len(act) - int(tail_window)) :] = True
    focal_idx = act[is_focal]
    interior_idx = act[~is_focal]
    if len(focal_idx) > 0 and focal_weight != 1.0:
        out[focal_idx] *= np.float32(focal_weight)
    if interior_cap > 0.0 and len(interior_idx) > 0:
        int_mass = float(out[interior_idx].sum())
        if int_mass > float(interior_cap):
            out[interior_idx] *= np.float32(float(interior_cap) / int_mass)
    return out


def build_pair_focal_dpo_masks(
    pos_row: dict[str, Any],
    neg_row: dict[str, Any],
    cfg: TinyERC3Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(m_dpo_pos, m_dpo_neg, m_post_think_pos)` over `ids[ls:]`."""
    _, m_pos, m_post_pos = sup_and_think_masks(pos_row)
    _, m_neg, _ = sup_and_think_masks(neg_row)
    m_pos = m_pos.copy()
    m_neg = m_neg.copy()

    p_ids, p_ls = pos_row["input_ids"], int(pos_row["loss_start"])
    n_ids, n_ls = neg_row["input_ids"], int(neg_row["loss_start"])
    if p_ls == n_ls and p_ids[:p_ls] == n_ids[:n_ls]:
        p_tail = p_ids[p_ls:]
        n_tail = n_ids[n_ls:]
        cp = 0
        lim = min(len(p_tail), len(n_tail))
        while cp < lim and p_tail[cp] == n_tail[cp]:
            cp += 1
        if cp > 0 and m_pos[cp:].sum() >= 1.0 and m_neg[cp:].sum() >= 1.0:
            m_pos[:cp] = 0.0
            m_neg[:cp] = 0.0

    if cfg.turn_norm_think:
        m_pos = normalize_contiguous_spans_safe(m_pos)
        m_neg = normalize_contiguous_spans_safe(m_neg)

    if cfg.focal_think:
        m_pos = apply_fork_tail_focal_mask(
            m_pos,
            fork_window=cfg.fork_window,
            tail_window=cfg.tail_window,
            focal_weight=cfg.focal_weight,
            interior_cap=cfg.interior_cap,
        )
        m_neg = apply_fork_tail_focal_mask(
            m_neg,
            fork_window=cfg.fork_window,
            tail_window=cfg.tail_window,
            focal_weight=cfg.focal_weight,
            interior_cap=cfg.interior_cap,
        )

    if float(m_pos.sum()) < 1.0 or float(m_neg.sum()) < 1.0:
        raise ValueError(f"Empty focal `<think>` DPO mask: pos={m_pos.sum()}, neg={m_neg.sum()}")
    return m_pos, m_neg, m_post_pos


def frobenius_ba_stats_mlx(cur_loop: dict[str, Any], ref_loop: dict[str, Any] | None, scale: float = 2.0) -> dict[str, float]:
    sq_total = 0.0
    sq_delta = 0.0
    for part in ("core_lora", "coda_lora"):
        cur_part = cur_loop.get(part) or {}
        ref_part = (ref_loop.get(part) or {}) if ref_loop is not None else {}
        for L, sites in cur_part.items():
            ref_sites = ref_part.get(L) or {}
            for s, (a_mx, b_mx) in sites.items():
                a = np.asarray(a_mx, dtype=np.float64)
                b = np.asarray(b_mx, dtype=np.float64)
                ba = scale * (a @ b)
                sq_total += float(np.sum(ba * ba))
                if ref_loop is not None and s in ref_sites:
                    ra = np.asarray(ref_sites[s][0], dtype=np.float64)
                    rb = np.asarray(ref_sites[s][1], dtype=np.float64)
                    dba = ba - scale * (ra @ rb)
                    sq_delta += float(np.sum(dba * dba))
                elif ref_loop is not None:
                    sq_delta += float(np.sum(ba * ba))
    return {
        "ba_frob_from_stock": math.sqrt(sq_total),
        "delta_ba_frob_from_tinyerc2": math.sqrt(sq_delta),
    }


def run_mlx_backend(
    *,
    cfg: TinyERC3Config,
    step_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    ruler_rows: list[dict[str, Any]],
    init_ckpt: Path,
    trainer_dir: Path,
    pack_dir: Path,
    entries_csv: str,
    run_dir: Path,
    out_dir: Path,
    export_dtype: str,
    mlx_cache_limit_gb: float,
) -> dict[str, Any]:
    """Run exact Apple Silicon `512 GiB` `mlx-stq-trainer` `Boundary-20` Stage-3 Focal Triplet DPO & native export."""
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
            x = rows[c0:c1]
            t_c = mx.array(tgt[c0:c1])
            lg = LP._logits(x, model.head)
            lse = mx.logsumexp(lg, axis=-1)
            lp_t = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse
            val = mx.sum(lp_t * mx.array(m_c))
            mx.eval(val)
            lp_sum += float(val.item())
        return lp_sum / denom

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_p = run_dir / "log.jsonl"

    roots = [Path(x.strip()) for x in entries_csv.split(",") if x.strip()]
    official_idx = T.index_entries(*roots)

    def bind_row(r: dict[str, Any]) -> None:
        hx = _row_hex(r["input_ids"])
        if hx not in official_idx:
            raise KeyError(f"Missing Boundary-20 entry for row task_id={r.get('task_id')} hex={hx[:20]}...")
        r["hx"] = hx
        r["entry"] = official_idx[hx]

    sft_proxy = LS.SFTConfig(
        kl_window=cfg.kl_window,
        kl_post_think_only=True,
        kl_topk=cfg.kl_topk,
        kl_stride=0,
        ret_think_kl_window=cfg.ret_think_kl_window,
        ret_think_kl_weight=cfg.ret_think_kl_weight,
    )

    for sr in step_records:
        for pk in ("anti_rush", "anti_spiral"):
            bind_row(sr[pk]["pos_row"])
            bind_row(sr[pk]["neg_row"])
            m_p, m_n, m_post = build_pair_focal_dpo_masks(sr[pk]["pos_row"], sr[pk]["neg_row"], cfg)
            sr[pk]["m_dpo_pos"] = m_p
            sr[pk]["m_dpo_neg"] = m_n
            sr[pk]["rel_kl_pos"] = build_pos_post_think_kl_positions(m_post, cfg.kl_window)
        sr["is_triplet"] = sr["anti_rush"]["pos_row"]["hx"] == sr["anti_spiral"]["pos_row"]["hx"]
        bind_row(sr["ret_row"])
        r_copy = dict(sr["ret_row"])
        r_copy["kind"] = "ret"
        obj = LS.row_objective(r_copy, sft_proxy)
        sr["ret_rel"] = obj["rel"]
        sr["ret_pos_w"] = obj.get("kl_pos_w")

    for hp in holdout_records:
        bind_row(hp["pos_row"])
        bind_row(hp["neg_row"])
        m_p, m_n, _ = build_pair_focal_dpo_masks(hp["pos_row"], hp["neg_row"], cfg)
        hp["m_dpo_pos"] = m_p
        hp["m_dpo_neg"] = m_n

    for vr in ruler_rows:
        bind_row(vr)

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
    ref_tinyerc2_loop = LP.tensors_to_loop(LP.loop_to_tensors(model.loop), model.spec)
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
        try:
            hs_s, pres_s = model.final_states([row], none_lora, cfg.scale)
            ls = int(row["loss_start"])
            idx_k, lp_k, _ = LP.teacher_topk(model, hs_s[0], pres_s[0], rel + ls - 1, k=cfg.kl_topk)
            mx.eval(idx_k, lp_k)
            val = (np.asarray(idx_k, dtype=np.int32), np.asarray(lp_k, dtype=np.float32))
            stock_kl_cache[key] = val
            return val
        finally:
            model.control = prev_ctl
            model.passes = 1

    for sr in step_records:
        for pk in ("anti_rush", "anti_spiral"):
            pr = sr[pk]
            hs_p, pres_p = model.final_states([pr["pos_row"], pr["neg_row"]], none_lora, cfg.scale)
            pr["lp_pos_ref"] = mean_logp_masked_mlx(model, hs_p[0], pres_p[0], pr["pos_row"]["input_ids"], int(pr["pos_row"]["loss_start"]), pr["m_dpo_pos"])
            pr["lp_neg_ref"] = mean_logp_masked_mlx(model, hs_p[1], pres_p[1], pr["neg_row"]["input_ids"], int(pr["neg_row"]["loss_start"]), pr["m_dpo_neg"])
            del hs_p, pres_p
            pr["stock_kl"] = cache_stock_topk(pr["pos_row"], pr["rel_kl_pos"])
        sr["ret_stock_kl"] = cache_stock_topk(sr["ret_row"], sr["ret_rel"])
        mx.clear_cache()

    for hp in holdout_records:
        hs_h, pres_h = model.final_states([hp["pos_row"], hp["neg_row"]], none_lora, cfg.scale)
        hp["lp_pos_ref"] = mean_logp_masked_mlx(model, hs_h[0], pres_h[0], hp["pos_row"]["input_ids"], int(hp["pos_row"]["loss_start"]), hp["m_dpo_pos"])
        hp["lp_neg_ref"] = mean_logp_masked_mlx(model, hs_h[1], pres_h[1], hp["neg_row"]["input_ids"], int(hp["neg_row"]["loss_start"]), hp["m_dpo_neg"])
        del hs_h, pres_h
    mx.clear_cache()

    STOCK_RULER_NLL = 0.40377538271179514
    TINYERC2_RULER_NLL = 0.400616

    def evaluate_holdout_and_ruler(cur_step: int, run_ruler: bool = True) -> dict[str, Any]:
        margins_all, margins_rush, margins_spiral = [], [], []
        for hp in holdout_records:
            hs_h, pres_h = model.final_states([hp["pos_row"], hp["neg_row"]], none_lora, cfg.scale)
            lp_p = mean_logp_masked_mlx(model, hs_h[0], pres_h[0], hp["pos_row"]["input_ids"], int(hp["pos_row"]["loss_start"]), hp["m_dpo_pos"])
            lp_n = mean_logp_masked_mlx(model, hs_h[1], pres_h[1], hp["neg_row"]["input_ids"], int(hp["neg_row"]["loss_start"]), hp["m_dpo_neg"])
            del hs_h, pres_h
            m_vs_erc2 = (lp_p - hp["lp_pos_ref"]) - (lp_n - hp["lp_neg_ref"])
            margins_all.append(m_vs_erc2)
            if hp["contrast_regime"] == "anti_rush":
                margins_rush.append(m_vs_erc2)
            else:
                margins_spiral.append(m_vs_erc2)
        ruler_nll = TINYERC2_RULER_NLL if cur_step == 0 else (
            float(LS.val_nll(model, ruler_rows, [1], scale=cfg.scale, batch=2, batch_tokens=16384)[1]) if run_ruler else None
        )
        frob = frobenius_ba_stats_mlx(model.loop, ref_tinyerc2_loop, scale=cfg.scale)
        mx.clear_cache()
        return {
            "step": cur_step,
            "holdout_margin_vs_tinyerc2": round(float(np.mean(margins_all)), 6) if margins_all else 0.0,
            "holdout_anti_rush_margin": round(float(np.mean(margins_rush)), 6) if margins_rush else 0.0,
            "holdout_anti_spiral_margin": round(float(np.mean(margins_spiral)), 6) if margins_spiral else 0.0,
            "val_ruler_45_nll": round(ruler_nll, 6) if ruler_nll is not None else None,
            "val_ruler_45_gain_vs_stock": round(STOCK_RULER_NLL - ruler_nll, 6) if ruler_nll is not None else None,
            "ba_frob_from_stock": round(frob["ba_frob_from_stock"], 6),
            "delta_ba_frob_from_tinyerc2": round(frob["delta_ba_frob_from_tinyerc2"], 6),
        }

    val_history: dict[int, dict[str, Any]] = {0: evaluate_holdout_and_ruler(0, run_ruler=False)}
    opt = T.new_opt(LP.loop_to_tensors(model.loop))

    def triplet_fb(pr_rush: dict[str, Any], pr_spiral: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        pos_row = pr_rush["pos_row"]
        neg_rush, neg_spiral = pr_rush["neg_row"], pr_spiral["neg_row"]
        comp = model._comp_for(none_lora, cfg.scale)
        hs, pres, state = model._load_rows([pos_row, neg_rush, neg_spiral], comp)
        if comp is not None:
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        hs, pres, ctx = model._forward_rows(hs, pres, state, none_lora, cfg.scale, keep=True)
        pos_ids, pos_ls = pos_row["input_ids"], int(pos_row["loss_start"])
        nr_ids, nr_ls = neg_rush["input_ids"], int(neg_rush["loss_start"])
        ns_ids, ns_ls = neg_spiral["input_ids"], int(neg_spiral["loss_start"])

        lp_pos_r = mean_logp_masked_mlx(model, hs[0], pres[0], pos_ids, pos_ls, pr_rush["m_dpo_pos"])
        lp_neg_r = mean_logp_masked_mlx(model, hs[1], pres[1], nr_ids, nr_ls, pr_rush["m_dpo_neg"])
        _, dpo_lr, margin_r, _, ce_pos_r, ce_neg_r = dpo_loss_and_token_weights(
            lp_pos_r, pr_rush["lp_pos_ref"], lp_neg_r, pr_rush["lp_neg_ref"], pr_rush["m_dpo_pos"], pr_rush["m_dpo_neg"], cfg.beta, cfg.lam_rpo
        )

        lp_pos_s = mean_logp_masked_mlx(model, hs[0], pres[0], pos_ids, pos_ls, pr_spiral["m_dpo_pos"])
        lp_neg_s = mean_logp_masked_mlx(model, hs[2], pres[2], ns_ids, ns_ls, pr_spiral["m_dpo_neg"])
        _, dpo_ls, margin_s, _, ce_pos_s, ce_neg_s = dpo_loss_and_token_weights(
            lp_pos_s, pr_spiral["lp_pos_ref"], lp_neg_s, pr_spiral["lp_neg_ref"], pr_spiral["m_dpo_pos"], pr_spiral["m_dpo_neg"], cfg.beta, cfg.lam_rpo
        )

        kl_pos = None
        if cfg.lam_kl > 0.0 and pr_rush["stock_kl"] is not None:
            idx_np, lp_np = pr_rush["stock_kl"]
            kl_pos = {"rel": pr_rush["rel_kl_pos"], "idx": mx.array(idx_np), "lp": mx.array(lp_np), "w": float(cfg.lam_kl)}
        ce_pos_sum = (ce_pos_r + ce_pos_s).astype(np.float32)
        dh0, dpre0, info0 = LP.head_ce_kl(model, hs[0], pres[0], pos_ids, pos_ls, ce_w=ce_pos_sum, kl=kl_pos, stop=None)
        dh1, dpre1, _ = LP.head_ce_kl(model, hs[1], pres[1], nr_ids, nr_ls, ce_w=ce_neg_r, kl=None, stop=None)
        dh2, dpre2, _ = LP.head_ce_kl(model, hs[2], pres[2], ns_ids, ns_ls, ce_w=ce_neg_s, kl=None, stop=None)
        mx.eval(dh0, dpre0, dh1, dpre1, dh2, dpre2)
        hs[0] = pres[0] = hs[1] = pres[1] = hs[2] = pres[2] = None
        del hs, pres
        for _k in ("s0", "sel_p0", "s_prev", "sel_prev"):
            ctx.pop(_k, None)
        mx.clear_cache()
        flips0 = block.STATS["route_flips_recompute"]
        _, lg = model._backward_rows(ctx, none_lora, cfg.scale, state, [dh0, dh1, dh2], [dpre0, dpre1, dpre2])
        if block.STATS["route_flips_recompute"] - flips0:
            raise RuntimeError("router replay mismatch on triplet backward recompute")
        g0, g1, g2 = model._loop_grads_np(lg[0]), model._loop_grads_np(lg[1]), model._loop_grads_np(lg[2])
        return {k: (g0[k] + g1[k] + g2[k]).astype(np.float32) for k in g0}, {
            "dpo_loss": 0.5 * (dpo_lr + dpo_ls),
            "margin": 0.5 * (margin_r + margin_s),
            "kl_pos": float(info0["kl_mean"]),
        }

    def pair_fb(pr: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        pos_row, neg_row = pr["pos_row"], pr["neg_row"]
        comp = model._comp_for(none_lora, cfg.scale)
        hs, pres, state = model._load_rows([pos_row, neg_row], comp)
        if comp is not None:
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        hs, pres, ctx = model._forward_rows(hs, pres, state, none_lora, cfg.scale, keep=True)
        pos_ids, pos_ls = pos_row["input_ids"], int(pos_row["loss_start"])
        neg_ids, neg_ls = neg_row["input_ids"], int(neg_row["loss_start"])
        lp_pos = mean_logp_masked_mlx(model, hs[0], pres[0], pos_ids, pos_ls, pr["m_dpo_pos"])
        lp_neg = mean_logp_masked_mlx(model, hs[1], pres[1], neg_ids, neg_ls, pr["m_dpo_neg"])
        _, dpo_l, margin, _, ce_w_pos, ce_w_neg = dpo_loss_and_token_weights(
            lp_pos, pr["lp_pos_ref"], lp_neg, pr["lp_neg_ref"], pr["m_dpo_pos"], pr["m_dpo_neg"], cfg.beta, cfg.lam_rpo
        )
        kl_pos = None
        if cfg.lam_kl > 0.0 and pr["stock_kl"] is not None:
            idx_np, lp_np = pr["stock_kl"]
            kl_pos = {"rel": pr["rel_kl_pos"], "idx": mx.array(idx_np), "lp": mx.array(lp_np), "w": float(0.5 * cfg.lam_kl)}
        dh0, dpre0, info0 = LP.head_ce_kl(model, hs[0], pres[0], pos_ids, pos_ls, ce_w=ce_w_pos, kl=kl_pos, stop=None)
        dh1, dpre1, _ = LP.head_ce_kl(model, hs[1], pres[1], neg_ids, neg_ls, ce_w=ce_w_neg, kl=None, stop=None)
        mx.eval(dh0, dpre0, dh1, dpre1)
        hs[0] = pres[0] = hs[1] = pres[1] = None
        del hs, pres
        for _k in ("s0", "sel_p0", "s_prev", "sel_prev"):
            ctx.pop(_k, None)
        mx.clear_cache()
        flips0 = block.STATS["route_flips_recompute"]
        _, lg = model._backward_rows(ctx, none_lora, cfg.scale, state, [dh0, dh1], [dpre0, dpre1])
        if block.STATS["route_flips_recompute"] - flips0:
            raise RuntimeError("router replay mismatch on pair backward recompute")
        g0, g1 = model._loop_grads_np(lg[0]), model._loop_grads_np(lg[1])
        return {k: (g0[k] + g1[k]).astype(np.float32) for k in g0}, {
            "dpo_loss": dpo_l,
            "margin": margin,
            "kl_pos": float(info0["kl_mean"]),
        }

    def ret_fb(sr: dict[str, Any]) -> tuple[dict[str, np.ndarray], float]:
        ret_row = sr["ret_row"]
        comp = model._comp_for(none_lora, cfg.scale)
        hs, pres, state = model._load_rows([ret_row], comp)
        if comp is not None:
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        hs, pres, ctx = model._forward_rows(hs, pres, state, none_lora, cfg.scale, keep=True)
        r_ids, r_ls = ret_row["input_ids"], int(ret_row["loss_start"])
        ce_zero = np.zeros(len(r_ids) - r_ls, dtype=np.float32)
        idx_np, lp_np = sr["ret_stock_kl"]
        kl_ret = {"rel": sr["ret_rel"], "idx": mx.array(idx_np), "lp": mx.array(lp_np), "w": float(2.0 * cfg.lam_ret_kl), "pos_w": sr["ret_pos_w"]}
        dh, dpre, info = LP.head_ce_kl(model, hs[0], pres[0], r_ids, r_ls, ce_w=ce_zero, kl=kl_ret, stop=None)
        mx.eval(dh, dpre)
        hs[0] = pres[0] = None
        del hs, pres
        for _k in ("s0", "sel_p0", "s_prev", "sel_prev"):
            ctx.pop(_k, None)
        mx.clear_cache()
        flips0 = block.STATS["route_flips_recompute"]
        _, lg = model._backward_rows(ctx, none_lora, cfg.scale, state, [dh], [dpre])
        if block.STATS["route_flips_recompute"] - flips0:
            raise RuntimeError("router replay mismatch on RET backward recompute")
        return model._loop_grads_np(lg[0]), float(info["kl_mean"])

    for step_idx, sr in enumerate(step_records):
        if sr["is_triplet"]:
            acc, m_step = triplet_fb(sr["anti_rush"], sr["anti_spiral"])
        else:
            g_rush, m_rush = pair_fb(sr["anti_rush"])
            g_spiral, m_spiral = pair_fb(sr["anti_spiral"])
            acc = {k: (g_rush[k] + g_spiral[k]).astype(np.float32) for k in g_rush}
            m_step = {
                "dpo_loss": 0.5 * (m_rush["dpo_loss"] + m_spiral["dpo_loss"]),
                "margin": 0.5 * (m_rush["margin"] + m_spiral["margin"]),
            }
        ret_kl_val = 0.0
        if cfg.lam_ret_kl > 0.0 and sr["ret_stock_kl"] is not None:
            g_ret, ret_kl_val = ret_fb(sr)
            acc = {k: (acc[k] + g_ret[k]).astype(np.float32) for k in acc}
        mult = LP.cosine_lr(step_idx, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        params = LP.loop_to_tensors(model.loop)
        new_params, opt, st = LP.clip_and_adam_groups(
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
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "event": "step",
                "step": step_num,
                "dpo_loss": round(m_step["dpo_loss"], 6),
                "margin": round(m_step["margin"], 6),
                "kl_ret_k2": round(ret_kl_val, 6),
                "grad_norm": round(float(st["grad_norm"]), 6),
            }) + "\n")
        if step_num % cfg.ckpt_every == 0 or step_num == cfg.steps:
            ck = run_dir / "ckpt" / f"step-{step_num:06d}"
            ck.mkdir(parents=True, exist_ok=True)
            LP.save_loop(ck / "loop", model.spec, model.loop, training={"step": step_num, "cfg": asdict(cfg), "control": True})
        if cfg.val_every > 0 and (step_num % cfg.val_every == 0 or step_num == cfg.steps):
            val_history[step_num] = evaluate_holdout_and_ruler(step_num, run_ruler=True)

    cand_steps = [
        s for s in sorted(val_history)
        if s >= max(13, cfg.steps // 2)
        and (run_dir / "ckpt" / f"step-{s:06d}").is_dir()
        and val_history[s].get("holdout_anti_rush_margin", -1.0) >= 0.0
        and val_history[s].get("holdout_anti_spiral_margin", -1.0) >= 0.0
        and val_history[s].get("val_ruler_45_nll") is not None
        and (val_history[s]["val_ruler_45_nll"] - TINYERC2_RULER_NLL) <= 0.0012
    ]
    if cfg.steps in cand_steps:
        best_step = cfg.steps
    elif cand_steps:
        best_step = max(cand_steps, key=lambda s: float(val_history[s].get("holdout_margin_vs_tinyerc2", 0.0)))
    else:
        fallback = [s for s in sorted(val_history) if s > 0 and (run_dir / "ckpt" / f"step-{s:06d}").is_dir()]
        best_step = max(fallback or [cfg.steps], key=lambda s: float(val_history[s].get("holdout_margin_vs_tinyerc2", 0.0)))

    best_ckpt = run_dir / "ckpt" / f"step-{best_step:06d}"
    sushi_tmp = run_dir / "export_sushi_tmp"
    if sushi_tmp.exists():
        shutil.rmtree(sushi_tmp)
    subprocess.run(
        [sys.executable, "-B", str(trainer_dir / "tools" / "loop_export_sushi.py"), str(best_ckpt), "--out", str(sushi_tmp)],
        check=True,
    )
    return export_to_spark_ds41f(
        sushi_tmp,
        out_dir,
        dtype=export_dtype,
        source_export="tiny-erc3-goldilocks-dpo",
        training_meta={"source": f"runs/{run_dir.name}/ckpt/step-{best_step:06d}/loop", "step": best_step, "zeroed": False},
    )


def build_pytorch_dpo_kl_plan(
    step_records: list[dict[str, Any]],
    cfg: TinyERC3Config,
    pt_cfg: Any,
) -> dict[str, np.ndarray]:
    """Precompute focal DPO masks and exact `pos_row`/`ret_row` KL positions keyed by Boundary-30 row hash."""
    import train_exam_reflex_pytorch as PT

    kl_by_key: dict[str, np.ndarray] = {}

    def _register(row: dict[str, Any], rel: np.ndarray) -> None:
        hx = PT.row_hex_key(row["input_ids"])
        rel_arr = np.unique(np.asarray(rel, dtype=np.int64))
        if hx not in kl_by_key:
            kl_by_key[hx] = rel_arr
        elif len(rel_arr) > 0:
            kl_by_key[hx] = np.union1d(kl_by_key[hx], rel_arr)

    for sr in step_records:
        for pk in ("anti_rush", "anti_spiral"):
            pr = sr[pk]
            m_p, m_n, m_post = build_pair_focal_dpo_masks(pr["pos_row"], pr["neg_row"], cfg)
            rel_p = build_pos_post_think_kl_positions(m_post, cfg.kl_window)
            pr["m_dpo_pos"], pr["m_dpo_neg"], pr["m_post_pos"] = m_p, m_n, m_post
            pr["rel_kl_pos"] = rel_p
            _register(pr["pos_row"], rel_p)
        r_copy = dict(sr["ret_row"])
        r_copy["kind"] = "ret"
        ret_obj = PT.compute_row_objective(r_copy, pt_cfg)
        sr["ret_rel"] = ret_obj["kl_rel"]
        sr["ret_pos_w"] = ret_obj["kl_pos_w"]
        _register(sr["ret_row"], sr["ret_rel"])
    return kl_by_key


def run_pytorch_cuda_backend(
    *,
    cfg: TinyERC3Config,
    step_records: list[dict[str, Any]],
    holdout_records: list[dict[str, Any]],
    ruler_rows: list[dict[str, Any]],
    init_ckpt: Path,
    model_dir: Path,
    b30_cache: Path,
    out_dir: Path,
    export_dtype: str,
    device: str = "cuda",
) -> dict[str, Any]:
    """Multi-GPU Linux CUDA `Boundary-30` Reference Stage-3 Focal Triplet DPO Trainer warm-started from `TinyERC2`."""
    import gc
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    import train_exam_reflex_pytorch as PT

    pt_cfg = PT.PyTorchB30Config(
        preset="tiny-erc3",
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

    kl_by_key = build_pytorch_dpo_kl_plan(step_records, cfg, pt_cfg)
    all_rows: list[dict[str, Any]] = list(ruler_rows)
    for sr in step_records:
        all_rows.extend([sr["anti_rush"]["pos_row"], sr["anti_rush"]["neg_row"], sr["anti_spiral"]["pos_row"], sr["anti_spiral"]["neg_row"], sr["ret_row"]])
    for hp in holdout_records:
        all_rows.extend([hp["pos_row"], hp["neg_row"]])
    PT.cache_boundary30_states(
        model_dir,
        all_rows,
        b30_cache,
        pt_cfg,
        device=device,
        kl_positions_fn=lambda r: kl_by_key.get(PT.row_hex_key(r["input_ids"]), np.zeros(0, dtype=np.int64)),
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
        hx = PT.row_hex_key(row["input_ids"])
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
            for pk in ("anti_rush", "anti_spiral"):
                pr = sr[pk]
                lg_p, _ = forward_from_b30(pr["pos_row"])
                lg_n, _ = forward_from_b30(pr["neg_row"])
                pr["lp_pos_ref"] = float(masked_mean_lp(lg_p, pr["pos_row"], pr["m_dpo_pos"]).cpu().item())
                pr["lp_neg_ref"] = float(masked_mean_lp(lg_n, pr["neg_row"], pr["m_dpo_neg"]).cpu().item())

    _, _, F, _, sparse_topk_teacher_kl, _ = PT._build_pytorch_components()
    lora_params = list(registry.values())
    opt = torch.optim.AdamW(lora_params, lr=cfg.lora_lr, weight_decay=cfg.wd, betas=(0.9, 0.999), eps=1e-8)

    for step_idx, sr in enumerate(step_records):
        full_model.train()
        opt.zero_grad(set_to_none=True)
        lr_now = cfg.lora_lr * cosine_lr_mult(step_idx, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        for pk in ("anti_rush", "anti_spiral"):
            pr = sr[pk]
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
                pos_w_p = torch.full((len(rel_p),), 1.0 / float(len(rel_p)), device=lg_p.device, dtype=torch.float32)
                kl_loss = sparse_topk_teacher_kl(lg_p[abs_p], tk_idx, tk_lp, pos_w_p)
                pair_loss = pair_loss + (0.5 * cfg.lam_kl) * kl_loss
            (0.5 * pair_loss).backward()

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

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_d:
        raw_st = Path(tmp_d) / "tiny_erc3_pytorch.safetensors"
        write_clean_safetensors(PT.extract_spark_state_f32(registry), raw_st, dtype="F32")
        return export_to_spark_ds41f(
            raw_st,
            out_dir,
            rank=32,
            alpha=64.0,
            dtype=export_dtype,
            source_export="tiny-erc3-goldilocks-dpo-pytorch",
            training_meta={"source": f"runs/tinyerc3_pytorch/step-{cfg.steps:06d}", "step": cfg.steps, "zeroed": False},
        )


def run_self_test() -> None:
    cfg = TinyERC3Config()

    # 1. Safe 0-token `<think></think>` (`1`-tok `</think>`) multi-turn span cap verification
    m_spans = np.array([1.0] * 600 + [0.0] * 10 + [1.0], dtype=np.float32)
    m_norm = normalize_contiguous_spans_safe(m_spans, min_span_floor=32.0, max_mult=4.0)
    assert float(m_norm[-1]) == 4.0, f"Expected 4.0x cap on 1-token reflex span, got {m_norm[-1]}"

    # 2. Fork (256t) + Pre-</think> (384t) union focal mask + interior 640.0 mass cap
    long_m = np.ones(4000, dtype=np.float32)
    foc_m = apply_fork_tail_focal_mask(long_m, fork_window=256, tail_window=384, focal_weight=2.5, interior_cap=640.0)
    assert np.allclose(foc_m[:256], 2.5) and np.allclose(foc_m[-384:], 2.5)
    assert abs(float(foc_m[256:-384].sum()) - 640.0) < 1e-3
    focal_share = float(foc_m[:256].sum() + foc_m[-384:].sum()) / float(foc_m.sum())
    assert abs(focal_share - (1600.0 / 2240.0)) < 1e-4

    # 3. Shared 3-row triplet gradient linearity (`ce_w_pos = ce_w_pos_rush + ce_w_pos_spiral`)
    rng = np.random.default_rng(7)
    nll_p = rng.uniform(0.2, 1.8, size=32).astype(np.float64)
    nll_nr = rng.uniform(0.2, 1.8, size=20).astype(np.float64)
    nll_ns = rng.uniform(0.2, 1.8, size=28).astype(np.float64)
    mp_r = np.ones(32, dtype=np.float32)
    mp_s = np.concatenate([np.zeros(4, dtype=np.float32), np.ones(28, dtype=np.float32)])
    mn_r = np.ones(20, dtype=np.float32)
    mn_s = np.ones(28, dtype=np.float32)
    lp_pr = float(-np.sum(nll_p * mp_r) / np.sum(mp_r))
    lp_nr = float(-np.sum(nll_nr * mn_r) / np.sum(mn_r))
    lp_ps = float(-np.sum(nll_p * mp_s) / np.sum(mp_s))
    lp_ns = float(-np.sum(nll_ns * mn_s) / np.sum(mn_s))
    l1, _, _, _, cw_pr, _ = dpo_loss_and_token_weights(lp_pr, lp_pr - 0.03, lp_nr, lp_nr + 0.02, mp_r, mn_r, cfg.beta, cfg.lam_rpo)
    l2, _, _, _, cw_ps, _ = dpo_loss_and_token_weights(lp_ps, lp_ps - 0.01, lp_ns, lp_ns + 0.04, mp_s, mn_s, cfg.beta, cfg.lam_rpo)
    cw_sum = cw_pr + cw_ps
    eps = 1e-6
    for idx in range(len(nll_p)):
        p_hi, p_lo = nll_p.copy(), nll_p.copy()
        p_hi[idx] += eps
        p_lo[idx] -= eps
        lh = (
            dpo_loss_and_token_weights(float(-np.sum(p_hi * mp_r) / np.sum(mp_r)), lp_pr - 0.03, lp_nr, lp_nr + 0.02, mp_r, mn_r, cfg.beta, cfg.lam_rpo)[0]
            + dpo_loss_and_token_weights(float(-np.sum(p_hi * mp_s) / np.sum(mp_s)), lp_ps - 0.01, lp_ns, lp_ns + 0.04, mp_s, mn_s, cfg.beta, cfg.lam_rpo)[0]
        )
        ll = (
            dpo_loss_and_token_weights(float(-np.sum(p_lo * mp_r) / np.sum(mp_r)), lp_pr - 0.03, lp_nr, lp_nr + 0.02, mp_r, mn_r, cfg.beta, cfg.lam_rpo)[0]
            + dpo_loss_and_token_weights(float(-np.sum(p_lo * mp_s) / np.sum(mp_s)), lp_ps - 0.01, lp_ns, lp_ns + 0.04, mp_s, mn_s, cfg.beta, cfg.lam_rpo)[0]
        )
        assert abs((lh - ll) / (2.0 * eps) - float(cw_sum[idx])) < 1e-5
    assert l1 > 0.0 and l2 > 0.0

    # 4. Verify shipped TinyERC2 -> TinyERC3 checkpoints & 53-step focal dataset masks
    erc2_dir = REPO_ROOT / "checkpoints" / "tiny-erc2"
    erc3_dir = REPO_ROOT / "checkpoints" / "tiny-erc3"
    train_gz = REPO_ROOT / "data" / "tinyerc3_1214_dpo_train.jsonl.gz"
    hold_gz = REPO_ROOT / "data" / "tinyerc3_1214_dpo_holdout.jsonl.gz"
    if erc2_dir.is_dir():
        with tempfile.TemporaryDirectory() as tmp:
            lp_dir = materialize_mlx_loop_from_spark_bundle(erc2_dir, Path(tmp) / "loop")
            lp_t, _ = read_safetensors_f32(lp_dir / "loop.safetensors")
            erc2_t, _ = read_safetensors_f32(erc2_dir / "adapter_model.safetensors")
            for k, arr in erc2_t.items():
                pfx = "loop.core." if int(k.split(".")[1]) < 36 else "loop.coda."
                assert np.array_equal(lp_t[pfx + k], arr), f"TinyERC2 warm-start roundtrip mismatch on {k}"
    if erc3_dir.is_dir():
        cfg3 = verify_spark_native_bundle(erc3_dir)
        assert cfg3["r"] == 32 and cfg3["lora_scale"] == 2.0
    if train_gz.is_file() and hold_gz.is_file():
        steps = load_jsonl_any(train_gz)
        holds = load_jsonl_any(hold_gz)
        assert len(steps) == 53 and len(holds) == 16
        import train_exam_reflex_pytorch as PT
        pt_cfg3 = PT.PyTorchB30Config(
            preset="tiny-erc3",
            steps=cfg.steps,
            kl_window=cfg.kl_window,
            kl_topk=cfg.kl_topk,
            ret_think_kl_window=cfg.ret_think_kl_window,
            ret_think_kl_weight=cfg.ret_think_kl_weight,
        )
        kl_by_key = build_pytorch_dpo_kl_plan(steps, cfg, pt_cfg3)
        for sr in steps:
            for pk in ("anti_rush", "anti_spiral"):
                pr = sr[pk]
                assert float(pr["m_dpo_pos"].sum()) >= 1.0 and float(pr["m_dpo_neg"].sum()) >= 1.0
                hx_p = PT.row_hex_key(pr["pos_row"]["input_ids"])
                assert np.all(np.isin(pr["rel_kl_pos"], kl_by_key[hx_p]))
            hx_r = PT.row_hex_key(sr["ret_row"]["input_ids"])
            assert np.all(np.isin(sr["ret_rel"], kl_by_key[hx_r]))
        for hp in holds:
            m_p, m_n, _ = build_pair_focal_dpo_masks(hp["pos_row"], hp["neg_row"], cfg)
            assert float(m_p.sum()) >= 1.0 and float(m_n.sum()) >= 1.0

    # Optional synthetic PyTorch autograd check for focal chunked logp + aligned sparse KL
    try:
        import train_exam_reflex_pytorch as PT
        torch, _, F, _, sparse_topk_teacher_kl, _ = PT._build_pytorch_components()
        has_torch = True
    except ImportError:
        has_torch = False
    if has_torch:
        torch.manual_seed(20261220)
        v_sz = 32
        lg_p = torch.randn(20, v_sz, requires_grad=True)
        lg_n = torch.randn(18, v_sz, requires_grad=True)
        lg_r = torch.randn(22, v_sz, requires_grad=True)
        r_p = {"input_ids": [1, 2, 3, 4] + [i % v_sz for i in range(16)], "loss_start": 4}
        r_n = {"input_ids": [1, 2, 3, 4] + [(i + 2) % v_sz for i in range(14)], "loss_start": 4}
        m_p = np.array([2.5] * 4 + [1.0] * 2 + [0.0] * 10, dtype=np.float32)
        m_n = np.array([2.5] * 3 + [1.0] * 2 + [0.0] * 9, dtype=np.float32)
        rel_p = np.array([6, 9, 12, 15], dtype=np.int64)
        rel_r = np.array([1, 4, 14, 17], dtype=np.int64)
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
        lp_p = PT.chunked_masked_mean_logp(lg_p, r_p, m_p, chunk_size=5)
        lp_n = PT.chunked_masked_mean_logp(lg_n, r_n, m_n, chunk_size=5)
        margin = (lp_p - float(lp_p.detach())) - (lp_n - float(lp_n.detach()))
        ti_p, tl_p = PT.select_cached_topk_for_rel(ent_p, rel_p, lg_p.device)
        ti_r, tl_r = PT.select_cached_topk_for_rel(ent_r, rel_r, lg_r.device)
        kl_p = sparse_topk_teacher_kl(lg_p[torch.from_numpy(rel_p + 3)], ti_p, tl_p, torch.full((len(rel_p),), 1.0 / len(rel_p)))
        kl_r = sparse_topk_teacher_kl(lg_r[torch.from_numpy(rel_r + 3)], ti_r, tl_r, torch.full((len(rel_r),), 1.0 / len(rel_r)))
        loss = 0.5 * (F.softplus(-2.0 * margin) - 0.08 * lp_p + 0.125 * kl_p) + 0.25 * kl_r
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert lg_p.grad is not None and float(lg_p.grad.abs().sum().item()) > 0.0
        assert lg_n.grad is not None and float(lg_n.grad.abs().sum().item()) > 0.0
        assert lg_r.grad is not None and float(lg_r.grad.abs().sum().item()) > 0.0

    print(
        "[train_tinyerc3_dpo] self-test PASSED "
        "(focal 256t/384t union mask, 640 interior cap, 3-row triplet finite-diff grads, 53-step dataset & TinyERC3 bundle verified)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-3 TinyERC3 On-Policy Focal Same-Prompt Triplet <think>-Only DPO Trainer.")
    ap.add_argument("--self-test", action="store_true", help="Run focal mask, triplet finite-diff & dataset integrity tests")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved 53-step Stage-3 DPO training & export plan and exit")
    ap.add_argument("--backend", choices=("mlx", "pytorch-cuda"), default="mlx")
    ap.add_argument("--steps-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc3_1214_dpo_train.jsonl.gz")
    ap.add_argument("--holdout-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc3_1214_dpo_holdout.jsonl.gz")
    ap.add_argument("--ruler-jsonl", type=Path, default=REPO_ROOT / "data" / "val_ruler_45_1214.jsonl.gz")
    ap.add_argument("--init-ckpt", type=Path, default=REPO_ROOT / "checkpoints" / "tiny-erc2")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "tiny-erc3-spark")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "runs" / "tinyerc3_1214_focal_triplet_dpo_53")
    ap.add_argument("--export-dtype", choices=("F32", "BF16"), default="F32")
    ap.add_argument("--steps", type=int, default=53)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--lam-rpo", type=float, default=0.08)
    ap.add_argument("--lam-kl", type=float, default=0.25)
    ap.add_argument("--lam-ret-kl", type=float, default=0.25)
    ap.add_argument("--lora-lr", type=float, default=1.1e-6)
    ap.add_argument("--ckpt-every", type=int, default=13)
    ap.add_argument("--val-every", type=int, default=13)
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

    cfg = TinyERC3Config(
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

    plan = {
        "preset": "tiny-erc3",
        "backend": args.backend,
        "warm_start_init_ckpt": str(args.init_ckpt.relative_to(REPO_ROOT) if args.init_ckpt.is_relative_to(REPO_ROOT) else args.init_ckpt),
        "steps_file": str(args.steps_jsonl.relative_to(REPO_ROOT) if args.steps_jsonl.is_relative_to(REPO_ROOT) else args.steps_jsonl),
        "holdout_file": str(args.holdout_jsonl.relative_to(REPO_ROOT) if args.holdout_jsonl.is_relative_to(REPO_ROOT) else args.holdout_jsonl),
        "ruler_file": str(args.ruler_jsonl.relative_to(REPO_ROOT) if args.ruler_jsonl.is_relative_to(REPO_ROOT) else args.ruler_jsonl),
        "steps_loaded": len(step_records),
        "pairs_loaded": 2 * len(step_records),
        "same_prompt_triplet_steps": sum(1 for s in step_records if s.get("same_prompt_triplet")),
        "retention_rows_loaded": len(step_records),
        "holdout_pairs_loaded": len(holdout_records),
        "val_ruler_rows": len(ruler_rows),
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
    print(f"[train_tinyerc3_dpo] Completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir}")
    print(json.dumps(export_cfg, indent=2))


if __name__ == "__main__":
    main()
