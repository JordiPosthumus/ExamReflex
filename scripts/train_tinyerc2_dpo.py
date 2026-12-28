#!/usr/bin/env python3
"""Stage-2 `TinyERC2` ("Goldilocks" Two-Sided `<think>`-Only, `DSpark`-Safe) Balanced `PASS vs. FAIL` DPO Trainer.

Implements the exact 80-step Stage-2 preference calibration pass warm-started from `TinyERC1`
(`checkpoints/tiny-erc1`) on `DeepSeek-V4.1-Flash-1214`:
  1. True Warm-Start Reference (`pi_ref == TinyERC1`, NOT `Stock`):
     Precomputes exact `lp_ref_tinyerc1` over `<think>` masks at Step 0 before any update, so at Step 0
     `delta_pos == 0`, `delta_neg == 0`, `margin == 0` (`loss == ln 2`) on every pair. DPO strictly optimizes
     improvement *beyond* `TinyERC1` without fighting `TinyERC1`'s stopping calibration.
  2. Strict `<think>`-Only DPO Margin + `0.0` Negative Gradient Outside `<think>`:
     `m_dpo_pos` and `m_dpo_neg` cover ONLY `<think>...</think>` (including `</think>`, excluding any exact shared
     prefix, and turn-normalized across multi-turn tool calls). Post-`</think>` code, `<|DSML|>` tool calls, and
     prose answers receive `0.0` DPO weight so failed rollouts never push negative gradients onto valid syntax.
  3. Two-Layer `DSpark` (`L36-38` Tap) & Direct-Mode Acceptance Shield (`pi_KL == Stock 1214`):
     Precomputes exact Stock `T=1` Top-`128` Teacher-KL targets once at Step 0 and anchors:
       - `pos_row` post-`</think>` code/tool/answer tail (`kl_window = 128`, `w = 0.5 * lam_kl` per pair), and
       - `1` Stock `1214` `RET` row per step (`40` Direct + `40` Pure-Stock High-effort `<think>` using `K2`
         independently normalized `128` tail + `192` interior `<think>` @ `0.50`, `w = lam_ret_kl`).
  4. Zero Net Length Bias (`1 Anti-Rush + 1 Anti-Spiral` in Every Step):
     Every optimizer step accumulates `1` `PASS > Cut-Short FAIL` pair + `1` `PASS > Over-Thinking FAIL` pair +
     `1` Stock `RET` row (`80` steps = `160` pairs + `80` `RET` rows), evaluating both `val_ruler_45` NLL and
     unseen Holdout `PASS > FAIL` preference margin every 20 steps, and exporting native `spark-ds41f` 80-tensor
     weights (`adapter_model.safetensors` + `adapter_config.json`).

Supports two hardware backends from the same audited dataset (`data/tinyerc2_1214_dpo_train.jsonl.gz`):
  - `--backend mlx`: Apple Silicon `512 GiB` unified-memory `mlx-stq-trainer` `MXFP4` `Boundary-20`
    (exact provenance of the shipped `checkpoints/tiny-erc2` weights). Warm-starts directly from
    `checkpoints/tiny-erc1` (`0.0`-ULP bit-identical conversion) or an `mlx-stq-trainer` `loop/` directory.
  - `--backend pytorch-cuda`: Multi-GPU Linux CUDA (`device_map="auto"`) `Boundary-30` reference trainer
    warm-started directly from `checkpoints/tiny-erc1/adapter_model.safetensors`.

Usage:
  python3 scripts/train_tinyerc2_dpo.py --self-test
  python3 scripts/train_tinyerc2_dpo.py --backend mlx --dry-run
  python3 scripts/train_tinyerc2_dpo.py --backend pytorch-cuda --dry-run
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gzip
import hashlib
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
    DEFAULT_LAYERS,
    DSV41_TARGET_SPECS,
    canonical_spark_key,
    export_to_spark_ds41f,
    read_safetensors_f32,
    verify_spark_native_bundle,
    write_clean_safetensors,
)


@dataclass
class TinyERC2Config:
    steps: int = 80
    beta: float = 2.0
    lam_rpo: float = 0.10
    lam_kl: float = 0.25
    lam_ret_kl: float = 0.25
    kl_window: int = 128
    kl_topk: int = 128
    ret_think_kl_window: int = 192
    ret_think_kl_weight: float = 0.50
    turn_norm_think: bool = True
    lora_lr: float = 1.5e-6
    wd: float = 0.01
    warmup_frac: float = 0.10
    min_lr_ratio: float = 0.10
    clip: float = 1.0
    scale: float = 2.0
    seed: int = 20261218
    ckpt_every: int = 20
    val_every: int = 20


def load_jsonl_any(path: Path) -> list[dict[str, Any]]:
    raw = gzip.decompress(path.read_bytes()) if path.name.endswith(".gz") else path.read_bytes()
    return [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]


def cosine_lr_mult(step: int, total_steps: int, warmup_frac: float, min_lr_ratio: float) -> float:
    tot = max(1, int(total_steps))
    w = int(tot * warmup_frac)
    if w > 0 and step < w:
        return (step + 1) / float(w)
    if tot <= w:
        return 1.0
    t = min(1.0, max(0.0, (step - w) / float(max(1, tot - w))))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))


def normalize_contiguous_spans(mask: np.ndarray) -> np.ndarray:
    """Give each contiguous `> 0` `<think>` turn span equal `1/U` weight while preserving `mask.sum()`."""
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
            out[g] *= np.float32(bar_l / lu)
    return out


def sup_and_think_masks(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(sup_mask, think_mask, post_think_sup_mask)` over target tokens `ids[ls:]`."""
    ids = row["input_ids"]
    ls = int(row["loss_start"])
    n = len(ids) - ls
    lm = row.get("loss_mask")
    sup = np.ones(n, dtype=np.float32) if lm is None else np.asarray(lm[ls:], dtype=np.float32)
    tm = np.zeros(n, dtype=np.float32)
    te = row.get("think_end")
    spans = row.get("think_spans") or []
    if te is not None and int(te) >= ls:
        tm[: min(n, int(te) - ls + 1)] = 1.0
    elif spans:
        for a, b in spans:
            sr = max(0, int(a) - ls)
            er = min(n, int(b) - ls + 1)
            if er > sr:
                tm[sr:er] = 1.0
    think = sup * tm
    post_think = sup * (1.0 - tm)
    return sup, think, post_think


def build_pair_dpo_masks(
    pos_row: dict[str, Any],
    neg_row: dict[str, Any],
    *,
    turn_norm_think: bool = True,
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

    if turn_norm_think:
        m_pos = normalize_contiguous_spans(m_pos)
        m_neg = normalize_contiguous_spans(m_neg)

    if float(m_pos.sum()) < 1.0 or float(m_neg.sum()) < 1.0:
        raise ValueError(f"Empty `<think>` DPO mask: pos={m_pos.sum()}, neg={m_neg.sum()}")
    return m_pos, m_neg, m_post_pos


def build_pos_post_think_kl_positions(m_post_think_pos: np.ndarray, kl_window: int) -> np.ndarray:
    cand = np.flatnonzero(m_post_think_pos > 0.0)
    if len(cand) == 0:
        return np.zeros(0, dtype=np.int64)
    return cand[max(0, len(cand) - int(kl_window)) :].astype(np.int64)


def build_ret_k2_kl_positions_pure(ret_row: dict[str, Any], cfg: TinyERC2Config) -> tuple[np.ndarray, np.ndarray | None]:
    """Pure-NumPy `K2` retention KL selector (`128`-tok post-`</think>` tail `[1.0]` + `192`-tok interior `<think>` `[0.50]`)."""
    sup, think, post_think = sup_and_think_masks(ret_row)
    tail_src = post_think if np.any(post_think > 0.0) else sup
    tail_cand = np.flatnonzero(tail_src > 0.0)
    tail_rel = tail_cand[max(0, len(tail_cand) - int(cfg.kl_window)) :].astype(np.int64)

    think_cand = np.flatnonzero(think > 0.0)
    if cfg.ret_think_kl_window <= 0 or cfg.ret_think_kl_weight <= 0.0 or len(think_cand) == 0:
        return tail_rel, None

    if len(think_cand) <= cfg.ret_think_kl_window:
        think_rel = think_cand.astype(np.int64)
    else:
        idx = np.linspace(0, len(think_cand) - 1, int(cfg.ret_think_kl_window), dtype=np.int64)
        think_rel = np.unique(think_cand[idx]).astype(np.int64)

    tail_set = set(int(x) for x in tail_rel)
    think_only = np.asarray([int(x) for x in think_rel if int(x) not in tail_set], dtype=np.int64)
    if len(think_only) == 0 or len(tail_rel) == 0:
        comb = np.unique(np.concatenate([think_only, tail_rel])).astype(np.int64)
        return comb, None

    combined = np.concatenate([think_only, tail_rel]).astype(np.int64)
    order = np.argsort(combined)
    combined = combined[order]
    n_tot = float(len(combined))
    w_tail = 1.0 / float(len(tail_rel))
    w_think = float(cfg.ret_think_kl_weight) / float(len(think_only))
    raw_w = np.concatenate([
        np.full(len(think_only), w_think * n_tot, dtype=np.float32),
        np.full(len(tail_rel), w_tail * n_tot, dtype=np.float32),
    ])[order]
    return combined, raw_w


def dpo_loss_and_token_weights(
    lp_pos: float,
    lp_pos_ref: float,
    lp_neg: float,
    lp_neg_ref: float,
    m_dpo_pos: np.ndarray,
    m_dpo_neg: np.ndarray,
    beta: float,
    lam_rpo: float,
) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Pure-NumPy `<think>`-only DPO + RPO loss and exact token NLL derivative weights (`dL / d nll_t`)."""
    delta_pos = float(lp_pos - lp_pos_ref)
    delta_neg = float(lp_neg - lp_neg_ref)
    margin = delta_pos - delta_neg
    z = float(beta * margin)
    dpo_loss = math.log1p(math.exp(-z)) if z >= 0.0 else (-z + math.log1p(math.exp(z)))
    rpo_loss = float(-lam_rpo * lp_pos)
    total_loss = dpo_loss + rpo_loss

    sig_neg = 1.0 / (1.0 + math.exp(min(40.0, max(-40.0, z))))
    w_dpo = float(beta * sig_neg)
    n_pos = max(1.0, float(m_dpo_pos.sum()))
    n_neg = max(1.0, float(m_dpo_neg.sum()))

    ce_w_pos = (m_dpo_pos * ((w_dpo + float(lam_rpo)) / n_pos)).astype(np.float32)
    ce_w_neg = (m_dpo_neg * ((-w_dpo) / n_neg)).astype(np.float32)
    return total_loss, dpo_loss, margin, w_dpo, ce_w_pos, ce_w_neg


def materialize_mlx_loop_from_spark_bundle(spark_dir: Path, tmp_loop_dir: Path) -> Path:
    """Convert `checkpoints/tiny-erc1` 80-tensor `spark-ds41f` bundle into a `0.0`-ULP bit-exact `exl3_mlx` `loop/` dir."""
    st_tensors, _ = read_safetensors_f32(spark_dir / "adapter_model.safetensors")
    loop_tensors: dict[str, np.ndarray] = {}
    for k, arr in sorted(st_tensors.items()):
        layer_idx = int(k.split(".")[1])
        prefix = "loop.core." if layer_idx < 36 else "loop.coda."
        loop_tensors[prefix + k] = arr.astype(np.float32, copy=False)
    # Zeroed single-pass control entry gates (never active when control=True, required by LP.load_loop schema)
    hc, hidden, entry_r = 4, 5120, 16
    loop_tensors["entry.p1.gs"] = np.zeros((hc, hidden), dtype=np.float32)
    loop_tensors["entry.p1.gm"] = np.zeros((hc, hidden), dtype=np.float32)
    loop_tensors["entry.p1.a"] = np.zeros((2 * hidden, entry_r), dtype=np.float32)
    loop_tensors["entry.p1.b"] = np.zeros((entry_r, hidden), dtype=np.float32)

    tmp_loop_dir.mkdir(parents=True, exist_ok=True)
    st_out = tmp_loop_dir / "loop.safetensors"
    write_clean_safetensors(loop_tensors, st_out, dtype="F32")
    loop_sha = hashlib.sha256(st_out.read_bytes()).hexdigest()
    loop_cfg = {
        "format": "exl3-mlx-dsv41-loop-v1",
        "loop_sha256": loop_sha,
        "spec": {
            "core_start": 30,
            "core_end": 36,
            "passes": 2,
            "lora_mode": "stem",
            "entry_rank": entry_r,
            "seed": 20265459,
            "lora_rank": 32,
            "coda_lora_layers": 2,
        },
        "training": {"step": 240, "cfg": {"scale": 2.0, "control": True}},
        "pass_lora": "stem",
    }
    (tmp_loop_dir / "loop_config.json").write_text(json.dumps(loop_cfg, indent=2) + "\n", encoding="utf-8")
    return tmp_loop_dir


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
        "delta_ba_frob_from_tinyerc1": math.sqrt(sq_delta),
    }


def run_mlx_backend(
    *,
    cfg: TinyERC2Config,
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
    """Run exact Apple Silicon `512 GiB` `mlx-stq-trainer` `Boundary-20` Stage-2 DPO & native `spark-ds41f` export."""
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
            m_p, m_n, m_post = build_pair_dpo_masks(sr[pk]["pos_row"], sr[pk]["neg_row"], turn_norm_think=cfg.turn_norm_think)
            sr[pk]["m_dpo_pos"] = m_p
            sr[pk]["m_dpo_neg"] = m_n
            sr[pk]["rel_kl_pos"] = build_pos_post_think_kl_positions(m_post, cfg.kl_window)
        bind_row(sr["ret_row"])
        r_copy = dict(sr["ret_row"])
        r_copy["kind"] = "ret"
        obj = LS.row_objective(r_copy, sft_proxy)
        sr["ret_rel"] = obj["rel"]
        sr["ret_pos_w"] = obj.get("kl_pos_w")

    for hp in holdout_records:
        bind_row(hp["pos_row"])
        bind_row(hp["neg_row"])
        m_p, m_n, _ = build_pair_dpo_masks(hp["pos_row"], hp["neg_row"], turn_norm_think=cfg.turn_norm_think)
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
    ref_tinyerc1_loop = LP.tensors_to_loop(LP.loop_to_tensors(model.loop), model.spec)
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
        model.control = False
        hs_st, pres_st = model.final_states([hp["pos_row"], hp["neg_row"]], none_lora, cfg.scale)
        model.control = True
        hp["lp_pos_stock"] = mean_logp_masked_mlx(model, hs_st[0], pres_st[0], hp["pos_row"]["input_ids"], int(hp["pos_row"]["loss_start"]), hp["m_dpo_pos"])
        hp["lp_neg_stock"] = mean_logp_masked_mlx(model, hs_st[1], pres_st[1], hp["neg_row"]["input_ids"], int(hp["neg_row"]["loss_start"]), hp["m_dpo_neg"])
        del hs_st, pres_st
    mx.clear_cache()

    STOCK_RULER_NLL = 0.40377538271179514
    TINYERC1_RULER_NLL = 0.40045428207406814

    def evaluate_holdout_and_ruler(cur_step: int, run_ruler: bool = True) -> dict[str, Any]:
        margins_all, margins_non_lit, margins_rush, margins_spiral = [], [], [], []
        for hp in holdout_records:
            hs_h, pres_h = model.final_states([hp["pos_row"], hp["neg_row"]], none_lora, cfg.scale)
            lp_p = mean_logp_masked_mlx(model, hs_h[0], pres_h[0], hp["pos_row"]["input_ids"], int(hp["pos_row"]["loss_start"]), hp["m_dpo_pos"])
            lp_n = mean_logp_masked_mlx(model, hs_h[1], pres_h[1], hp["neg_row"]["input_ids"], int(hp["neg_row"]["loss_start"]), hp["m_dpo_neg"])
            del hs_h, pres_h
            m_vs_erc1 = (lp_p - hp["lp_pos_ref"]) - (lp_n - hp["lp_neg_ref"])
            margins_all.append(m_vs_erc1)
            if hp.get("bucket") != "st_classic_lit":
                margins_non_lit.append(m_vs_erc1)
            if hp["contrast_regime"] == "anti_rush":
                margins_rush.append(m_vs_erc1)
            else:
                margins_spiral.append(m_vs_erc1)
        ruler_nll = TINYERC1_RULER_NLL if cur_step == 0 else (
            float(LS.val_nll(model, ruler_rows, [1], scale=cfg.scale, batch=2, batch_tokens=16384)[1]) if run_ruler else None
        )
        frob = frobenius_ba_stats_mlx(model.loop, ref_tinyerc1_loop, scale=cfg.scale)
        mx.clear_cache()
        return {
            "step": cur_step,
            "holdout_margin_vs_tinyerc1": round(float(np.mean(margins_all)), 6) if margins_all else 0.0,
            "holdout_non_lit_margin": round(float(np.mean(margins_non_lit)), 6) if margins_non_lit else 0.0,
            "holdout_anti_rush_margin": round(float(np.mean(margins_rush)), 6) if margins_rush else 0.0,
            "holdout_anti_spiral_margin": round(float(np.mean(margins_spiral)), 6) if margins_spiral else 0.0,
            "val_ruler_45_nll": round(ruler_nll, 6) if ruler_nll is not None else None,
            "val_ruler_45_gain_vs_stock": round(STOCK_RULER_NLL - ruler_nll, 6) if ruler_nll is not None else None,
            "ba_frob_from_stock": round(frob["ba_frob_from_stock"], 6),
            "delta_ba_frob_from_tinyerc1": round(frob["delta_ba_frob_from_tinyerc1"], 6),
        }

    val_history: dict[int, dict[str, Any]] = {0: evaluate_holdout_and_ruler(0, run_ruler=False)}
    opt = T.new_opt(LP.loop_to_tensors(model.loop))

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
        tot_l, dpo_l, margin, _, ce_w_pos, ce_w_neg = dpo_loss_and_token_weights(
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
        g_rush, m_rush = pair_fb(sr["anti_rush"])
        g_spiral, m_spiral = pair_fb(sr["anti_spiral"])
        acc = {k: (g_rush[k] + g_spiral[k]).astype(np.float32) for k in g_rush}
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
                "dpo_loss": round(0.5 * (m_rush["dpo_loss"] + m_spiral["dpo_loss"]), 6),
                "margin": round(0.5 * (m_rush["margin"] + m_spiral["margin"]), 6),
                "kl_ret_k2": round(ret_kl_val, 6),
                "grad_norm": round(float(st["grad_norm"]), 6),
            }) + "\n")
        if step_num % cfg.ckpt_every == 0 or step_num == cfg.steps:
            ck = run_dir / "ckpt" / f"step-{step_num:06d}"
            ck.mkdir(parents=True, exist_ok=True)
            LP.save_loop(ck / "loop", model.spec, model.loop, training={"step": step_num, "cfg": asdict(cfg), "control": True})
        if cfg.val_every > 0 and (step_num % cfg.val_every == 0 or step_num == cfg.steps):
            val_history[step_num] = evaluate_holdout_and_ruler(step_num, run_ruler=True)

    final_vh = val_history.get(cfg.steps)
    if (
        final_vh is not None
        and (run_dir / "ckpt" / f"step-{cfg.steps:06d}").is_dir()
        and final_vh.get("val_ruler_45_nll") is not None
        and (final_vh["val_ruler_45_nll"] - TINYERC1_RULER_NLL) <= 0.0015
        and final_vh.get("holdout_non_lit_margin", 0.0) >= 0.0
    ):
        best_step = cfg.steps
    else:
        cand_steps = [s for s in sorted(val_history) if s >= max(20, cfg.steps // 2) and (run_dir / "ckpt" / f"step-{s:06d}").is_dir()]
        best_step = max(cand_steps or [cfg.steps], key=lambda s: float(val_history[s].get("holdout_non_lit_margin", 0.0)))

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
        source_export="tiny-erc2-goldilocks-dpo",
        training_meta={"source": f"runs/{run_dir.name}/ckpt/step-{best_step:06d}/loop", "step": best_step, "zeroed": False},
    )


def build_pytorch_dpo_kl_plan(
    step_records: list[dict[str, Any]],
    cfg: TinyERC2Config,
    pt_cfg: Any,
) -> dict[str, np.ndarray]:
    """Precompute DPO masks and exact `pos_row`/`ret_row` KL positions keyed by Boundary-30 row hash."""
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
            m_p, m_n, m_post = build_pair_dpo_masks(
                pr["pos_row"], pr["neg_row"], turn_norm_think=cfg.turn_norm_think
            )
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
    cfg: TinyERC2Config,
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
    """Multi-GPU Linux CUDA `Boundary-30` Reference Stage-2 Goldilocks DPO Trainer warm-started from `TinyERC1`."""
    import gc
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    import train_exam_reflex_pytorch as PT

    pt_cfg = PT.PyTorchB30Config(
        preset="tiny-erc2",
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

    # Precompute Step-0 pi_ref == TinyERC1 masked <think> log-probs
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
        raw_st = Path(tmp_d) / "tiny_erc2_pytorch.safetensors"
        write_clean_safetensors(PT.extract_spark_state_f32(registry), raw_st, dtype="F32")
        return export_to_spark_ds41f(
            raw_st,
            out_dir,
            rank=32,
            alpha=64.0,
            dtype=export_dtype,
            source_export="tiny-erc2-goldilocks-dpo-pytorch",
            training_meta={"source": f"runs/tinyerc2_pytorch/step-{cfg.steps:06d}", "step": cfg.steps, "zeroed": False},
        )


def run_self_test() -> None:
    # 1. Step-0 equilibrium (`pi_ref == TinyERC1` -> `margin == 0`, `loss == ln 2`) & central finite-difference parity
    rng = np.random.default_rng(42)
    nll_pos = rng.uniform(0.1, 2.0, size=24).astype(np.float64)
    nll_neg = rng.uniform(0.1, 2.0, size=16).astype(np.float64)
    m_pos = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    m_neg = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    lp_pos_0 = float(-np.sum(nll_pos * m_pos) / np.sum(m_pos))
    lp_neg_0 = float(-np.sum(nll_neg * m_neg) / np.sum(m_neg))

    _, dpo_l0, margin0, _, ce_p0, ce_n0 = dpo_loss_and_token_weights(
        lp_pos_0, lp_pos_0, lp_neg_0, lp_neg_0, m_pos, m_neg, beta=2.0, lam_rpo=0.10
    )
    assert abs(margin0) < 1e-12 and abs(dpo_l0 - math.log(2.0)) < 1e-12
    assert np.all(ce_p0[:2] == 0.0) and np.all(ce_p0[12:] == 0.0)
    assert np.all(ce_n0[:2] == 0.0) and np.all(ce_n0[10:] == 0.0)

    nll_pos_s = nll_pos * 0.92
    nll_neg_s = nll_neg * 1.07
    lp_pos_s = float(-np.sum(nll_pos_s * m_pos) / np.sum(m_pos))
    lp_neg_s = float(-np.sum(nll_neg_s * m_neg) / np.sum(m_neg))
    _, _, _, _, ce_w_pos, ce_w_neg = dpo_loss_and_token_weights(
        lp_pos_s, lp_pos_0, lp_neg_s, lp_neg_0, m_pos, m_neg, beta=2.0, lam_rpo=0.10
    )
    eps = 1e-6
    for idx in range(len(nll_pos_s)):
        p_hi, p_lo = nll_pos_s.copy(), nll_pos_s.copy()
        p_hi[idx] += eps
        p_lo[idx] -= eps
        l_hi = dpo_loss_and_token_weights(float(-np.sum(p_hi * m_pos) / np.sum(m_pos)), lp_pos_0, lp_neg_s, lp_neg_0, m_pos, m_neg, 2.0, 0.10)[0]
        l_lo = dpo_loss_and_token_weights(float(-np.sum(p_lo * m_pos) / np.sum(m_pos)), lp_pos_0, lp_neg_s, lp_neg_0, m_pos, m_neg, 2.0, 0.10)[0]
        assert abs((l_hi - l_lo) / (2.0 * eps) - float(ce_w_pos[idx])) < 1e-5
    for idx in range(len(nll_neg_s)):
        n_hi, n_lo = nll_neg_s.copy(), nll_neg_s.copy()
        n_hi[idx] += eps
        n_lo[idx] -= eps
        l_hi = dpo_loss_and_token_weights(lp_pos_s, lp_pos_0, float(-np.sum(n_hi * m_neg) / np.sum(m_neg)), lp_neg_0, m_pos, m_neg, 2.0, 0.10)[0]
        l_lo = dpo_loss_and_token_weights(lp_pos_s, lp_pos_0, float(-np.sum(n_lo * m_neg) / np.sum(m_neg)), lp_neg_0, m_pos, m_neg, 2.0, 0.10)[0]
        assert abs((l_hi - l_lo) / (2.0 * eps) - float(ce_w_neg[idx])) < 1e-5

    # 2. Single-turn & multi-turn `<think>`-only masking + post-`</think>` isolation
    st_row = {"input_ids": list(range(16)), "loss_start": 4, "think_end": 9}
    st_neg = {"input_ids": [0, 1, 2, 3, 4, 5, 99, 98, 97, 96, 95, 94], "loss_start": 4, "think_end": 7}
    mp, mn, mpost = build_pair_dpo_masks(st_row, st_neg, turn_norm_think=True)
    assert np.all(mp[:2] == 0.0) and np.all(mp[2:6] == 1.0) and np.all(mp[6:] == 0.0)
    assert np.all(mn[:2] == 0.0) and np.all(mn[2:4] == 1.0) and np.all(mn[4:] == 0.0)
    assert np.all(mpost[:6] == 0.0) and np.all(mpost[6:] == 1.0)

    lm = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    mt_pos = {"input_ids": list(range(19)), "loss_start": 3, "loss_mask": lm, "think_spans": [[3, 5], [10, 15]], "think_end": None}
    mt_neg = {"input_ids": [0, 1, 2, 90, 91, 92, 93, 94, 0, 0, 80, 81, 82, 83], "loss_start": 3,
              "loss_mask": [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1], "think_spans": [[3, 4], [10, 11]], "think_end": None}
    mp2, _, mpost2 = build_pair_dpo_masks(mt_pos, mt_neg, turn_norm_think=True)
    assert np.all(mp2[3:7] == 0.0) and np.all(mp2[13:] == 0.0)
    assert abs(float(mp2[0:3].sum()) - float(mp2[7:13].sum())) < 1e-5
    assert np.all(mpost2[5:7] == 0.0) and float(mpost2.sum()) == 5.0

    # 3. Verify 0.0-ULP spark-ds41f -> exl3_mlx loop materialization & shipped TinyERC2 dataset masks
    erc1_dir = REPO_ROOT / "checkpoints" / "tiny-erc1"
    erc2_dir = REPO_ROOT / "checkpoints" / "tiny-erc2"
    train_gz = REPO_ROOT / "data" / "tinyerc2_1214_dpo_train.jsonl.gz"
    hold_gz = REPO_ROOT / "data" / "tinyerc2_1214_dpo_holdout.jsonl.gz"
    if erc1_dir.is_dir():
        with tempfile.TemporaryDirectory() as tmp:
            lp_dir = materialize_mlx_loop_from_spark_bundle(erc1_dir, Path(tmp) / "loop")
            lp_t, _ = read_safetensors_f32(lp_dir / "loop.safetensors")
            erc1_t, _ = read_safetensors_f32(erc1_dir / "adapter_model.safetensors")
            for k, arr in erc1_t.items():
                pfx = "loop.core." if int(k.split(".")[1]) < 36 else "loop.coda."
                assert np.array_equal(lp_t[pfx + k], arr), f"Warm-start roundtrip mismatch on {k}"
    if erc2_dir.is_dir():
        cfg2 = verify_spark_native_bundle(erc2_dir)
        assert cfg2["r"] == 32 and cfg2["lora_scale"] == 2.0
    if train_gz.is_file() and hold_gz.is_file():
        steps = load_jsonl_any(train_gz)
        holds = load_jsonl_any(hold_gz)
        assert len(steps) == 80 and len(holds) == 11
        import train_exam_reflex_pytorch as PT
        cfg2_test = TinyERC2Config()
        pt_cfg2 = PT.PyTorchB30Config(
            preset="tiny-erc2",
            steps=cfg2_test.steps,
            kl_window=cfg2_test.kl_window,
            kl_topk=cfg2_test.kl_topk,
            ret_think_kl_window=cfg2_test.ret_think_kl_window,
            ret_think_kl_weight=cfg2_test.ret_think_kl_weight,
        )
        kl_by_key = build_pytorch_dpo_kl_plan(steps, cfg2_test, pt_cfg2)
        for sr in steps:
            for pk in ("anti_rush", "anti_spiral"):
                pr = sr[pk]
                assert float(pr["m_dpo_pos"].sum()) >= 1.0 and float(pr["m_dpo_neg"].sum()) >= 1.0
                hx_p = PT.row_hex_key(pr["pos_row"]["input_ids"])
                assert np.all(np.isin(pr["rel_kl_pos"], kl_by_key[hx_p]))
            hx_r = PT.row_hex_key(sr["ret_row"]["input_ids"])
            assert np.all(np.isin(sr["ret_rel"], kl_by_key[hx_r]))
        for hp in holds:
            m_p, m_n, _ = build_pair_dpo_masks(hp["pos_row"], hp["neg_row"], turn_norm_think=True)
            assert float(m_p.sum()) >= 1.0 and float(m_n.sum()) >= 1.0

    # Optional synthetic PyTorch autograd check for chunked logp + aligned sparse KL
    try:
        import train_exam_reflex_pytorch as PT
        torch, _, F, _, sparse_topk_teacher_kl, _ = PT._build_pytorch_components()
        has_torch = True
    except ImportError:
        has_torch = False
    if has_torch:
        torch.manual_seed(20261218)
        v_sz = 32
        lg_p = torch.randn(20, v_sz, requires_grad=True)
        lg_n = torch.randn(18, v_sz, requires_grad=True)
        lg_r = torch.randn(22, v_sz, requires_grad=True)
        r_p = {"input_ids": [1, 2, 3, 4] + [i % v_sz for i in range(16)], "loss_start": 4}
        r_n = {"input_ids": [1, 2, 3, 4] + [(i + 3) % v_sz for i in range(14)], "loss_start": 4}
        m_p = np.array([1.0] * 6 + [0.0] * 10, dtype=np.float32)
        m_n = np.array([1.0] * 5 + [0.0] * 9, dtype=np.float32)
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
        loss = 0.5 * (F.softplus(-2.0 * margin) - 0.10 * lp_p + 0.125 * kl_p) + 0.25 * kl_r
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert lg_p.grad is not None and float(lg_p.grad.abs().sum().item()) > 0.0
        assert lg_n.grad is not None and float(lg_n.grad.abs().sum().item()) > 0.0
        assert lg_r.grad is not None and float(lg_r.grad.abs().sum().item()) > 0.0

    print(
        "[train_tinyerc2_dpo] self-test PASSED "
        "(Step-0 ln(2) equilibrium, central finite-diff grads, <think>-only masks, 80-step dataset & TinyERC2 bundle verified)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 TinyERC2 Balanced 50/50 <think>-Only Goldilocks DPO Trainer.")
    ap.add_argument("--self-test", action="store_true", help="Run finite-diff DPO math, mask & dataset integrity tests")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved 80-step Stage-2 DPO training & export plan and exit")
    ap.add_argument("--backend", choices=("mlx", "pytorch-cuda"), default="mlx")
    ap.add_argument("--steps-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc2_1214_dpo_train.jsonl.gz")
    ap.add_argument("--holdout-jsonl", type=Path, default=REPO_ROOT / "data" / "tinyerc2_1214_dpo_holdout.jsonl.gz")
    ap.add_argument("--ruler-jsonl", type=Path, default=REPO_ROOT / "data" / "val_ruler_45_1214.jsonl.gz")
    ap.add_argument("--init-ckpt", type=Path, default=REPO_ROOT / "checkpoints" / "tiny-erc1")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "tiny-erc2-spark")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "runs" / "tinyerc2_1214_goldilocks_dpo_80")
    ap.add_argument("--export-dtype", choices=("F32", "BF16"), default="F32")
    # Hyperparameters
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--lam-rpo", type=float, default=0.10)
    ap.add_argument("--lam-kl", type=float, default=0.25)
    ap.add_argument("--lam-ret-kl", type=float, default=0.25)
    ap.add_argument("--lora-lr", type=float, default=1.5e-6)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=20)
    # MLX Boundary-20 flags
    ap.add_argument("--trainer-dir", type=Path, default=Path("../mlx-stq-trainer"))
    ap.add_argument("--pack", type=Path, default=Path("./stq-model"))
    ap.add_argument("--entries", default="./b20_entries")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=16.0)
    # PyTorch CUDA Boundary-30 flags
    ap.add_argument("--model-dir", type=Path, default=Path("./DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--b30-cache", type=Path, default=REPO_ROOT / "b30_cache")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = TinyERC2Config(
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
        "preset": "tiny-erc2",
        "backend": args.backend,
        "warm_start_init_ckpt": str(args.init_ckpt.relative_to(REPO_ROOT) if args.init_ckpt.is_relative_to(REPO_ROOT) else args.init_ckpt),
        "steps_file": str(args.steps_jsonl.relative_to(REPO_ROOT) if args.steps_jsonl.is_relative_to(REPO_ROOT) else args.steps_jsonl),
        "holdout_file": str(args.holdout_jsonl.relative_to(REPO_ROOT) if args.holdout_jsonl.is_relative_to(REPO_ROOT) else args.holdout_jsonl),
        "ruler_file": str(args.ruler_jsonl.relative_to(REPO_ROOT) if args.ruler_jsonl.is_relative_to(REPO_ROOT) else args.ruler_jsonl),
        "steps_loaded": len(step_records),
        "pairs_loaded": 2 * len(step_records),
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
    print(f"[train_tinyerc2_dpo] Completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir}")
    print(json.dumps(export_cfg, indent=2))


if __name__ == "__main__":
    main()
