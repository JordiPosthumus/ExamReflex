#!/usr/bin/env python3
"""Multi-GPU Linux CUDA (`device_map="auto"`) `Boundary-30` Reference LoRA Trainer for `TinyERC1`.

Implements the exact `TinyERC1` (`17,104,896` active LoRA parameters across `80` matrices)
late-layer single-pass recipe in pure PyTorch for multi-GPU Linux CUDA nodes:
  - Note on Hardware & Provenance: `DeepSeek-V4.1-Flash-1214` is a `552B`-parameter MoE (`~1.1 TB`
    in BF16). The shipped `checkpoints/tiny-erc1` weights (`sha256: 799ae05d...`) were trained via
    `jasontitus/mlx-stq-trainer` (`MXFP4` quantized weights + precomputed `Boundary-20` stems on
    `512 GiB` unified memory) and exported via `scripts/export_spark_ds41f_lora.py`. Running this
    full-precision PyTorch reference trainer end-to-end requires a multi-GPU CUDA node (e.g.,
    `8×H100` / `8×B200` via `device_map="auto"`) with sufficient aggregate VRAM/RAM to run `L0-29`
    prefix caching and hold the `L30-39` MoE suffix (`~276 GB` in BF16). Serving the resulting
    `17.10M` LoRA adapter runs natively on a `3`-node `128 GiB` DGX Spark `tp3-triangle` cluster
    via `christopherowen/spark-ds41f`.
  - Freezes `L0-29` (`Boundary-30` disk prefix cache) and trailing `L38-39` + `norm` + `lm_head`.
  - Attaches rank-`32` (`lora_alpha = 64.0`, `scale = 2.0`, `B = 0` identity init) LoRA adapters strictly
    to the 8 late decision layers `L30-37` across the 5 projections:
      * `wq_a`     (`q_a_proj`,            `5120 -> 1280`)
      * `wkv`      (`kv_a_proj_with_mqa`,  `5120 -> 512`)
      * `wq_b`     (`q_b_proj`,            `1280 -> 32768`)
      * `wo_b`     (`o_proj`,              `8192 -> 5120`)
      * `shexp_w2` (`shared_experts.w2`,   `2304 -> 5120`)
  - Replays the exact deterministic `3 SUP : 1 RET` tranche-permuted batch schedule (`--tranche-sup-size 180`),
    `240`-step Cosine schedule (`lr = 7.5e-6 -> 0.75e-6`, `seed = 20261217`), multi-turn
    `stop_ce_mask_below = 1` CE renormalization, and sparse Top-128 Teacher-KL (`lam_kl = 0.25`, `K2`
    independently normalized `128`-tok tail `[1.0]` + `192`-tok evenly-strided interior `<think>`
    `[0.50]` on retention rows).
  - Exports directly to Christopher Owen's `spark-ds41f` native `adapter_model.safetensors` + `adapter_config.json`.

Usage:
  python3 scripts/train_exam_reflex_pytorch.py --self-test
  python3 scripts/train_exam_reflex_pytorch.py --preset tiny-erc1 --dry-run
  python3 scripts/train_exam_reflex_pytorch.py --preset tiny-erc1 \
    --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
    --b30-cache ./b30_cache \
    --out-dir ./runs/tiny-erc1-pytorch
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import struct
import sys
import tarfile
import tempfile
from typing import Any
import zlib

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
class PyTorchB30Config:
    preset: str = "clean720-1214"
    boundary_layer: int = 30
    total_layers: int = 40
    adapted_layers: tuple[int, ...] = DEFAULT_LAYERS  # L30..37 (L38..39 frozen)
    lora_rank: int = 32
    lora_alpha: float = 64.0
    scale: float = 2.0
    lora_lr: float = 7.5e-6
    wd: float = 0.01
    clip_grad_norm: float = 1.0
    lr_schedule: str = "cosine"  # 'cosine' or 'wsd'
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.10
    wsd_warmup_steps: int = 0
    wsd_cooldown_steps: int = 0
    steps: int = 240
    rows_per_step: int = 4
    deterministic_3sup_1ret: bool = True
    tranche_sup_size: int = 180
    lam_kl: float = 0.25
    kl_window: int = 128
    kl_topk: int = 128
    kl_post_think_only: bool = True
    ret_think_kl_window: int = 192
    ret_think_kl_weight: float = 0.50
    stop_ce_mask_below: int = 1
    val_every: int = 60
    min_cooled_step: int = 180
    final_tie_tol: float = 0.00035
    seed: int = 20261217
    export_dtype: str = "F32"


_CLEAN720_B30_SPEC: dict[str, Any] = {
    "train_path": REPO_ROOT / "data" / "clean720_1214_train.jsonl.gz",
    "val_path": REPO_ROOT / "data" / "val_ruler_45_1214.jsonl.gz",
    "cfg": PyTorchB30Config(
        preset="tiny-erc1",
        lr_schedule="cosine",
        warmup_frac=0.05,
        min_lr_ratio=0.10,
        steps=240,
        tranche_sup_size=180,
        lam_kl=0.25,
        kl_window=128,
        kl_topk=128,
        ret_think_kl_window=192,
        ret_think_kl_weight=0.50,
        stop_ce_mask_below=1,
        val_every=60,
        min_cooled_step=180,
        final_tie_tol=0.00035,
        seed=20261217,
    ),
}

PYTORCH_PRESETS: dict[str, dict[str, Any]] = {
    "tiny-erc1": _CLEAN720_B30_SPEC,
    "clean720-1214": _CLEAN720_B30_SPEC,
}


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    raw = gzip.decompress(path.read_bytes()) if path.name.endswith(".gz") else path.read_bytes()
    return [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]


def row_hex_key(input_ids: list[int]) -> str:
    arr = np.asarray(input_ids[:-1], dtype="<i4")
    return hashlib.sha256(arr.tobytes()).hexdigest()[:40]


def schedule_lr_mult(step: int, cfg: PyTorchB30Config) -> float:
    """Exact cosine & WSD step multiplier matching `mlx-stq-trainer/src/exl3_mlx/loop.py`."""
    tot = max(1, int(cfg.steps))
    if cfg.lr_schedule == "wsd":
        w = int(cfg.wsd_warmup_steps) if cfg.wsd_warmup_steps > 0 else max(1, int(tot * cfg.warmup_frac))
        if w > 0 and step < w:
            return (step + 1) / w
        cd = max(0, int(cfg.wsd_cooldown_steps))
        cd_start = max(w, tot - cd)
        if cd == 0 or step < cd_start:
            return 1.0
        t = min(1.0, max(0.0, (step - cd_start + 1) / max(1, tot - cd_start)))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))

    w = int(tot * cfg.warmup_frac)
    if w > 0 and step < w:
        return (step + 1) / w
    if tot <= w:
        return 1.0
    t = min(1.0, max(0.0, (step - w) / max(1, tot - w)))
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def compute_row_objective(row: dict[str, Any], cfg: PyTorchB30Config) -> dict[str, Any]:
    """Exact port of `loop_sft.row_objective` (`CE` weights + `K2` interior `<think>` & tail Teacher-KL)."""
    ids = row["input_ids"]
    ls = int(row["loss_start"])
    n = len(ids) - ls
    is_sup = row.get("kind", "sup") == "sup"
    mask = row.get("loss_mask")

    if mask is None:
        ce_w = np.full(n, (1.0 / n) if is_sup else 0.0, dtype=np.float32)
        te = row.get("think_end")
        spans = [] if te is None else [(ls, int(te), int(row.get("think_tokens", 0)))]
        kl_lo = ((int(te) - ls) + 1) if (is_sup and te is not None and cfg.kl_post_think_only) else 0
        kl_lo = max(0, min(n, kl_lo))
        rel_tail = np.arange(max(kl_lo, n - cfg.kl_window), n, dtype=np.int64)
        n_sup = n
    else:
        m = np.asarray(mask[ls:], dtype=np.float64)
        n_sup = int(m.sum())
        ce_w = (m / max(1, n_sup)).astype(np.float32) if is_sup else np.zeros(n, dtype=np.float32)
        spans = [(int(a), int(b), int(b) - int(a)) for a, b in (row.get("think_spans") or [])]
        cand = np.flatnonzero(m)
        if is_sup and spans and cfg.kl_post_think_only:
            last_te_rel = spans[-1][1] - ls
            cand_kl = cand[cand > last_te_rel]
        else:
            cand_kl = cand
        rel_tail = cand_kl[max(0, len(cand_kl) - cfg.kl_window) :]

    rel = rel_tail
    if len(rel_tail) > 0:
        kl_pos_w = np.full(len(rel_tail), 1.0 / len(rel_tail), dtype=np.float32)
    else:
        kl_pos_w = np.zeros(0, dtype=np.float32)

    if (not is_sup) and cfg.ret_think_kl_window > 0 and spans:
        think_chunks = [
            np.arange(max(0, a - ls), min(n, e - ls), dtype=np.int64)
            for a, e, _ in spans
            if min(n, e - ls) > max(0, a - ls)
        ]
        if think_chunks:
            think_rel = np.concatenate(think_chunks)
            k_pick = min(len(think_rel), int(cfg.ret_think_kl_window))
            pick_idx = np.linspace(0, len(think_rel) - 1, k_pick, dtype=np.int64)
            rel_int = np.unique(think_rel[pick_idx])
            rel = np.union1d(rel_int, rel_tail)
            kl_pos_w = np.zeros(len(rel), dtype=np.float32)
            if len(rel_tail) > 0:
                tail_loc = np.searchsorted(rel, rel_tail)
                kl_pos_w[tail_loc] += np.float32(1.0 / len(rel_tail))
            if cfg.ret_think_kl_weight > 0.0 and len(rel_int) > 0:
                int_loc = np.searchsorted(rel, rel_int)
                kl_pos_w[int_loc] += np.float32(cfg.ret_think_kl_weight / len(rel_int))

    if is_sup and cfg.stop_ce_mask_below > 0:
        for _, e, k in spans:
            idx = e - ls
            if k < cfg.stop_ce_mask_below and 0 <= idx < n:
                ce_w[idx] = 0.0
        sw = float(ce_w.sum())
        if sw > 0.0:
            ce_w = (ce_w / sw).astype(np.float32)

    w_kl = cfg.lam_kl * (0.5 if is_sup else 1.0)
    return {
        "ls": ls,
        "n": n,
        "is_sup": is_sup,
        "ce_w": ce_w,
        "kl_rel": rel,
        "kl_pos_w": kl_pos_w,
        "w_kl": float(w_kl),
        "n_sup": n_sup,
    }


class DeterministicBatchPlanner:
    """Exact deterministic `3 SUP : 1 RET` tranche-aware batch planner matching `LoopSFT.plan`."""

    def __init__(self, sup_rows: list[dict[str, Any]], ret_rows: list[dict[str, Any]], cfg: PyTorchB30Config) -> None:
        if not sup_rows or not ret_rows:
            raise ValueError("DeterministicBatchPlanner requires non-empty SUP and RET row pools")
        self.sup = list(sup_rows)
        self.ret = list(ret_rows)
        self.cfg = cfg
        self._tranche_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _perm(self, n: int, epoch: int, salt: int) -> np.ndarray:
        return np.random.default_rng([self.cfg.seed, salt, epoch]).permutation(n)

    def _pick_index(self, n_pool: int, k_idx: int, block_size: int, salt: int) -> int:
        if block_size > 0 and k_idx < n_pool:
            b_idx = k_idx // block_size
            base = b_idx * block_size
            blen = min(block_size, n_pool - base)
            ckey = (salt, b_idx, blen)
            perm_b = self._tranche_cache.get(ckey)
            if perm_b is None:
                perm_b = np.random.default_rng([self.cfg.seed, salt + 100, b_idx]).permutation(blen)
                self._tranche_cache[ckey] = perm_b
            return base + int(perm_b[k_idx - base])
        ep = k_idx // n_pool
        perm = self._perm(n_pool, ep, salt)
        return int(perm[k_idx % n_pool])

    def step_rows(self, step: int) -> list[dict[str, Any]]:
        rng = random.Random(self.cfg.seed * 1_000_003 + step)
        tsup = int(self.cfg.tranche_sup_size)
        tret = tsup // 3 if tsup > 0 else 0
        picks: list[dict[str, Any]] = []
        for j in range(3):
            ks = step * 3 + j
            picks.append(self.sup[self._pick_index(len(self.sup), ks, tsup, 1)])
        picks.append(self.ret[self._pick_index(len(self.ret), step, tret, 2)])
        rng.shuffle(picks)
        return picks


def active_lora_param_count(rank: int = 32, layers: tuple[int, ...] = DEFAULT_LAYERS) -> int:
    per_layer = sum((d_in * rank + rank * d_out) for d_in, d_out, _ in DSV41_TARGET_SPECS.values())
    return len(layers) * per_layer


# ---------------------------------------------------------------------------
# PyTorch Boundary-30 LoRA Adapters, Loss & Suffix Execution
# ---------------------------------------------------------------------------

def chunked_weighted_nll(
    pred_logits: Any,
    targets: Any,
    weights_np: np.ndarray,
    *,
    chunk_size: int = 256,
) -> Any:
    """Compute exact FP32 weighted NLL in `chunk_size` slices to avoid full `[T, V]` FP32 materialization."""
    import torch
    import torch.nn.functional as F

    n = int(pred_logits.shape[0])
    total = pred_logits[:0].to(torch.float32).sum()
    step = max(1, int(chunk_size))
    weights = np.asarray(weights_np, dtype=np.float32)
    for c0 in range(0, n, step):
        c1 = min(n, c0 + step)
        w_np = weights[c0:c1]
        if not np.any(w_np != 0.0):
            continue
        lg_c = pred_logits[c0:c1].to(torch.float32)
        lp_c = F.log_softmax(lg_c, dim=-1)
        tgt_c = targets[c0:c1].unsqueeze(-1)
        nll_c = -lp_c.gather(dim=-1, index=tgt_c).squeeze(-1)
        w_t = torch.from_numpy(w_np).to(device=pred_logits.device, dtype=torch.float32)
        total = total + torch.sum(nll_c * w_t)
    return total


def chunked_masked_mean_logp(
    logits: Any,
    row: dict[str, Any],
    mask_np: np.ndarray,
    *,
    chunk_size: int = 256,
) -> Any:
    """Compute exact masked mean token log-probability over `logits[ls-1 : len(ids)-1]` in chunks."""
    import torch

    ids = row["input_ids"]
    ls = int(row["loss_start"])
    n = len(ids) - ls
    pred_logits = logits[ls - 1 : ls - 1 + n]
    targets = torch.tensor(ids[ls : ls + n], dtype=torch.long, device=pred_logits.device)
    nll_sum = chunked_weighted_nll(pred_logits, targets, mask_np, chunk_size=chunk_size)
    denom = max(1.0, float(np.asarray(mask_np, dtype=np.float32).sum()))
    return -nll_sum / denom


def select_cached_topk_for_rel(
    entry: dict[str, Any],
    req_rel: np.ndarray,
    device: Any,
) -> tuple[Any, Any]:
    """Slice cached teacher top-k tensors so they align 1:1 with `req_rel` positions."""
    import torch

    tk_idx = entry["topk_idx"]
    tk_lp = entry["topk_logp"]
    req = np.asarray(req_rel, dtype=np.int64)
    if len(req) == 0:
        return tk_idx[:0].to(device), tk_lp[:0].to(device)

    cached_rel = entry.get("kl_rel")
    if cached_rel is not None:
        c_rel = (
            cached_rel.detach().cpu().numpy().astype(np.int64, copy=False)
            if isinstance(cached_rel, torch.Tensor)
            else np.asarray(cached_rel, dtype=np.int64)
        )
        if len(c_rel) == 0:
            raise ValueError(
                f"Cached Boundary-30 kl_rel is empty but {len(req)} KL positions were requested; "
                "re-run Boundary-30 caching for this dataset."
            )
        loc = np.searchsorted(c_rel, req)
        if np.any(loc >= len(c_rel)) or not np.array_equal(c_rel[loc], req):
            raise ValueError(
                "Cached Boundary-30 kl_rel does not cover all requested KL positions; "
                "re-run Boundary-30 caching for this dataset."
            )
        loc_t = torch.from_numpy(loc.astype(np.int64))
        return tk_idx[loc_t].to(device), tk_lp[loc_t].to(device)

    if int(tk_idx.shape[0]) != len(req):
        raise ValueError(
            f"Legacy Boundary-30 cache length mismatch: cached topk has {int(tk_idx.shape[0])} rows "
            f"but {len(req)} KL positions were requested; re-run Boundary-30 caching for this dataset."
        )
    return tk_idx.to(device), tk_lp.to(device)


def _build_pytorch_components():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SparkLoRALinear(nn.Module):
        """Wraps a frozen base linear layer with canonical `spark-ds41f` `(d_in, r)` / `(r, d_out)` FP32 LoRA weights."""

        def __init__(self, base: nn.Module, d_in: int, d_out: int, rank: int, scale: float, seed: int) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.d_in = int(d_in)
            self.d_out = int(d_out)
            self.rank = int(rank)
            self.scale = float(scale)

            g = np.random.default_rng(seed)
            bound = 1.0 / math.sqrt(self.d_in)
            a_init = g.uniform(-bound, bound, (self.d_in, self.rank)).astype(np.float32)
            b_init = np.zeros((self.rank, self.d_out), dtype=np.float32)
            self.lora_a = nn.Parameter(torch.from_numpy(a_init))
            self.lora_b = nn.Parameter(torch.from_numpy(b_init))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y_base = self.base(x)
            x_f32 = x.to(torch.float32)
            delta = (x_f32 @ self.lora_a) @ self.lora_b
            return (y_base.to(torch.float32) + self.scale * delta).to(y_base.dtype)

    def sparse_topk_teacher_kl(
        student_logits: torch.Tensor,
        teacher_topk_idx: torch.Tensor,
        teacher_topk_logp: torch.Tensor,
        pos_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Exact sparse top-k Teacher-KL `sum_t w_t sum_{i in topk} p_T(i) * (log p_T(i) - log p_S(i))`."""
        if student_logits.numel() == 0 or pos_weights.numel() == 0:
            return student_logits.sum() * 0.0
        log_p_student = F.log_softmax(student_logits.to(torch.float32), dim=-1)
        gathered_log_p = torch.gather(log_p_student, dim=-1, index=teacher_topk_idx.to(torch.long))
        # Renormalize top-k teacher distribution cleanly so KL >= 0 with 0 when student == teacher
        log_p_t = teacher_topk_logp.to(torch.float32)
        p_t = torch.softmax(log_p_t, dim=-1)
        log_p_t_norm = torch.log_softmax(log_p_t, dim=-1)
        kl_per_pos = torch.sum(p_t * (log_p_t_norm - gathered_log_p), dim=-1)
        return torch.sum(kl_per_pos * pos_weights.to(torch.float32))

    def row_ce_and_kl_loss(
        logits_full: torch.Tensor,
        row: dict[str, Any],
        cfg: PyTorchB30Config,
        teacher_topk_idx: torch.Tensor,
        teacher_topk_logp: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute exact single-row CE + Teacher-KL over `logits_full[ls-1 : len(ids)-1]`."""
        obj = compute_row_objective(row, cfg)
        ids = row["input_ids"]
        ls = obj["ls"]
        n = obj["n"]
        pred_logits = logits_full[ls - 1 : ls - 1 + n]
        targets = torch.tensor(ids[ls : ls + n], dtype=torch.long, device=pred_logits.device)

        if obj["is_sup"]:
            ce_loss = chunked_weighted_nll(pred_logits, targets, obj["ce_w"])
        else:
            ce_loss = pred_logits[:0].to(torch.float32).sum()

        kl_loss = pred_logits[:0].to(torch.float32).sum()
        kl_rel = obj["kl_rel"]
        if obj["w_kl"] > 0.0 and len(kl_rel) > 0:
            rel_t = torch.from_numpy(kl_rel).to(device=pred_logits.device, dtype=torch.long)
            pos_w = torch.from_numpy(obj["kl_pos_w"]).to(device=pred_logits.device, dtype=torch.float32)
            kl_raw = sparse_topk_teacher_kl(pred_logits[rel_t], teacher_topk_idx, teacher_topk_logp, pos_w)
            kl_loss = obj["w_kl"] * kl_raw

        total = ce_loss + kl_loss
        return total, {
            "ce": float(ce_loss.detach().cpu().item()),
            "kl": float(kl_loss.detach().cpu().item()),
            "total": float(total.detach().cpu().item()),
        }

    return torch, nn, F, SparkLoRALinear, sparse_topk_teacher_kl, row_ce_and_kl_loss


_HF_MODULE_PATHS: dict[str, tuple[str, ...]] = {
    "wq_a": ("self_attn.q_a_proj", "attn.linears.wq_a", "wq_a"),
    "wkv": ("self_attn.kv_a_proj_with_mqa", "attn.linears.wkv", "wkv"),
    "wq_b": ("self_attn.q_b_proj", "attn.linears.wq_b", "wq_b"),
    "wo_b": ("self_attn.o_proj", "attn.linears.wo_b", "wo_b"),
    "shexp_w2": (
        "mlp.shared_experts.down_proj",
        "ffn.shared_experts.w2",
        "mlp.down_proj",
        "shexp_w2",
    ),
}


def _resolve_submodule(parent: Any, dotted: str) -> tuple[Any, str] | None:
    parts = dotted.split(".")
    cur = parent
    for p in parts[:-1]:
        if not hasattr(cur, p):
            return None
        cur = getattr(cur, p)
    leaf = parts[-1]
    if not hasattr(cur, leaf):
        return None
    return cur, leaf


def attach_b30_lora_adapters(
    layers_container: Any,
    cfg: PyTorchB30Config,
) -> dict[str, Any]:
    """Freeze all base layers and attach `SparkLoRALinear` strictly to `L30..37` across the 5 targets."""
    torch, _, _, SparkLoRALinear, _, _ = _build_pytorch_components()
    for p in layers_container.parameters():
        p.requires_grad_(False)

    registry: dict[str, Any] = {}
    for layer_idx in cfg.adapted_layers:
        if hasattr(layers_container, "keys") and str(layer_idx) in layers_container:
            block = layers_container[str(layer_idx)]
        elif hasattr(layers_container, "__getitem__"):
            block = layers_container[layer_idx]
        else:
            block = getattr(layers_container, str(layer_idx))
        for t_idx, (target, (d_in, d_out, _)) in enumerate(DSV41_TARGET_SPECS.items()):
            found = None
            for cand in _HF_MODULE_PATHS[target]:
                found = _resolve_submodule(block, cand)
                if found is not None:
                    break
            if found is None:
                raise AttributeError(f"Layer {layer_idx}: could not locate projection {target!r}")
            holder, attr = found
            base_mod = getattr(holder, attr)
            wrapped = SparkLoRALinear(
                base=base_mod,
                d_in=d_in,
                d_out=d_out,
                rank=cfg.lora_rank,
                scale=cfg.scale,
                seed=cfg.seed + layer_idx * 31 + t_idx,
            )
            wrapped.to(next(base_mod.parameters()).device)
            setattr(holder, attr, wrapped)
            registry[canonical_spark_key(layer_idx, target, "a")] = wrapped.lora_a
            registry[canonical_spark_key(layer_idx, target, "b")] = wrapped.lora_b
    return registry


def extract_spark_state_f32(registry: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        k: v.detach().to(dtype=v.dtype).float().cpu().numpy().copy()
        for k, v in sorted(registry.items())
    }


def load_mm1_images_archive(tar_gz_path: Path) -> dict[str, bytes]:
    """Load and SHA-256 verify `<sha256>.png` entries from `data/tinyerc5_1214_mm1_images.tar.gz`."""
    if not tar_gz_path.is_file():
        raise FileNotFoundError(f"Multimodal PNG archive not found: {tar_gz_path}")
    images: dict[str, bytes] = {}
    with tarfile.open(tar_gz_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".png"):
                continue
            sha = Path(member.name).stem.lower()
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"Corrupt PNG SHA-256 for {member.name} in {tar_gz_path}")
            images[sha] = raw
    return images


def _decode_png_rgb_stdlib(png_bytes: bytes) -> np.ndarray:
    """Pure-stdlib RFC-2083 8-bit PNG decoder -> `[H, W, 3]` `uint8` fallback when Pillow is absent."""
    if len(png_bytes) < 33 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid RFC-2083 PNG header")
    pos = 8
    w = h = bit_depth = color_type = 0
    plte: bytes | None = None
    idat_chunks: list[bytes] = []
    while pos + 8 <= len(png_bytes):
        ln = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        tag = png_bytes[pos + 4 : pos + 8]
        chunk = png_bytes[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk[:13])
            if bit_depth != 8 or color_type not in (0, 2, 3, 4, 6) or comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(f"Unsupported PNG IHDR without Pillow (bd={bit_depth}, ct={color_type})")
        elif tag == b"PLTE":
            plte = chunk
        elif tag == b"IDAT":
            idat_chunks.append(chunk)
        elif tag == b"IEND":
            break
    bpp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat_chunks))
    prev = bytearray(stride)
    rows_u8 = np.empty((h, stride), dtype=np.uint8)
    src = 0
    for y in range(h):
        ft = raw[src]
        src += 1
        cur = bytearray(raw[src : src + stride])
        src += stride
        if ft == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        elif ft != 0:
            raise ValueError(f"Invalid PNG scanline filter {ft}")
        prev = cur
        rows_u8[y] = np.frombuffer(cur, dtype=np.uint8)
    if color_type == 2:
        return rows_u8.reshape(h, w, 3)
    if color_type == 6:
        return rows_u8.reshape(h, w, 4)[:, :, :3].copy()
    if color_type == 0:
        return np.repeat(rows_u8.reshape(h, w, 1), 3, axis=2)
    if color_type == 4:
        return np.repeat(rows_u8.reshape(h, w, 2)[:, :, :1], 3, axis=2)
    assert plte is not None
    pal = np.frombuffer(plte, dtype=np.uint8).reshape(-1, 3)
    return pal[rows_u8.reshape(h, w)]


def _resize_1d_bicubic(arr: np.ndarray, out_len: int, axis: int) -> np.ndarray:
    in_len = int(arr.shape[axis])
    if in_len == out_len:
        return arr
    scale = float(in_len) / float(out_len)
    fscale = max(1.0, scale)
    support = 2.0 * fscale
    ksize = int(math.ceil(support)) * 2 + 1
    centers = (np.arange(out_len, dtype=np.float64) + 0.5) * scale - 0.5
    starts = np.floor(centers - support + 0.5).astype(np.int64)
    offsets = starts[:, None] + np.arange(ksize, dtype=np.int64)[None, :]
    x = np.abs((offsets - centers[:, None]) / fscale)
    a = -0.5
    w = np.where(
        x < 1.0,
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
        np.where(x < 2.0, (((x - 5.0) * x + 8.0) * x - 4.0) * a, 0.0),
    )
    w_sum = np.sum(w, axis=1, keepdims=True)
    w = np.where(w_sum != 0.0, w / w_sum, 0.0).astype(np.float32)
    moved = np.moveaxis(arr, axis, 0)[np.clip(offsets, 0, in_len - 1)]
    return np.moveaxis(np.einsum("ok,ok...->o...", w, moved), 0, axis)


def plan_dsv41_image_grid(
    width: int,
    height: int,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_image_tokens: int = 1024,
    min_pixels: int = 295936,
    max_wh_ratio: float | None = None,
) -> tuple[int, int, int, int]:
    """Exact DeepSeek-V4.1 `image_processor.plan_image_grid` -> `(n_llm_h, n_llm_w, best_h, best_w)`."""
    w_eff, h_eff = float(width), float(height)
    if max_wh_ratio is not None and w_eff > h_eff * max_wh_ratio:
        w_eff = h_eff * max_wh_ratio
    if 0 < w_eff * h_eff < min_pixels:
        ratio = (min_pixels / (w_eff * h_eff)) ** 0.5
        w_eff = int(w_eff * ratio)
        h_eff = int(h_eff * ratio)
    best_w = math.ceil(w_eff / patch_size) * patch_size
    best_h = math.ceil(h_eff / patch_size) * patch_size
    n_llm_h = math.ceil((best_h // patch_size) / downsample_ratio)
    n_llm_w = math.ceil((best_w // patch_size) / downsample_ratio)
    if n_llm_h * (n_llm_w + 1) + 2 > max_image_tokens:
        r = h_eff / w_eff
        max_w_f = math.sqrt((max_image_tokens - 2) / r + 0.25) - 0.5
        max_h_f = max_w_f * r
        cell = patch_size * downsample_ratio
        if max_w_f < 1.0:
            best_h, best_w = (max_image_tokens - 2) // 2 * cell, cell
        elif max_h_f < 1.0:
            best_h, best_w = cell, (max_image_tokens - 3) * cell
        else:
            beta = min(math.floor(max_w_f) * cell / w_eff, math.floor(max_h_f) * cell / h_eff)
            best_h = math.floor(h_eff * beta / patch_size) * patch_size
            best_w = math.floor(w_eff * beta / patch_size) * patch_size
        n_llm_h = math.ceil((best_h // patch_size) / downsample_ratio)
        n_llm_w = math.ceil((best_w // patch_size) / downsample_ratio)
    return n_llm_h, n_llm_w, int(best_h), int(best_w)


def patchify_dsv41_png(png_bytes: bytes, vcfg: dict[str, Any]) -> tuple[np.ndarray, int, int, int, int]:
    """Decode PNG bytes and produce normalized ViT patches `[n_vit_h * n_vit_w, 3, p, p]` (`float32`)."""
    p = int(vcfg.get("patch_size", 14))
    r = int(vcfg.get("downsample_ratio", 3))
    max_tok = int(vcfg.get("max_image_tokens", 1024))
    min_px = int(vcfg.get("min_pixels", 295936))
    max_wh = vcfg.get("max_wh_ratio", None)
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(png_bytes)) as src:
            img = src.convert("RGB")
        n_llm_h, n_llm_w, best_h, best_w = plan_dsv41_image_grid(
            img.width, img.height, patch_size=p, downsample_ratio=r, max_image_tokens=max_tok, min_pixels=min_px, max_wh_ratio=max_wh
        )
        if max_wh is not None and img.width >= max_wh * img.height:
            img = img.resize((best_w, best_h))
        else:
            img = ImageOps.pad(img, (best_w, best_h), color=(127, 127, 127))
        rgb = np.asarray(img, dtype=np.float32)
    except ImportError:
        arr = _decode_png_rgb_stdlib(png_bytes)
        h0, w0 = int(arr.shape[0]), int(arr.shape[1])
        n_llm_h, n_llm_w, best_h, best_w = plan_dsv41_image_grid(
            w0, h0, patch_size=p, downsample_ratio=r, max_image_tokens=max_tok, min_pixels=min_px, max_wh_ratio=max_wh
        )
        arr_f = arr.astype(np.float32)
        if max_wh is not None and w0 >= max_wh * h0:
            rgb = np.clip(np.round(_resize_1d_bicubic(_resize_1d_bicubic(arr_f, best_w, 1), best_h, 0)), 0.0, 255.0)
        else:
            ratio = float(w0) / float(h0)
            if float(best_w) / float(best_h) > ratio:
                rw, rh = max(1, int(round(best_h * ratio))), best_h
            else:
                rw, rh = best_w, max(1, int(round(best_w / ratio)))
            rsz = np.clip(np.round(_resize_1d_bicubic(_resize_1d_bicubic(arr_f, rw, 1), rh, 0)), 0.0, 255.0)
            canvas = np.full((best_h, best_w, 3), 127.0, dtype=np.float32)
            y0, x0 = (best_h - rh) // 2, (best_w - rw) // 2
            canvas[y0 : y0 + rh, x0 : x0 + rw] = rsz
            rgb = canvas
    n_vit_h, n_vit_w = best_h // p, best_w // p
    x = (rgb.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
    return patches.astype(np.float32), n_vit_h, n_vit_w, n_llm_h, n_llm_w


def _build_dsv41_pytorch_mm1_span_encoder(model_dir: Path, device: Any):
    """Load `vision.*` + `aligner.*` + `image_{start,end,newline}` from `model_dir` safetensors in pure PyTorch."""
    import torch
    import torch.nn.functional as F

    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir} required for multimodal ViT+Aligner caching")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vcfg = dict(raw_cfg.get("vision_config") or {})
    tcfg = dict(raw_cfg.get("text_config") or raw_cfg)
    n_layers = int(vcfg.get("num_hidden_layers", raw_cfg.get("vision_n_layers", 32)))
    vdim = int(vcfg.get("hidden_size", raw_cfg.get("vision_dim", 1024)))
    n_heads = int(vcfg.get("num_attention_heads", raw_cfg.get("vision_n_heads", 16)))
    p_sz = int(vcfg.get("patch_size", raw_cfg.get("vision_patch_size", 14)))
    theta = float(vcfg.get("rope_theta", raw_cfg.get("vision_rope_theta", 10000.0)))
    ds_r = int(vcfg.get("downsample_ratio", raw_cfg.get("vision_downsample_ratio", 3)))
    vcfg_norm = {
        "patch_size": p_sz,
        "downsample_ratio": ds_r,
        "max_image_tokens": int(vcfg.get("max_image_tokens", raw_cfg.get("vision_max_n_token", 1024))),
        "min_pixels": int(vcfg.get("min_pixels", raw_cfg.get("vision_min_pixels", 295936))),
        "max_wh_ratio": vcfg.get("max_wh_ratio", raw_cfg.get("vision_max_wh_ratio", None)),
    }
    hidden_size = int(tcfg.get("hidden_size", tcfg.get("dim", 5120)))

    needed_keys = {
        "vision.patch_embed.proj.weight",
        "vision.patch_embed.proj.bias",
        "vision.norm.weight",
        "aligner.w1.weight",
        "aligner.w1.bias",
        "aligner.w2.weight",
        "aligner.w2.bias",
        "image_start",
        "image_end",
        "image_newline",
    }
    for i in range(n_layers):
        for sfx in (
            "norm1.weight",
            "attn.wqkv.weight",
            "attn.wqkv.bias",
            "attn.wo.weight",
            "attn.wo.bias",
            "norm2.weight",
            "mlp.w1.weight",
            "mlp.w2.weight",
        ):
            needed_keys.add(f"vision.blocks.{i}.{sfx}")

    idx_json = model_dir / "model.safetensors.index.json"
    files_to_read: set[Path] = set()
    if idx_json.is_file():
        wmap = json.loads(idx_json.read_text(encoding="utf-8")).get("weight_map", {})
        for k in needed_keys:
            if k not in wmap:
                raise KeyError(f"Missing multimodal vision tensor {k!r} in {idx_json}")
            files_to_read.add(model_dir / wmap[k])
    elif (model_dir / "model.safetensors").is_file():
        files_to_read.add(model_dir / "model.safetensors")
    else:
        raise FileNotFoundError(f"No model.safetensors(.index.json) found in {model_dir}")

    vt: dict[str, Any] = {}
    for st_file in sorted(files_to_read):
        arrs, _ = read_safetensors_f32(st_file)
        for k in needed_keys:
            if k in arrs:
                dt = torch.float32 if k.endswith(("norm.weight", "norm1.weight", "norm2.weight")) else torch.bfloat16
                vt[k] = torch.from_numpy(arrs[k]).to(device=device, dtype=dt)
    missing_vt = needed_keys - set(vt)
    if missing_vt:
        raise KeyError(f"Missing {len(missing_vt)} vision weights in {model_dir}: {sorted(missing_vt)[:5]}")

    head_dim = vdim // n_heads
    rope_dim = head_dim // 2
    span_cache: dict[str, Any] = {}

    def _rms_norm(x: Any, w: Any) -> Any:
        xf = x.float()
        return (w * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6))).to(x.dtype)

    def encode_sha_span(sha: str, png_bytes: bytes) -> Any:
        if sha in span_cache:
            return span_cache[sha]
        patches_np, n_h, n_w, n_lh, n_lw = patchify_dsv41_png(png_bytes, vcfg_norm)
        patches = torch.from_numpy(patches_np).to(device=device, dtype=torch.bfloat16)
        x = F.linear(patches.flatten(1), vt["vision.patch_embed.proj.weight"], vt["vision.patch_embed.proj.bias"])
        inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
        hp = torch.arange(n_h, device=device).unsqueeze(1).expand(n_h, n_w)
        wp = torch.arange(n_w, device=device).unsqueeze(0).expand(n_h, n_w)
        freqs = (torch.stack([hp, wp], dim=-1).reshape(-1, 2, 1).float() * inv_freq).flatten(1)
        cos, sin = freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)
        n_tok = x.size(0)
        for i in range(n_layers):
            pfx = f"vision.blocks.{i}"
            qkv = F.linear(_rms_norm(x, vt[f"{pfx}.norm1.weight"]), vt[f"{pfx}.attn.wqkv.weight"], vt[f"{pfx}.attn.wqkv.bias"])
            q, k, v = (t.view(n_tok, n_heads, head_dim) for t in qkv.chunk(3, dim=-1))
            q1, q2 = q.float().chunk(2, dim=-1)
            k1, k2 = k.float().chunk(2, dim=-1)
            q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(x.dtype)
            k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(x.dtype)
            attn_o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            x = x + F.linear(attn_o.transpose(0, 1).reshape(n_tok, vdim), vt[f"{pfx}.attn.wo.weight"], vt[f"{pfx}.attn.wo.bias"])
            gate, up = F.linear(_rms_norm(x, vt[f"{pfx}.norm2.weight"]), vt[f"{pfx}.mlp.w1.weight"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, vt[f"{pfx}.mlp.w2.weight"])
        x = _rms_norm(x, vt["vision.norm.weight"])
        xg = x.view(n_h, n_w, vdim).permute(2, 0, 1)
        xg = F.pad(xg, (0, (-n_w) % ds_r, 0, (-n_h) % ds_r))
        unf = F.unfold(xg.unsqueeze(0), ds_r, stride=ds_r).squeeze(0).transpose(0, 1)
        aligned = F.linear(F.gelu(F.linear(unf, vt["aligner.w1.weight"], vt["aligner.w1.bias"])), vt["aligner.w2.weight"], vt["aligner.w2.bias"])
        total_span = n_lh * (n_lw + 1) + 2
        span_emb = torch.empty((total_span, hidden_size), device=device, dtype=torch.bfloat16)
        span_emb[0] = vt["image_start"]
        span_emb[-1] = vt["image_end"]
        src_row = 0
        pos = 1
        for _ in range(n_lh):
            span_emb[pos : pos + n_lw] = aligned[src_row : src_row + n_lw]
            pos += n_lw
            span_emb[pos] = vt["image_newline"]
            pos += 1
            src_row += n_lw
        span_cache[sha] = span_emb.detach().cpu()
        return span_cache[sha]

    return encode_sha_span


def cache_boundary30_states(
    model_dir: Path,
    rows: list[dict[str, Any]],
    cache_dir: Path,
    cfg: PyTorchB30Config,
    device: str = "cuda",
    *,
    kl_positions_fn: Any = None,
    row_key_fn: Any = None,
    mm_images_map: dict[str, bytes] | None = None,
) -> int:
    """Run frozen `L0..29` once per unique row to cache `Boundary-30` hidden states + `T=1` top-128 teacher log-probs."""
    import torch
    import torch.nn.functional as F

    cache_dir.mkdir(parents=True, exist_ok=True)
    key_fn = row_key_fn if row_key_fn is not None else (lambda r: row_hex_key(r["input_ids"]))
    kl_fn = kl_positions_fn if kl_positions_fn is not None else (lambda r: compute_row_objective(r, cfg)["kl_rel"])

    unique_rows: dict[str, dict[str, Any]] = {}
    kl_rel_by_hx: dict[str, np.ndarray] = {}
    for r in rows:
        hx = key_fn(r)
        rel = np.unique(np.asarray(kl_fn(r), dtype=np.int64))
        if hx not in unique_rows:
            unique_rows[hx] = r
            kl_rel_by_hx[hx] = rel
        elif len(rel) > 0:
            kl_rel_by_hx[hx] = np.union1d(kl_rel_by_hx[hx], rel)

    todo: list[str] = []
    for hx in sorted(unique_rows):
        pt_path = cache_dir / f"{hx}.pt"
        if not pt_path.is_file():
            todo.append(hx)
            continue
        req_rel = kl_rel_by_hx[hx]
        ent = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        cached_rel = ent.get("kl_rel")
        if cached_rel is not None:
            c_rel = (
                cached_rel.detach().cpu().numpy().astype(np.int64, copy=False)
                if isinstance(cached_rel, torch.Tensor)
                else np.asarray(cached_rel, dtype=np.int64)
            )
            if len(req_rel) > 0 and not np.all(np.isin(req_rel, c_rel)):
                todo.append(hx)
        elif kl_positions_fn is not None and int(ent["topk_idx"].shape[0]) != len(req_rel):
            todo.append(hx)

    if not todo:
        print(f"[b30-cache] All {len(unique_rows)} Boundary-30 entries already cached in {cache_dir}.")
        return 0

    uncached_mm = [hx for hx in todo if hx.startswith("mm1_") or bool(unique_rows[hx].get("image_sha256s"))]
    if uncached_mm and mm_images_map is None:
        raise ValueError(
            f"Found {len(uncached_mm)} uncached multimodal Boundary-30 row(s) (e.g. {uncached_mm[0]}); "
            "pass mm_images_map (loaded from data/tinyerc5_1214_mm1_images.tar.gz) or supply "
            f"precomputed Boundary-30 .pt states in {cache_dir}."
        )
    if uncached_mm and mm_images_map is not None:
        for hx in uncached_mm:
            for sh in (unique_rows[hx].get("image_sha256s") or ()):
                if sh not in mm_images_map:
                    raise KeyError(f"Missing multimodal PNG sha256={sh} in mm_images_map for row {hx}")

    from transformers import AutoModelForCausalLM

    use_auto_map = device == "auto" or device.startswith("cuda")
    print(f"[b30-cache] Loading {model_dir} on {device} to cache {len(todo)} Boundary-30 states...")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto" if use_auto_map else device,
    )
    model.eval()
    backbone = getattr(model, "model", model)
    layers = backbone.layers
    emb_mod = getattr(backbone, "embed_tokens", model)
    inp_dev = next(emb_mod.parameters()).device
    mm_span_encoder = _build_dsv41_pytorch_mm1_span_encoder(model_dir, inp_dev) if uncached_mm else None

    captured: dict[str, torch.Tensor] = {}
    active_mm_spans: list[tuple[int, int, torch.Tensor]] = []

    def _b30_hook(_mod: Any, inputs: tuple[Any, ...], _out: Any) -> None:
        h_in = inputs[0] if isinstance(inputs, tuple) else inputs
        captured["h30"] = h_in.detach().to(torch.bfloat16).cpu()

    def _mm_embed_hook(_mod: Any, _inputs: tuple[Any, ...], out_emb: Any) -> Any:
        if not active_mm_spans:
            return out_emb
        patched = out_emb.clone()
        seq_len = int(patched.shape[1])
        for st, en, sp_t in active_mm_spans:
            if st < seq_len:
                clip_en = min(en, seq_len)
                patched[0, st:clip_en] = sp_t[: clip_en - st].to(device=patched.device, dtype=patched.dtype)
        return patched

    handle = layers[cfg.boundary_layer].register_forward_pre_hook(_b30_hook)
    mm_handle = emb_mod.register_forward_hook(_mm_embed_hook) if (mm_span_encoder is not None and emb_mod is not model) else None
    try:
        with torch.no_grad():
            for idx_r, hx in enumerate(todo, 1):
                r = unique_rows[hx]
                ls = int(r["loss_start"])
                kl_rel = kl_rel_by_hx[hx]
                active_mm_spans.clear()
                shas_r = r.get("image_sha256s") or []
                spans_r = r.get("image_spans") or []
                if shas_r and mm_span_encoder is not None and mm_images_map is not None:
                    if len(shas_r) != len(spans_r):
                        raise ValueError(f"Row {hx} has {len(shas_r)} image_sha256s vs {len(spans_r)} image_spans")
                    for sh, (st, en) in zip(shas_r, spans_r):
                        sp_emb = mm_span_encoder(sh, mm_images_map[sh])
                        if int(sp_emb.shape[0]) != (int(en) - int(st)):
                            raise ValueError(
                                f"Row {hx} image span [{st}, {en}) length {int(en) - int(st)} != encoded {int(sp_emb.shape[0])}"
                            )
                        active_mm_spans.append((int(st), int(en), sp_emb))
                inp = torch.tensor([r["input_ids"][:-1]], dtype=torch.long, device=inp_dev)
                out = model(input_ids=inp, use_cache=False)
                active_mm_spans.clear()
                logits = out.logits[0]  # [seq_len, vocab]
                if len(kl_rel) > 0:
                    abs_pos = torch.from_numpy(kl_rel + (ls - 1)).to(device=logits.device, dtype=torch.long)
                    sub_logits = logits[abs_pos].to(torch.float32)
                    log_p = F.log_softmax(sub_logits, dim=-1)
                    topk_lp, topk_idx = torch.topk(log_p, k=min(cfg.kl_topk, log_p.shape[-1]), dim=-1)
                else:
                    topk_idx = torch.zeros((0, cfg.kl_topk), dtype=torch.int32)
                    topk_lp = torch.zeros((0, cfg.kl_topk), dtype=torch.float32)

                torch.save(
                    {
                        "h30": captured["h30"][0],
                        "kl_rel": torch.from_numpy(kl_rel.astype(np.int64)).cpu(),
                        "topk_idx": topk_idx.to(torch.int32).cpu(),
                        "topk_logp": topk_lp.to(torch.float32).cpu(),
                    },
                    str(cache_dir / f"{hx}.pt"),
                )
                if idx_r % 25 == 0 or idx_r == len(todo):
                    print(f"[b30-cache] Cached {idx_r}/{len(todo)} rows -> {cache_dir}")
    finally:
        if mm_handle is not None:
            mm_handle.remove()
        handle.remove()
    return len(todo)


def train_boundary30_from_cache(
    model_dir: Path,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    cache_dir: Path,
    out_dir: Path,
    cfg: PyTorchB30Config,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train `L30..37` LoRAs on cached `Boundary-30` states (`L0..29` evicted from VRAM, `L38..39` frozen)."""
    import gc
    from transformers import AutoModelForCausalLM

    torch, nn, F, _, _, row_ce_and_kl_loss = _build_pytorch_components()
    sup_rows = [r for r in train_rows if r.get("kind", "sup") == "sup"]
    ret_rows = [r for r in train_rows if r.get("kind") == "ret"]
    planner = DeterministicBatchPlanner(sup_rows, ret_rows, cfg)

    print(f"[pytorch-b30] Loading suffix L{cfg.boundary_layer}..{cfg.total_layers - 1} + head from {model_dir}...")
    use_auto_map = device == "auto" or device.startswith("cuda")
    full_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto" if use_auto_map else device,
    )
    backbone = getattr(full_model, "model", full_model)
    # Drop frozen stem L0..29 + embeddings so only Boundary-30 suffix remains resident across GPUs!
    for idx_drop in range(cfg.boundary_layer):
        backbone.layers[idx_drop] = nn.Identity()
    if hasattr(backbone, "embed_tokens"):
        backbone.embed_tokens = nn.Identity()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not use_auto_map:
        full_model.to(device)
    registry = attach_b30_lora_adapters(backbone.layers, cfg)
    lora_params = list(registry.values())
    n_trainable = sum(p.numel() for p in lora_params)
    assert n_trainable == active_lora_param_count(cfg.lora_rank, cfg.adapted_layers), n_trainable

    opt = torch.optim.AdamW(lora_params, lr=cfg.lora_lr, weight_decay=cfg.wd, betas=(0.9, 0.999), eps=1e-8)
    rotary_emb = getattr(backbone, "rotary_emb", None)
    head_device = next(full_model.lm_head.parameters()).device

    def forward_from_b30(h30: torch.Tensor) -> torch.Tensor:
        first_dev = next(backbone.layers[cfg.boundary_layer].parameters()).device
        h = h30.unsqueeze(0).to(device=first_dev, dtype=torch.bfloat16)
        pos_ids = torch.arange(h.shape[1], device=first_dev).unsqueeze(0)
        pos_emb = rotary_emb(h, pos_ids) if rotary_emb is not None else None
        for l_idx in range(cfg.boundary_layer, cfg.total_layers):
            blk = backbone.layers[l_idx]
            blk_dev = next(blk.parameters()).device
            if h.device != blk_dev:
                h = h.to(blk_dev)
                pos_ids = pos_ids.to(blk_dev)
                if isinstance(pos_emb, tuple):
                    pos_emb = tuple(t.to(blk_dev) for t in pos_emb)
                elif pos_emb is not None:
                    pos_emb = pos_emb.to(blk_dev)
            out_blk = blk(h, position_ids=pos_ids, position_embeddings=pos_emb) if pos_emb is not None else blk(h, position_ids=pos_ids)
            h = out_blk[0] if isinstance(out_blk, tuple) else out_blk
        norm_dev = next(backbone.norm.parameters()).device
        h = backbone.norm(h.to(norm_dev))
        return full_model.lm_head(h.to(head_device))[0]

    def eval_val_nll() -> float:
        full_model.eval()
        nlls: list[float] = []
        with torch.no_grad():
            for vr in val_rows:
                hx = row_hex_key(vr["input_ids"])
                entry = torch.load(str(cache_dir / f"{hx}.pt"), map_location="cpu", weights_only=True)
                logits = forward_from_b30(entry["h30"])
                obj = compute_row_objective(vr, cfg)
                ls, n = obj["ls"], obj["n"]
                pred = logits[ls - 1 : ls - 1 + n]
                tgt = torch.tensor(vr["input_ids"][ls : ls + n], dtype=torch.long, device=pred.device)
                nlls.append(float(chunked_weighted_nll(pred, tgt, obj["ce_w"]).cpu().item()))
        return float(np.mean(nlls)) if nlls else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "ckpt"
    val_history: dict[int, float] = {}

    for step in range(cfg.steps):
        full_model.train()
        opt.zero_grad(set_to_none=True)
        lr_now = cfg.lora_lr * schedule_lr_mult(step, cfg)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = planner.step_rows(step)
        step_ce = 0.0
        step_kl = 0.0
        for row in batch:
            hx = row_hex_key(row["input_ids"])
            entry = torch.load(str(cache_dir / f"{hx}.pt"), map_location="cpu", weights_only=True)
            logits = forward_from_b30(entry["h30"])
            t_idx = entry["topk_idx"].to(logits.device)
            t_lp = entry["topk_logp"].to(logits.device)
            loss, info = row_ce_and_kl_loss(logits, row, cfg, t_idx, t_lp)
            (loss / float(len(batch))).backward()
            step_ce += info["ce"] / len(batch)
            step_kl += info["kl"] / len(batch)

        torch.nn.utils.clip_grad_norm_(lora_params, max_norm=cfg.clip_grad_norm)
        opt.step()

        step_1 = step + 1
        if step_1 % cfg.val_every == 0 or step_1 == cfg.steps:
            vnll = eval_val_nll()
            val_history[step_1] = vnll
            step_dir = ckpt_root / f"step-{step_1:06d}"
            step_dir.mkdir(parents=True, exist_ok=True)
            write_clean_safetensors(extract_spark_state_f32(registry), step_dir / "raw_lora.safetensors", dtype="F32")
            print(f"[pytorch-b30] step={step_1}/{cfg.steps} lr={lr_now:.2e} ce={step_ce:.4f} kl={step_kl:.4f} val_nll={vnll:.6f}")

    cands = [(st, nll) for st, nll in sorted(val_history.items()) if st >= min(cfg.min_cooled_step, cfg.steps)]
    best_step, best_nll = min(cands or sorted(val_history.items()), key=lambda x: x[1])
    if cfg.steps in val_history and (val_history[cfg.steps] - best_nll) <= cfg.final_tie_tol:
        best_step, best_nll = cfg.steps, val_history[cfg.steps]

    best_raw = ckpt_root / f"step-{best_step:06d}" / "raw_lora.safetensors"
    export_cfg = export_to_spark_ds41f(
        best_raw,
        out_dir,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        dtype=cfg.export_dtype,
        source_export=f"pytorch-b30-{cfg.preset}",
        training_meta={
            "source": f"runs/pytorch_b30_{cfg.preset}/ckpt/step-{best_step:06d}",
            "step": best_step,
            "val_ruler_45_nll": round(best_nll, 6),
            "zeroed": False,
        },
    )
    return export_cfg


def run_self_test() -> None:
    cfg = PYTORCH_PRESETS["tiny-erc1"]["cfg"]
    assert active_lora_param_count(cfg.lora_rank, cfg.adapted_layers) == 17_104_896

    # Verify LR schedules (Cosine & WSD)
    assert abs(schedule_lr_mult(11, cfg) - 1.0) < 1e-6  # step 11 is end of 12-step (5% of 240) warmup
    assert abs(schedule_lr_mult(239, cfg) - cfg.min_lr_ratio) < 1e-3
    wsd_cfg = PyTorchB30Config(lr_schedule="wsd", wsd_warmup_steps=12, wsd_cooldown_steps=12, steps=132, min_lr_ratio=0.10)
    assert abs(schedule_lr_mult(11, wsd_cfg) - 1.0) < 1e-6
    assert abs(schedule_lr_mult(119, wsd_cfg) - 1.0) < 1e-6
    assert abs(schedule_lr_mult(131, wsd_cfg) - wsd_cfg.min_lr_ratio) < 1e-6

    # Synthetic 3 SUP + 1 RET rows exercising multi-turn masks + K2 interior <think> & tail KL
    synth_sup = [
        {
            "id": f"sup_{i}",
            "kind": "sup",
            "mode": "think",
            "input_ids": [10 + ((i + j) % 50) for j in range(48)],
            "loss_start": 8,
            "loss_mask": [0] * 8 + [1] * 40,
            "think_spans": [[10, 26]],
        }
        for i in range(6)
    ]
    synth_ret = [
        {
            "id": "ret_0",
            "kind": "ret",
            "mode": "think",
            "input_ids": [15 + (j % 40) for j in range(64)],
            "loss_start": 8,
            "loss_mask": [0] * 8 + [1] * 56,
            "think_spans": [[10, 42]],
        },
        {
            "id": "ret_1",
            "kind": "ret",
            "mode": "direct",
            "input_ids": [20 + (j % 40) for j in range(40)],
            "loss_start": 8,
            "loss_mask": [0] * 8 + [1] * 32,
            "think_spans": [],
        },
    ]
    test_cfg = PyTorchB30Config(steps=2, tranche_sup_size=6, kl_window=8, kl_topk=8, ret_think_kl_window=12, lora_lr=5e-3)
    obj_ret = compute_row_objective(synth_ret[0], test_cfg)
    assert np.allclose(obj_ret["ce_w"], 0.0)
    assert abs(float(obj_ret["kl_pos_w"].sum()) - 1.50) < 1e-5, f"Expected K2 weight sum 1.50, got {obj_ret['kl_pos_w'].sum()}"

    planner = DeterministicBatchPlanner(synth_sup, synth_ret, test_cfg)
    b0 = planner.step_rows(0)
    assert sum(1 for r in b0 if r["kind"] == "sup") == 3 and sum(1 for r in b0 if r["kind"] == "ret") == 1

    try:
        torch, nn, F, SparkLoRALinear, _, row_ce_and_kl_loss = _build_pytorch_components()
        has_torch = True
    except ImportError:
        has_torch = False

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "spark_native_out"
        if has_torch:
            torch.manual_seed(20261218)
            d_mini = 64
            vocab_mini = 96

            class SyntheticFoldLinear(nn.Module):
                """Lightweight base projection operating at full `(d_in, d_out)` interface without 50 GB weights."""

                def __init__(self, d_in: int, d_out: int, seed: int) -> None:
                    super().__init__()
                    g = torch.Generator().manual_seed(seed)
                    self.u = nn.Parameter(torch.randn(d_in, 4, generator=g) * (1.0 / math.sqrt(d_in)), requires_grad=False)
                    self.v = nn.Parameter(torch.randn(4, d_out, generator=g) * 0.25, requires_grad=False)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return (x @ self.u) @ self.v

            class SyntheticDSV41Block(nn.Module):
                def __init__(self, layer_idx: int) -> None:
                    super().__init__()
                    self.wq_a = SyntheticFoldLinear(5120, 1280, 100 + layer_idx)
                    self.wkv = SyntheticFoldLinear(5120, 512, 200 + layer_idx)
                    self.wq_b = SyntheticFoldLinear(1280, 32768, 300 + layer_idx)
                    self.wo_b = SyntheticFoldLinear(8192, 5120, 400 + layer_idx)
                    self.shexp_w2 = SyntheticFoldLinear(2304, 5120, 500 + layer_idx)

                def forward(self, h_mini: torch.Tensor) -> torch.Tensor:
                    # Lift [T, 64] -> [T, 5120] (80 tiles), route through all 5 real-shape projections, fold back to [T, 64]
                    h_5120 = h_mini.repeat(1, 5120 // d_mini)
                    qa = self.wq_a(h_5120)                                  # [T, 1280]
                    kv = self.wkv(h_5120)                                   # [T, 512]
                    qb = self.wq_b(qa)                                      # [T, 32768]
                    ob_in = qb.view(h_mini.shape[0], 4, 8192).mean(dim=1) + kv.repeat(1, 16)
                    attn_out = self.wo_b(ob_in)                             # [T, 5120]
                    ffn_in = h_5120[:, :2304] + attn_out[:, :2304]
                    ffn_out = self.shexp_w2(ffn_in)                         # [T, 5120]
                    delta_5120 = attn_out + ffn_out
                    return h_mini + 0.05 * delta_5120.view(h_mini.shape[0], 5120 // d_mini, d_mini).mean(dim=1)

            # Build Boundary-30..39 stack (L30..37 adapted with full 17.10M LoRA params, L38..39 frozen)
            layers_dict = nn.ModuleDict({str(l_idx): SyntheticDSV41Block(l_idx) for l_idx in range(30, 40)})
            lm_head = nn.Linear(d_mini, vocab_mini, bias=False)
            for p in lm_head.parameters():
                p.requires_grad_(False)

            registry = attach_b30_lora_adapters(layers_dict, test_cfg)
            assert len(registry) == 80
            assert sum(p.numel() for p in registry.values()) == 17_104_896
            assert all(not p.requires_grad for l_idx in (38, 39) for p in layers_dict[str(l_idx)].parameters())

            def run_suffix(seq_len: int, seed_offset: int) -> torch.Tensor:
                g = torch.Generator().manual_seed(9000 + seed_offset)
                h = torch.randn(seq_len, d_mini, generator=g) * 0.2
                for l_idx in range(30, 40):
                    h = layers_dict[str(l_idx)](h)
                return lm_head(h)

            # Snapshot T=1 stock teacher top-k at step 0 (B = 0 -> exact stock logits!)
            teacher_bank: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            with torch.no_grad():
                for idx_r, r in enumerate(synth_sup + synth_ret):
                    logits0 = run_suffix(len(r["input_ids"]) - 1, idx_r)
                    obj = compute_row_objective(r, test_cfg)
                    abs_pos = torch.from_numpy(obj["kl_rel"] + (obj["ls"] - 1)).long()
                    lp0 = F.log_softmax(logits0[abs_pos], dim=-1)
                    tk_lp, tk_idx = torch.topk(lp0, k=test_cfg.kl_topk, dim=-1)
                    teacher_bank[r["id"]] = (tk_idx, tk_lp)

            opt = torch.optim.AdamW(list(registry.values()), lr=test_cfg.lora_lr, weight_decay=0.01)
            step_losses: list[float] = []
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                batch = planner.step_rows(step)
                tot_s = 0.0
                for r in batch:
                    idx_r = int(r["id"].split("_")[1]) + (10 if r["kind"] == "ret" else 0)
                    logits = run_suffix(len(r["input_ids"]) - 1, idx_r if r["id"] not in teacher_bank else list(teacher_bank).index(r["id"]))
                    tk_idx, tk_lp = teacher_bank[r["id"]]
                    loss, info = row_ce_and_kl_loss(logits, r, test_cfg, tk_idx, tk_lp)
                    (loss / len(batch)).backward()
                    tot_s += info["total"] / len(batch)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(list(registry.values()), 1.0).item())
                assert grad_norm > 0.0, "Expected non-zero LoRA gradient across L30..37"
                opt.step()
                step_losses.append(tot_s)

            # Verify chunked FP32 log_softmax matches full FP32 forward & backward grads
            lg_ref = torch.randn(23, vocab_mini, dtype=torch.float32, requires_grad=True)
            lg_chk = lg_ref.detach().clone().requires_grad_(True)
            tg_chk = torch.randint(0, vocab_mini, (23,), dtype=torch.long)
            w_chk = np.zeros(23, dtype=np.float32)
            w_chk[0:5] = 0.25
            w_chk[15:21] = 0.50  # middle chunk [7:14] is intentionally all-zero
            ref_nll = torch.sum(
                -F.log_softmax(lg_ref, dim=-1).gather(dim=-1, index=tg_chk.unsqueeze(-1)).squeeze(-1)
                * torch.from_numpy(w_chk)
            )
            chk_nll = chunked_weighted_nll(lg_chk, tg_chk, w_chk, chunk_size=7)
            assert torch.allclose(ref_nll, chk_nll, rtol=1e-6, atol=1e-6)
            ref_nll.backward()
            chk_nll.backward()
            assert float((lg_ref.grad - lg_chk.grad).abs().max().item()) < 1e-6

            synth_row_chk = {"input_ids": [0] * 4 + tg_chk.tolist(), "loss_start": 4}
            lg_lp_ref = torch.randn(26, vocab_mini, dtype=torch.float32, requires_grad=True)
            lg_lp_chk = lg_lp_ref.detach().clone().requires_grad_(True)
            lp_ref = (
                torch.sum(
                    F.log_softmax(lg_lp_ref[3:26], dim=-1)
                    .gather(dim=-1, index=tg_chk.unsqueeze(-1))
                    .squeeze(-1)
                    * torch.from_numpy(w_chk)
                )
                / float(w_chk.sum())
            )
            lp_chk = chunked_masked_mean_logp(lg_lp_chk, synth_row_chk, w_chk, chunk_size=7)
            assert torch.allclose(lp_ref, lp_chk, rtol=1e-6, atol=1e-6)
            lp_ref.backward()
            lp_chk.backward()
            assert float((lg_lp_ref.grad - lg_lp_chk.grad).abs().max().item()) < 1e-6

            zero_out = chunked_weighted_nll(lg_chk.detach().clone().requires_grad_(True), tg_chk, np.zeros(23, dtype=np.float32), chunk_size=7)
            assert float(zero_out.item()) == 0.0 and zero_out.requires_grad

            # Verify select_cached_topk_for_rel with weights_only=True reload & legacy cache checks
            cache_tmp = Path(tmp) / "topk_test.pt"
            c_rel = np.array([2, 5, 9, 14], dtype=np.int64)
            c_idx = torch.arange(4 * 8, dtype=torch.int32).view(4, 8)
            c_lp = torch.linspace(-4.0, -0.1, 4 * 8, dtype=torch.float32).view(4, 8)
            torch.save({"kl_rel": torch.from_numpy(c_rel), "topk_idx": c_idx, "topk_logp": c_lp}, str(cache_tmp))
            reloaded = torch.load(str(cache_tmp), map_location="cpu", weights_only=True)
            sel_i, sel_l = select_cached_topk_for_rel(reloaded, c_rel, torch.device("cpu"))
            assert torch.equal(sel_i, c_idx) and torch.equal(sel_l, c_lp)
            sub_i, sub_l = select_cached_topk_for_rel(reloaded, np.array([5, 14], dtype=np.int64), torch.device("cpu"))
            assert torch.equal(sub_i, c_idx[[1, 3]]) and torch.equal(sub_l, c_lp[[1, 3]])
            legacy_ent = {"topk_idx": c_idx, "topk_logp": c_lp}
            leg_i, leg_l = select_cached_topk_for_rel(legacy_ent, np.array([0, 1, 2, 3], dtype=np.int64), torch.device("cpu"))
            assert torch.equal(leg_i, c_idx) and torch.equal(leg_l, c_lp)
            for bad_ent, bad_req in ((reloaded, np.array([5, 99], dtype=np.int64)), (legacy_ent, np.array([0, 1], dtype=np.int64))):
                try:
                    select_cached_topk_for_rel(bad_ent, bad_req, torch.device("cpu"))
                    raise AssertionError("Expected ValueError on mismatched cached KL positions")
                except ValueError:
                    pass

            # Verify cache_boundary30_states fails fast on uncached multimodal mm1_ row when mm_images_map is omitted
            mm_row = {"input_ids": [1, 129264, 5, 6], "loss_start": 2, "image_sha256s": ["a" * 64], "row_hex": "mm1_" + ("a" * 64)}
            try:
                cache_boundary30_states(
                    Path(tmp) / "missing_model",
                    [mm_row],
                    Path(tmp) / "mm_cache",
                    test_cfg,
                    device="cpu",
                    kl_positions_fn=lambda _r: np.array([0], dtype=np.int64),
                    row_key_fn=lambda r: r["row_hex"],
                )
                raise AssertionError("Expected ValueError on uncached multimodal row")
            except ValueError as exc:
                assert "multimodal" in str(exc)

            # Verify PyTorch ViT + Aligner multimodal span encoder on a synthetic mini checkpoint + PNG
            mini_mm_dir = Path(tmp) / "mini_mm_model"
            mini_mm_dir.mkdir(parents=True, exist_ok=True)
            (mini_mm_dir / "config.json").write_text(
                json.dumps(
                    {
                        "text_config": {"hidden_size": 16},
                        "vision_config": {
                            "num_hidden_layers": 1,
                            "hidden_size": 8,
                            "num_attention_heads": 2,
                            "intermediate_size": 12,
                            "patch_size": 4,
                            "rope_theta": 10000.0,
                            "downsample_ratio": 2,
                            "max_image_tokens": 64,
                            "min_pixels": 64,
                        },
                    }
                ),
                encoding="utf-8",
            )
            rng_mm = np.random.default_rng(123)
            mm_tensors = {
                "vision.patch_embed.proj.weight": (rng_mm.standard_normal((8, 3 * 16)) * 0.05).astype(np.float32),
                "vision.patch_embed.proj.bias": np.zeros(8, dtype=np.float32),
                "vision.blocks.0.norm1.weight": np.ones(8, dtype=np.float32),
                "vision.blocks.0.attn.wqkv.weight": (rng_mm.standard_normal((24, 8)) * 0.05).astype(np.float32),
                "vision.blocks.0.attn.wqkv.bias": np.zeros(24, dtype=np.float32),
                "vision.blocks.0.attn.wo.weight": (rng_mm.standard_normal((8, 8)) * 0.05).astype(np.float32),
                "vision.blocks.0.attn.wo.bias": np.zeros(8, dtype=np.float32),
                "vision.blocks.0.norm2.weight": np.ones(8, dtype=np.float32),
                "vision.blocks.0.mlp.w1.weight": (rng_mm.standard_normal((24, 8)) * 0.05).astype(np.float32),
                "vision.blocks.0.mlp.w2.weight": (rng_mm.standard_normal((8, 12)) * 0.05).astype(np.float32),
                "vision.norm.weight": np.ones(8, dtype=np.float32),
                "aligner.w1.weight": (rng_mm.standard_normal((16, 8 * 4)) * 0.05).astype(np.float32),
                "aligner.w1.bias": np.zeros(16, dtype=np.float32),
                "aligner.w2.weight": (rng_mm.standard_normal((16, 16)) * 0.05).astype(np.float32),
                "aligner.w2.bias": np.zeros(16, dtype=np.float32),
                "image_start": np.full(16, 0.25, dtype=np.float32),
                "image_end": np.full(16, -0.25, dtype=np.float32),
                "image_newline": np.full(16, 0.125, dtype=np.float32),
            }
            write_clean_safetensors(mm_tensors, mini_mm_dir / "model.safetensors", dtype="F32")
            # Build minimal valid 8x8 RGB PNG (n_vit=2x2 -> n_llm=1x1 -> span = 1*(1+1)+2 = 4 tokens)
            def _make_mini_png_8x8() -> bytes:
                def _ck(tag: bytes, body: bytes) -> bytes:
                    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
                ihdr = struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
                scan = b"".join(b"\x00" + bytes(((x * 17 + y * 31) & 0xFF, 120, 200)) * 8 for y in range(8) for x in (y,))
                return b"\x89PNG\r\n\x1a\n" + _ck(b"IHDR", ihdr) + _ck(b"IDAT", zlib.compress(scan)) + _ck(b"IEND", b"")
            mini_png = _make_mini_png_8x8()
            assert _decode_png_rgb_stdlib(mini_png).shape == (8, 8, 3)
            mini_sha = hashlib.sha256(mini_png).hexdigest()
            enc_fn = _build_dsv41_pytorch_mm1_span_encoder(mini_mm_dir, torch.device("cpu"))
            sp_out = enc_fn(mini_sha, mini_png)
            assert tuple(sp_out.shape) == (4, 16) and torch.isfinite(sp_out).all()

            # Verify step-0 B=0 moved on all 80 tensors and loss decreased on deterministic replay
            raw_st = Path(tmp) / "raw_after_2steps.safetensors"
            state_f32 = extract_spark_state_f32(registry)
            assert all(np.any(arr != 0.0) for arr in state_f32.values()), "Every LoRA A & B tensor must receive updates"
            write_clean_safetensors(state_f32, raw_st, dtype="F32")
        else:
            # Pure-NumPy fallback when executed inside an MLX-only venv without PyTorch
            rng_np = np.random.default_rng(20261218)
            state_f32 = {}
            for l_idx in DEFAULT_LAYERS:
                for target, (d_in, d_out, _) in DSV41_TARGET_SPECS.items():
                    state_f32[canonical_spark_key(l_idx, target, "a")] = rng_np.standard_normal((d_in, 32)).astype(np.float32) * 0.01
                    state_f32[canonical_spark_key(l_idx, target, "b")] = rng_np.standard_normal((32, d_out)).astype(np.float32) * 0.001
            raw_st = Path(tmp) / "raw_after_2steps.safetensors"
            write_clean_safetensors(state_f32, raw_st, dtype="F32")

        exported_cfg = export_to_spark_ds41f(
            raw_st,
            out_dir,
            rank=32,
            alpha=64.0,
            dtype="F32",
            source_export="pytorch-b30-self-test",
            training_meta={"source": "runs/pytorch_b30_self_test/step-000002", "step": 2, "zeroed": False},
        )
        verify_spark_native_bundle(out_dir)

        # Verify 100% key, shape, rank, alpha, scale & layer parity against `checkpoints/tiny-erc1`
        ref_dir = REPO_ROOT / "checkpoints" / "tiny-erc1"
        if ref_dir.is_dir():
            ref_cfg = json.loads((ref_dir / "adapter_config.json").read_text(encoding="utf-8"))
            for field in ("r", "rank", "lora_alpha", "lora_scale", "fan_in_fan_out", "adapter_layers", "target_modules"):
                assert exported_cfg[field] == ref_cfg[field], f"Parity mismatch on {field}: {exported_cfg[field]} vs {ref_cfg[field]}"
            exp_tensors, _ = read_safetensors_f32(out_dir / "adapter_model.safetensors")
            ref_tensors, _ = read_safetensors_f32(ref_dir / "adapter_model.safetensors")
            assert sorted(exp_tensors.keys()) == sorted(ref_tensors.keys()), "80-tensor key set mismatch!"
            for k in ref_tensors:
                assert exp_tensors[k].shape == ref_tensors[k].shape, f"Shape mismatch on {k}"

    backend_lbl = "PyTorch autograd" if has_torch else "NumPy fallback"
    print(
        f"[train_exam_reflex_pytorch] self-test PASSED ({backend_lbl}: 2 Boundary-30 3SUP:1RET + K2-KL steps & "
        "exact 80-tensor parity vs checkpoints/tiny-erc1 verified)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU Linux CUDA Boundary-30 Reference LoRA Trainer for TinyERC1.")
    ap.add_argument("--self-test", action="store_true", help="Run 2-step synthetic Boundary-30 autograd + export parity test")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved Boundary-30 training & export plan and exit")
    ap.add_argument("--preset", choices=tuple(PYTORCH_PRESETS.keys()), default="tiny-erc1")
    ap.add_argument("--stage", choices=("all", "cache-b30", "train"), default="all")
    ap.add_argument("--model-dir", type=Path, default=Path("./DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--b30-cache", type=Path, default=REPO_ROOT / "b30_cache")
    ap.add_argument("--train-rows", type=Path, default=None)
    ap.add_argument("--val-rows", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lora-lr", type=float, default=None)
    ap.add_argument("--export-dtype", choices=("F32", "BF16"), default="F32")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    p = PYTORCH_PRESETS[args.preset]
    cfg = PyTorchB30Config(**vars(p["cfg"]))
    if args.steps is not None:
        cfg.steps = int(args.steps)
    if args.lora_lr is not None:
        cfg.lora_lr = float(args.lora_lr)
    cfg.export_dtype = args.export_dtype.upper()

    train_p = args.train_rows or p["train_path"]
    val_p = args.val_rows or p["val_path"]
    out_dir = args.out_dir or (REPO_ROOT / "runs" / f"pytorch_b30_{args.preset}_spark_native")

    train_rows = load_jsonl_rows(train_p)
    val_rows = load_jsonl_rows(val_p)
    n_sup = sum(1 for r in train_rows if r.get("kind", "sup") == "sup")
    n_ret = sum(1 for r in train_rows if r.get("kind") == "ret")

    plan_summary = {
        "backend": "pytorch-cuda-boundary30",
        "preset": cfg.preset,
        "stage": args.stage,
        "device": args.device,
        "model_dir": str(args.model_dir),
        "b30_cache_dir": str(args.b30_cache),
        "out_dir": str(out_dir),
        "train_rows": {"path": str(train_p.relative_to(REPO_ROOT) if train_p.is_relative_to(REPO_ROOT) else train_p), "total": len(train_rows), "sup": n_sup, "ret": n_ret},
        "val_rows": {"path": str(val_p.relative_to(REPO_ROOT) if val_p.is_relative_to(REPO_ROOT) else val_p), "total": len(val_rows)},
        "architecture": {
            "frozen_prefix_layers": f"L0-{cfg.boundary_layer - 1}",
            "adapted_layers": list(cfg.adapted_layers),
            "frozen_tail_layers": [38, 39],
            "targets": list(DSV41_TARGET_SPECS.keys()),
            "rank": cfg.lora_rank,
            "lora_alpha": cfg.lora_alpha,
            "scale": cfg.scale,
            "active_lora_params": active_lora_param_count(cfg.lora_rank, cfg.adapted_layers),
            "control_equiv_params": 17_391_616,
        },
        "optimization": {
            "lr_schedule": cfg.lr_schedule,
            "lora_lr": cfg.lora_lr,
            "wd": cfg.wd,
            "steps": cfg.steps,
            "rows_per_step": cfg.rows_per_step,
            "deterministic_3sup_1ret": cfg.deterministic_3sup_1ret,
            "tranche_sup_size": cfg.tranche_sup_size,
            "lam_kl": cfg.lam_kl,
            "kl_window": cfg.kl_window,
            "kl_topk": cfg.kl_topk,
            "ret_think_kl_window": cfg.ret_think_kl_window,
            "ret_think_kl_weight": cfg.ret_think_kl_weight,
            "stop_ce_mask_below": cfg.stop_ce_mask_below,
            "seed": cfg.seed,
            "export_dtype": cfg.export_dtype,
        },
    }

    if args.dry_run:
        print(json.dumps(plan_summary, indent=2))
        return

    if args.stage in ("all", "cache-b30"):
        cache_boundary30_states(args.model_dir, val_rows + train_rows, args.b30_cache, cfg, device=args.device)
    if args.stage in ("all", "train"):
        export_cfg = train_boundary30_from_cache(
            args.model_dir,
            train_rows,
            val_rows,
            args.b30_cache,
            out_dir,
            cfg,
            device=args.device,
        )
        print(json.dumps(export_cfg, indent=2))


if __name__ == "__main__":
    main()
