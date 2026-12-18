#!/usr/bin/env python3
"""Optimal Trace-Length Database & Empirical PASS-vs-FAIL Regime Selector (MIT).

Given M=24 independent Pure-Stock rollouts (`effort=75` / `reasoning_effort="high"`,
`temperature=1.0`, `drop_thinking=False`) on the same mechanically verified task Q,
this module records `<think>` lengths for BOTH passing and failing attempts, computes
4 accuracy-by-length quartiles (`Q1_shortest .. Q4_longest`), estimates the task's
Safe Reasoning Floor `L_floor(Q)`, and classifies Q into one of three regimes:

  1. `mastered_pure_reflex` (`24/24` pass, `0` failures):
     Accuracy is 100% even in `Q1_shortest`. The right tail is redundant
     over-verification second-guessing -> select `#1` shortest (`0th` percentile),
     requiring `max/selected >= 1.75x` and `>= 150` tokens (or `>= 40%`) saved vs median.

  2. `overthinking_spiral` (`10..23/24` pass, `fail_median > pass_median`,
     `Q1_acc >= 80%`, and `Q1_acc >= max(Q3_acc, Q4_acc)`):
     Short reasoning succeeds reliably while failures concentrate in long
     self-doubt spirals -> select the short reliable end (`5th..12th` percentile).

  3. `underthinking_floor` (`10..23/24` pass, `fail_median <= pass_median` or
     `Q1_acc < 80%`):
     Rushed reasoning misses invariants or edge cases (`FAIL < PASS`). Compressing
     below `L_floor(Q)` causes accuracy collapse -> select ABOVE `L_floor(Q)` inside
     the lowest-length peak-accuracy window (`35th..60th` percentile of passes,
     capped below top-18% runaway outliers), teaching the adapter to deliberate
     longer where difficulty demands it while still pruning runaway tail spirals.

Includes:
  - Sequential Beta-Binomial futility early-quit (`0/4`, `<=1/7`, `<=2/10`,
    `<=3/13`, `<=5/16`) and dynamic `70% / 30%` mastered-vs-struggle bucket cap
    tightening (`min_passes: 10 -> 22`, cancelling immediately on the 3rd failure
    once a bucket's 30% struggle quota fills).
  - Early flat-variance bailout on trivial flat tasks (`6/6 < 1.25x`, `>=11/12 < 1.40x`).
  - Zero-dependency CLI (`--analyze <db.jsonl>` and `--self-test`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
from typing import Any

MIN_ADAPTIVE_PASSES = 10
MASTERED_STRATUM_MIN_PASSES = 22


def compute_length_quartiles_and_floor(
    pass_toks: list[int],
    fail_toks: list[int],
) -> tuple[list[dict[str, Any]], int, str]:
    """Build 4 empirical accuracy-by-`<think>`-length quartiles (`Q1_shortest .. Q4_longest`),
    estimate the empirical Safe Reasoning Floor `L_floor(Q)`, and classify task Q into
    `mastered_pure_reflex`, `overthinking_spiral`, or `underthinking_floor`."""
    pts: list[tuple[int, int]] = [(int(t), 1) for t in pass_toks] + [
        (int(t), 0) for t in fail_toks if int(t) > 0
    ]
    pts.sort(key=lambda x: (x[0], -x[1]))
    n_tot = len(pts)
    if not pass_toks:
        return [], 0, "unsolved"

    q_names = ["Q1_shortest", "Q2_lower_mid", "Q3_upper_mid", "Q4_longest"]
    quartiles: list[dict[str, Any]] = []
    if n_tot >= 4:
        for qi in range(4):
            lo = (qi * n_tot) // 4
            hi = ((qi + 1) * n_tot) // 4
            sl = pts[lo:hi]
            if not sl:
                continue
            toks_q = [x[0] for x in sl]
            p_q = sum(x[1] for x in sl)
            quartiles.append(
                {
                    "quartile": q_names[qi],
                    "n": len(sl),
                    "passes": p_q,
                    "acc": round(float(p_q) / float(len(sl)), 4),
                    "min_tok": min(toks_q),
                    "med_tok": int(round(float(statistics.median(toks_q)))),
                    "max_tok": max(toks_q),
                }
            )

    valid_fails = [int(t) for t in fail_toks if int(t) > 0]
    if not valid_fails:
        return quartiles, min(int(t) for t in pass_toks), "mastered_pure_reflex"

    pass_med = float(statistics.median(pass_toks))
    fail_med = float(statistics.median(valid_fails))
    q1_acc = float(quartiles[0]["acc"]) if quartiles else 0.0
    q34_acc = (
        max(float(quartiles[-2]["acc"]), float(quartiles[-1]["acc"]))
        if len(quartiles) >= 4
        else 1.0
    )

    if fail_med > pass_med and q1_acc >= 0.80 and q1_acc >= q34_acc:
        return quartiles, min(int(t) for t in pass_toks), "overthinking_spiral"

    # `underthinking_floor`: sliding window of w=6 sorted attempts locates lowest-length peak-accuracy zone
    w = min(6, max(3, n_tot // 4))
    best_acc = -1.0
    win_records: list[tuple[float, int]] = []
    for s in range(0, max(1, n_tot - w + 1)):
        win = pts[s : s + w]
        w_passes = [x[0] for x in win if x[1] == 1]
        if not w_passes:
            continue
        w_acc = float(len(w_passes)) / float(len(win))
        best_acc = max(best_acc, w_acc)
        win_records.append((w_acc, min(w_passes)))

    thresh_acc = max(0.66, best_acc - 0.17)
    safe_floor = next(
        (m_tok for w_acc, m_tok in win_records if w_acc >= thresh_acc),
        int(round(pass_med)),
    )
    return quartiles, int(safe_floor), "underthinking_floor"


def min_passes_for_bucket_quota(
    struggle_kept: int,
    bucket_quota: int,
    max_struggle_frac: float = 0.30,
) -> int:
    """Dynamic 70/30 bucket stratum cap: allow `<22/24` struggle tasks until they reach
    30% of `(bucket, split)` quota, then tighten `min_passes` from 10 to 22 so the 3rd
    failure cancels in-flight rollouts immediately."""
    struggle_cap = max(1, math.ceil(max_struggle_frac * float(max(1, bucket_quota))))
    return MASTERED_STRATUM_MIN_PASSES if struggle_kept >= struggle_cap else MIN_ADAPTIVE_PASSES


def check_sequential_futility_gate(
    n_done: int,
    k_pass: int,
    target_total: int = 24,
    min_passes: int = MIN_ADAPTIVE_PASSES,
) -> tuple[bool, str]:
    """Sequential Beta-Binomial futility & impossibility stopping rule."""
    if target_total < 24:
        return True, "ok"
    k_fail = max(0, n_done - k_pass)
    if (target_total - k_fail) < min_passes:
        return (
            False,
            f"quit_impossible_below_{min_passes}of{target_total}(pass={k_pass}/{n_done},fail={k_fail})",
        )
    if min_passes <= 12:
        if n_done >= 4 and k_pass == 0:
            return False, f"quit_futility_0of4(pass=0/{n_done})"
        if n_done >= 7 and k_pass <= 1:
            return False, f"quit_futility_le1of7(pass={k_pass}/{n_done})"
        if n_done >= 10 and k_pass <= 2:
            return False, f"quit_futility_le2of10(pass={k_pass}/{n_done})"
        if n_done >= 13 and k_pass <= 3:
            return False, f"quit_futility_le3of13(pass={k_pass}/{n_done})"
        if n_done >= 16 and k_pass <= 5:
            return False, f"quit_futility_le5of16(pass={k_pass}/{n_done})"
    return True, "ok"


def check_early_variation_gate(pass_toks_so_far: list[int], k_fail: int = 0) -> tuple[bool, str]:
    """Early flat-variance bailout ONLY on easy/mastered tasks where flat `<think>`
    lengths indicate zero exam-reflex tail to compress."""
    n_pass = len(pass_toks_so_far)
    if n_pass < 6:
        return True, "ok"
    ttoks = sorted(int(x) for x in pass_toks_so_far)
    sp = float(ttoks[-1]) / float(max(1, ttoks[0]))
    if n_pass == 6 and k_fail == 0 and sp < 1.25:
        return False, f"skip_low_var_6of6(max/min={sp:.2f}<1.25)"
    if (n_pass + k_fail) >= 12 and k_fail <= 1 and n_pass >= 11 and sp < 1.40:
        return False, f"skip_low_var_12(max/min={sp:.2f}<1.40)"
    return True, "ok"


def select_optimal_trace_from_rollouts(
    passes_k: list[dict[str, Any]],
    fails_f: list[dict[str, Any]] | None = None,
    *,
    total_tries: int = 24,
    min_passes: int = MIN_ADAPTIVE_PASSES,
    censored_lower_bounds: list[int] | None = None,
) -> tuple[bool, str, dict[str, Any] | None, list[dict[str, Any]], dict[str, Any]]:
    """Select the regime-calibrated optimal passing rollout and emit a database record."""
    k_pass = len(passes_k)
    fails_list = list(fails_f or [])
    cens_toks = sorted(int(x) for x in (censored_lower_bounds or []) if int(x) > 0)
    k_cens = len(cens_toks)
    obs_fails = len(fails_list) if (fails_list or k_cens > 0) else max(0, total_tries - k_pass)
    eff_min_passes = 6 if (obs_fails == 0 and (k_pass + k_cens) >= 24 and k_pass >= 6) else min_passes
    if k_pass < eff_min_passes:
        return (
            False,
            f"skip_below_min_passes({k_pass}/{total_tries}<{eff_min_passes})",
            None,
            [],
            {"m_clean_passes": k_pass, "total_tries": total_tries, "failed_tries": obs_fails},
        )

    ranked = sorted(
        passes_k,
        key=lambda p: (int(p["total_think_tokens"]), int(p.get("total_row_tokens", p["total_think_tokens"]))),
    )
    ttoks = [int(p["total_think_tokens"]) for p in ranked]
    fail_toks = sorted(
        int(f.get("total_think_tokens") or 0)
        for f in fails_list
        if int(f.get("total_think_tokens") or 0) > 0
    )
    if not fail_toks and obs_fails > 0:
        fail_toks = [int(round(statistics.median(ttoks) * 0.75))] * obs_fails

    p1 = ttoks[0]
    all_nonfail_lb = sorted(ttoks + cens_toks)
    p_max = all_nonfail_lb[-1]
    med = float(statistics.median(all_nonfail_lb))
    fail_med = round(float(statistics.median(fail_toks)), 1) if fail_toks else None

    quartiles, safe_floor_tok, regime = compute_length_quartiles_and_floor(
        ttoks, fail_toks if obs_fails > 0 else []
    )

    if regime == "mastered_pure_reflex":
        target_q = 0.00
        min_spread = 1.75
        target_idx = 0
        cand_indices = list(range(min(8, k_pass)))
    elif regime == "overthinking_spiral":
        target_q = 0.05 if k_pass >= 22 else 0.12
        min_spread = 1.40
        target_idx = int(round(target_q * float(max(0, k_pass - 1))))
        cand_indices = []
        for delta in range(k_pass):
            for idx_c in (target_idx + delta, target_idx - delta):
                if 0 <= idx_c < k_pass and ttoks[idx_c] <= med and idx_c not in cand_indices:
                    cand_indices.append(idx_c)
    else:
        if k_pass >= 21:
            target_q = 0.35
            min_spread = 1.30
        elif k_pass >= 17:
            target_q = 0.50
            min_spread = 1.25
        else:
            target_q = 0.60
            min_spread = 1.20
        q_idx = int(round(target_q * float(max(0, k_pass - 1))))
        floor_idx = next((i for i, t_v in enumerate(ttoks) if t_v >= safe_floor_tok), q_idx)
        max_non_spiral_idx = max(0, min(k_pass - 2, int(round(0.82 * float(max(0, k_pass - 1))))))
        target_idx = min(max_non_spiral_idx, max(q_idx, floor_idx))
        cand_indices = []
        for delta in range(k_pass):
            for idx_c in (target_idx + delta, target_idx - delta):
                if 0 <= idx_c <= max_non_spiral_idx and idx_c not in cand_indices:
                    cand_indices.append(idx_c)
        for idx_c in range(max_non_spiral_idx + 1, k_pass):
            if idx_c not in cand_indices:
                cand_indices.append(idx_c)

    sel_idx = next(
        (idx for idx in cand_indices if ranked[idx].get("selection_eligible", True)),
        None,
    )
    sel_tok = ttoks[sel_idx] if sel_idx is not None else ttoks[target_idx]
    spread_max_sel = float(p_max) / float(max(1, sel_tok))
    saved_vs_med = med - float(sel_tok)
    comp_pct = round(100.0 * (1.0 - float(sel_tok) / max(1.0, med)), 2)

    meta = {
        "m_clean_passes": k_pass,
        "total_tries": total_tries,
        "failed_tries": obs_fails,
        "right_censored_tail_stragglers": k_cens,
        "censored_think_lower_bounds": cens_toks,
        "had_error": bool(obs_fails > 0),
        "pass_rate": round(float(k_pass) / float(max(1, k_pass + obs_fails)), 4),
        "regime": regime,
        "target_percentile": round(target_q, 3),
        "target_rank_1based": target_idx + 1,
        "safe_reasoning_floor_tokens": safe_floor_tok,
        "think_tokens_sorted_24": ttoks,
        "fail_think_tokens_sorted": fail_toks if obs_fails > 0 else [],
        "fail_median_think_tokens": fail_med if obs_fails > 0 else None,
        "quartiles_by_think_length": quartiles,
        "selected_rank_1based": (sel_idx + 1) if sel_idx is not None else (target_idx + 1),
        "selected_percentile_actual": round(
            float(sel_idx if sel_idx is not None else target_idx) / float(max(1, k_pass - 1)),
            3,
        ),
        "selected_think_tokens": sel_tok,
        "shortest_raw_think_tokens": p1,
        "longest_think_tokens": p_max,
        "median_think_tokens": round(med, 1),
        "spread_p24_over_p1": round(float(p_max) / float(max(1, p1)), 3),
        "spread_p24_over_selected": round(spread_max_sel, 3),
        "tokens_saved_vs_median": round(saved_vs_med, 1),
        "compression_vs_median_pct": comp_pct,
    }

    if sel_idx is None:
        return False, "skip_no_eligible_adaptive", None, ranked, meta
    if spread_max_sel < min_spread:
        return (
            False,
            f"skip_low_var_adaptive({regime},{k_pass}/{total_tries},pmax/psel={spread_max_sel:.2f}<{min_spread:.2f})",
            None,
            ranked,
            meta,
        )
    if regime == "mastered_pure_reflex" and saved_vs_med < 150.0 and comp_pct < 40.0:
        return (
            False,
            f"skip_small_saving_24of24(med-psel={saved_vs_med:.0f}t,{comp_pct:.1f}%)",
            None,
            ranked,
            meta,
        )
    return True, "ok", ranked[sel_idx], ranked, meta


def summarize_db_jsonl(db_path: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in db_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_regime = Counter(str(r.get("regime")) for r in rows)
    by_bucket = Counter(str(r.get("bucket")) for r in rows)
    by_split = Counter(str(r.get("split")) for r in rows)
    ratios = [
        float(r["optimal_vs_pass_median_ratio"])
        for r in rows
        if r.get("accepted_for_sft") and r.get("optimal_vs_pass_median_ratio") is not None
    ]
    spreads = [
        float(r["spread_max_over_optimal"])
        for r in rows
        if r.get("accepted_for_sft") and r.get("spread_max_over_optimal") is not None
    ]
    return {
        "total_tasks": len(rows),
        "accepted_for_sft": sum(1 for r in rows if r.get("accepted_for_sft")),
        "by_regime": dict(by_regime),
        "by_bucket": dict(by_bucket),
        "by_split": dict(by_split),
        "median_optimal_over_pass_median": round(statistics.median(ratios), 4) if ratios else None,
        "median_think_compression_pct": (
            round(100.0 * (1.0 - statistics.median(ratios)), 2) if ratios else None
        ),
        "median_max_over_optimal_spread": round(statistics.median(spreads), 3) if spreads else None,
    }


def _run_self_tests() -> None:
    # 1. Mastered 24/24 -> picks #1 shortest
    p_mastered = [{"total_think_tokens": 300 + 80 * i, "selection_eligible": True} for i in range(24)]
    ok1, why1, win1, _, m1 = select_optimal_trace_from_rollouts(p_mastered, [], total_tries=24)
    assert ok1 and why1 == "ok" and win1 is not None, (ok1, why1)
    assert m1["regime"] == "mastered_pure_reflex"
    assert m1["selected_rank_1based"] == 1 and m1["selected_think_tokens"] == 300

    # 2. Destructive Over-Thinking Spiral (FAIL > PASS, Q1 = 100% accurate) -> picks short reliable end!
    p_spiral = [{"total_think_tokens": 500 + 90 * i, "selection_eligible": True} for i in range(18)]
    f_spiral = [{"total_think_tokens": 3600 + 400 * i} for i in range(6)]
    ok2, why2, win2, _, m2 = select_optimal_trace_from_rollouts(p_spiral, f_spiral, total_tries=24)
    assert ok2 and why2 == "ok" and win2 is not None, (ok2, why2)
    assert m2["regime"] == "overthinking_spiral", m2
    assert m2["selected_rank_1based"] <= 4 and m2["selected_think_tokens"] < m2["median_think_tokens"]

    # 3. Under-Thinking Floor (FAIL < PASS, rushing fails!) -> picks ABOVE safe floor (~50th-60th pct)!
    f_under = [{"total_think_tokens": 450 + 60 * i} for i in range(10)]
    p_under = [{"total_think_tokens": 1800 + 220 * i, "selection_eligible": True} for i in range(14)]
    ok3, why3, win3, _, m3 = select_optimal_trace_from_rollouts(p_under, f_under, total_tries=24)
    assert ok3 and why3 == "ok" and win3 is not None, (ok3, why3)
    assert m3["regime"] == "underthinking_floor", m3
    assert m3["selected_think_tokens"] >= m3["safe_reasoning_floor_tokens"]
    assert m3["selected_think_tokens"] >= m3["median_think_tokens"]
    assert m3["selected_rank_1based"] < 14  # never picks the longest #14 outlier

    # 4. Sequential futility & dynamic 70/30 bucket cap
    assert not check_sequential_futility_gate(4, 0, 24, 10)[0]
    assert not check_sequential_futility_gate(7, 1, 24, 10)[0]
    assert check_sequential_futility_gate(6, 3, 24, 10)[0]
    assert min_passes_for_bucket_quota(0, 100) == 10
    assert min_passes_for_bucket_quota(30, 100) == 22
    assert not check_sequential_futility_gate(5, 2, 24, 22)[0]  # 3rd failure quits immediately when 30% cap is full!

    seed_db = Path(__file__).resolve().parents[1] / "data" / "optimal_trace_length_db_v1_seed.jsonl"
    if seed_db.is_file():
        summary = summarize_db_jsonl(seed_db)
        assert summary["total_tasks"] >= 60, summary
        assert summary["accepted_for_sft"] >= 60, summary

    print("[optimal_trace_length_db] ALL SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Optimal Trace-Length Database analyzer & selector.")
    ap.add_argument("--analyze", type=Path, help="Summarize an optimal_trace_length_db.jsonl file.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests.")
    args = ap.parse_args()

    if args.self_test:
        _run_self_tests()
        return
    if args.analyze:
        print(json.dumps(summarize_db_jsonl(args.analyze), indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
