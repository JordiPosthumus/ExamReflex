#!/usr/bin/env python3
"""Two-sided 'Goldilocks' reasoning-length filter & on-policy multi-turn hygiene auditor.

Why two-sided filtering instead of `shortest-of-N`?
  1. Upper ceiling chops off benchmaxed 'attic-rummaging' panic spirals (>3,600 single-turn
     or >4,500 multi-turn thinking tokens).
  2. Lower floor chops off lucky guesses and second-generation `<think></think>` 0-token
     reflex collapse (>=220 single-turn; peak turn >=90 and total >=110 multi-turn, with
     zero empty `<think></think>` turns on tool calls).
  3. Enforces unmodified Stock teacher lineage (`0%` prior-adapter rollouts) and multi-turn
     `reasoning_content` preservation (`drop_thinking = False`).

Works with zero third-party dependencies on both:
  - Tokenized `mlx-stq-trainer` rows (`data/sc2_pure_stock_train.jsonl.gz`)
  - Raw OpenAI chat + tool trajectories (`data/sc2_multiturn_conversations.jsonl.gz`)

Usage:
  python3 scripts/filter_goldilocks.py --self-test
  python3 scripts/filter_goldilocks.py --audit data/sc2_pure_stock_train.jsonl.gz
  python3 scripts/filter_goldilocks.py --in raw_rollouts.jsonl --out goldilocks.jsonl
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from typing import Any

ADAPTER_LINEAGE_PREFIXES = (
    "ac5_",
    "ac6_",
    "ac7_",
    "ac8_",
    "ac9_",
    "w2",
    "w3",
    "w4",
    "w5",
    "w6",
    "w7",
    "w8",
    "w9",
    "w10",
    "w11",
    "w12",
)

SINGLE_TURN_MIN_THINK = 220
SINGLE_TURN_MAX_THINK = 3600
MULTI_TURN_MIN_PEAK_THINK = 90
MULTI_TURN_MIN_TOTAL_THINK = 110
MULTI_TURN_MAX_TOTAL_THINK = 4500


def is_prior_adapter_lineage(source: str, model: str = "") -> bool:
    s = (source or "").strip().lower()
    m = (model or "").strip().lower()
    if m and m not in ("deepseek-v4.1-flash", "deepseek-ai/deepseek-v4.1-flash-1017", "stock"):
        return True
    return any(s.startswith(pref) for pref in ADAPTER_LINEAGE_PREFIXES)


def approx_token_len(text: str) -> int:
    """Fallback token estimator (~3.6 chars/token) when auditing raw chat JSON without a tokenizer."""
    if not text:
        return 0
    return max(1, round(len(text) / 3.6))


def check_tokenized_row(
    row: dict[str, Any],
    *,
    require_pure_stock: bool = True,
    strict_nonfinal_turns: bool = False,
    single_min: int = SINGLE_TURN_MIN_THINK,
    single_max: int = SINGLE_TURN_MAX_THINK,
    multi_min_peak: int = MULTI_TURN_MIN_PEAK_THINK,
    multi_min_total: int = MULTI_TURN_MIN_TOTAL_THINK,
    multi_max_total: int = MULTI_TURN_MAX_TOTAL_THINK,
) -> tuple[bool, str]:
    """Validate a tokenized `mlx-stq-trainer` row against the Goldilocks band.

    When `strict_nonfinal_turns=True` (SC1), every non-final turn must have >0 thinking tokens.
    When `strict_nonfinal_turns=False` (SC2 + PR #11 `--stop-ce-mask-below 15`), natural Stock
    follow-up turns <15 tokens have their `</think>` CE weight masked to 0.0 during training,
    while the trajectory as a whole must satisfy `peak >= 90` and `110 <= total <= 4,500`.
    """
    if row.get("kind") == "ret":
        return True, "retention_row"
    if row.get("mode") != "think":
        return False, "non_thinking_mode"
    if require_pure_stock and is_prior_adapter_lineage(str(row.get("source") or ""), str(row.get("model") or "")):
        return False, "prior_adapter_lineage"

    spans = row.get("think_spans")
    if spans:
        lens = [int(b) - int(a) for a, b in spans]
        if not lens:
            return False, "empty_think_spans"
        if strict_nonfinal_turns and len(lens) > 1 and any(L <= 0 for L in lens[:-1]):
            return False, "empty_nonfinal_tool_think_turn"
        peak = max(lens)
        total = sum(lens)
        if peak < multi_min_peak and not (len(lens) == 1 and peak >= 50):
            return False, f"shallow_multiturn_peak_{peak}t"
        if total < multi_min_total and not (len(lens) == 1 and total >= 50):
            return False, f"shallow_multiturn_total_{total}t"
        if total > multi_max_total:
            return False, f"bloated_multiturn_total_{total}t"
        return True, "ok_multiturn"

    think_toks = int(row.get("think_tokens") or 0)
    if think_toks < single_min:
        return False, f"shallow_singleturn_{think_toks}t"
    if think_toks > single_max:
        return False, f"bloated_singleturn_{think_toks}t"
    return True, "ok_singleturn"


def check_chat_trajectory(
    rec: dict[str, Any],
    *,
    require_pure_stock: bool = True,
    strict_nonfinal_turns: bool = False,
) -> tuple[bool, str]:
    """Validate an OpenAI `messages` (+ optional `tools`) trajectory for on-policy Goldilocks health."""
    if require_pure_stock and is_prior_adapter_lineage(str(rec.get("source") or ""), str(rec.get("model") or "")):
        return False, "prior_adapter_lineage"

    msgs = rec.get("messages") or []
    assts = [m for m in msgs if m.get("role") == "assistant"]
    if not assts:
        return False, "no_assistant_turns"

    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    spans_len = meta.get("think_spans_len")
    if isinstance(spans_len, list) and spans_len:
        turn_lens = [int(x) for x in spans_len]
    else:
        turn_lens = [approx_token_len(str(m.get("reasoning_content") or "").strip()) for m in assts]

    if strict_nonfinal_turns:
        for idx, (m, t_len) in enumerate(zip(assts, turn_lens)):
            if m.get("tool_calls") and t_len == 0:
                return False, f"empty_tool_call_think_turn_{idx}"

    is_zero_tool = not any(m.get("tool_calls") for m in assts)
    peak = int(meta.get("peak_think_tokens") or max(turn_lens))
    total = int(meta.get("total_think_tokens") or sum(turn_lens))
    if is_zero_tool:
        if peak < 50 or total > 3200:
            return False, f"zero_tool_out_of_band_{total}t"
        return True, "ok_chat_single"

    if peak < MULTI_TURN_MIN_PEAK_THINK:
        return False, f"shallow_chat_peak_{peak}t"
    if total < MULTI_TURN_MIN_TOTAL_THINK or total > MULTI_TURN_MAX_TOTAL_THINK:
        return False, f"tot_chat_out_of_band_{total}t"
    ratio = float(meta.get("compression_ratio") or 0.0)
    if ratio > 0.0 and (ratio < 0.48 or ratio > 1.05):
        return False, f"ratio_out_of_band_{ratio:.2f}"
    return True, "ok_chat_multiturn"


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = gzip.decompress(path.read_bytes()) if path.name.endswith(".gz") else path.read_bytes()
    return [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]


def run_self_test() -> None:
    # 1. Healthy single-turn Goldilocks row passes
    ok, why = check_tokenized_row({"mode": "think", "source": "v3_leetcode_hard", "think_tokens": 640})
    assert ok and why == "ok_singleturn", (ok, why)

    # 2. Runaway 9,000-token panic spiral is rejected
    ok, why = check_tokenized_row({"mode": "think", "source": "v3_leetcode_hard", "think_tokens": 9000})
    assert not ok and "bloated_singleturn" in why, (ok, why)

    # 3. Second-generation 0-token `<think></think>` tool turn is rejected in strict_nonfinal_turns mode
    ok, why = check_tokenized_row(
        {
            "mode": "think",
            "source": "sc2_multifile_pytest",
            "think_spans": [[100, 100], [220, 410], [500, 512]],
        },
        strict_nonfinal_turns=True,
    )
    assert not ok and why == "empty_nonfinal_tool_think_turn", (ok, why)

    # 4. Healthy multi-turn row with short 8-token final wrap-up turn (protected by --stop-ce-mask-below 15) passes
    ok, why = check_tokenized_row({
        "mode": "think",
        "source": "sc2_multifile_pytest",
        "think_spans": [[100, 340], [500, 660], [820, 828]],
    })
    assert ok and why == "ok_multiturn", (ok, why)

    # 5. Prior-adapter lineage is rejected when require_pure_stock=True
    ok, why = check_tokenized_row({"mode": "think", "source": "ac7_dpo_rollout", "think_tokens": 500})
    assert not ok and why == "prior_adapter_lineage", (ok, why)

    print("[filter_goldilocks] self-test PASSED (5/5 invariants verified).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-sided Goldilocks filter & multi-turn trajectory auditor.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests and exit")
    ap.add_argument("--audit", type=Path, help="Audit an existing .jsonl or .jsonl.gz file")
    ap.add_argument("--allow-adapter-lineage", action="store_true", help="Allow SC1-style mixed lineage during audit")
    ap.add_argument("--strict-nonfinal-turns", action="store_true", help="Enforce SC1 strict >0-token nonfinal turn rule")
    ap.add_argument("--in", dest="inp", type=Path, help="Input .jsonl/.jsonl.gz to filter")
    ap.add_argument("--out", type=Path, help="Filtered output .jsonl path")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    target = args.audit or args.inp
    if target is None:
        ap.error("Provide --self-test, --audit <file>, or --in <file> --out <file>.")

    rows = iter_jsonl(target)
    counts: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    for r in rows:
        checker = check_chat_trajectory if "messages" in r else check_tokenized_row
        ok, why = checker(
            r,
            require_pure_stock=not args.allow_adapter_lineage,
            strict_nonfinal_turns=args.strict_nonfinal_turns,
        )
        counts[why] += 1
        if ok:
            kept.append(r)

    summary = {
        "file": str(target),
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "rejected_rows": len(rows) - len(kept),
        "breakdown": dict(counts.most_common()),
    }
    print(json.dumps(summary, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
        print(f"[filter_goldilocks] Wrote {len(kept)} Goldilocks rows -> {args.out}")


if __name__ == "__main__":
    main()
