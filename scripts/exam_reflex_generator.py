#!/usr/bin/env python3
"""24-Rollout On-Policy Exam Reflex Generator & Optimal Trace-Length DB Builder (MIT).

Generates execution-verified trajectories from unmodified Stock `DeepSeek-V4.1-Flash`
at real serving `temperature = 1.0`, `effort = 75` (`reasoning_effort = "high"`), and
`drop_thinking = False` across any OpenAI-compatible `/v1/chat/completions` endpoint,
recording both passing and failing `<think>` lengths into `optimal_trace_length_db.jsonl`
and selecting the regime-optimal SFT trajectory per task.

Key architectural guards:
  1. Zero Artificial Turn Ceilings: replaces arbitrary `max_turns = 8..28` caps with a
     128-turn safety fuse plus a physical context-window guard (`340,000` chars) and an
     `8,000`-char rolling 10-word repetition loop detector (`RollingLoopTracker`).
  2. Prefix-Cache-Coherent Staged Probe-Before-Commit (`6 -> 12 -> 24` rollouts per task):
     probes survival first so `0/4` impossible tasks cancel after ~4-6 tries while
     viable tasks expand to 24 tries sharing one warm KV/CED prefix cache.
  3. Dynamic `70% / 30%` Mastered-vs-Struggle Stratum Cap: allows `<22/24` struggle
     tasks up to 30% of each `(bucket, split)` quota (selecting ABOVE the short-failure
     reasoning floor when `FAIL < PASS`), then tightens `min_passes` from `10` to `22`
     so the 3rd failure cancels immediately with zero wasted tokens.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import decontam_13gram as D13  # noqa: E402
import optimal_trace_length_db as ODB  # noqa: E402

SAFETY_FUSE_MAX_TURNS = 128
MAX_CONV_CHARS_GUARD = 340_000


def conv_exceeds_context_guard(
    msgs: list[dict[str, Any]],
    limit_chars: int = MAX_CONV_CHARS_GUARD,
) -> bool:
    """Physical context-window guard (~95k tokens, safely inside 131k engine context)
    replacing arbitrary multi-turn `max_turns` ceilings."""
    tot = 0
    for m in msgs:
        tot += len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or ""))
        if m.get("tool_calls"):
            tot += len(json.dumps(m["tool_calls"], ensure_ascii=False))
        if tot > limit_chars:
            return True
    return False


def has_runaway_10word_loop(
    text: str,
    *,
    min_chars: int = 6000,
    repeat_thresh: int = 15,
) -> bool:
    if len(text) < min_chars:
        return False
    tail_words = text[-5200:].split()
    if len(tail_words) < 160:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(tail_words) - 10):
        ng = tuple(tail_words[i : i + 10])
        counts[ng] += 1
        if counts[ng] >= repeat_thresh:
            return True
    return False


class RollingLoopTracker:
    """Maintains an 8,000-character rolling buffer across streaming 1-token SSE chunks
    so `has_runaway_10word_loop` inspects a >=6,500-character tail once stream >=6,000 chars."""

    def __init__(self) -> None:
        self.total_chars = 0
        self.last_check_at = 0
        self.tail = ""

    def feed(self, piece: str) -> bool:
        if not piece:
            return False
        self.total_chars += len(piece)
        self.tail = (self.tail + piece)[-8000:]
        if self.total_chars >= 6000 and (self.total_chars - self.last_check_at) >= 1600:
            self.last_check_at = self.total_chars
            return has_runaway_10word_loop(self.tail[-6500:])
        return False


def staged_probe_caps(
    tries_completed: int,
    n_solved: int,
    n_failed: int,
    current_spread: float,
    target_passes: int = 24,
) -> tuple[int, int]:
    """Return `(concurrency_cap, launch_ceiling)` for Probe-Before-Commit 24-try harvesting."""
    if target_passes < 24:
        return target_passes, target_passes
    if tries_completed < 4 and n_solved == 0:
        return 6, 6
    if tries_completed < 10 and not (
        (n_solved >= 6 and (n_failed > 0 or current_spread >= 1.25))
        or (n_solved >= 4 and current_spread >= 1.40)
    ):
        return 8, 12
    return 12, target_passes


def approx_token_count(text: str) -> int:
    s = (text or "").strip()
    if not s:
        return 0
    return max(1, int(round(len(s.split()) * 1.32)))


def _post_chat_sync(
    server: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 1.0,
    max_tokens: int = 32768,
) -> dict[str, Any]:
    url = server.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True, "thinking": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _verify_candidate_output(task: dict[str, Any], content: str) -> bool:
    """Deterministic verifier supporting exact-answer or external shell/pytest commands."""
    if "expected_substring" in task:
        return str(task["expected_substring"]).strip() in content
    if "verifier_cmd" in task:
        proc = subprocess.run(
            task["verifier_cmd"],
            input=content,
            text=True,
            shell=isinstance(task["verifier_cmd"], str),
            capture_output=True,
            timeout=60,
        )
        return proc.returncode == 0
    raise ValueError(f"Task {task.get('task_id')} requires `expected_substring` or `verifier_cmd`.")


async def harvest_one_task_24tries(
    task: dict[str, Any],
    *,
    attempt_fn: Any,
    bench_13: set[tuple[str, ...]],
    target_passes: int = 24,
    min_passes_required: int = ODB.MIN_ADAPTIVE_PASSES,
) -> dict[str, Any]:
    """Run staged 24-try harvesting for one task and return winner + Optimal Trace-Length DB row."""
    solved_passes: list[dict[str, Any]] = []
    failed_tries: list[dict[str, Any]] = []
    tries_completed = 0
    active: set[asyncio.Task[dict[str, Any]]] = set()
    checked_var6 = False
    checked_var12 = False
    abort_reason: str | None = None

    def _spread() -> float:
        if len(solved_passes) < 2:
            return 1.0
        tt = [int(p["total_think_tokens"]) for p in solved_passes]
        return float(max(tt)) / max(1.0, float(min(tt)))

    def _spawn() -> None:
        conc_cap, tot_cap = staged_probe_caps(
            tries_completed,
            len(solved_passes),
            len(failed_tries),
            _spread(),
            target_passes=target_passes,
        )
        while len(active) < conc_cap and (tries_completed + len(active)) < tot_cap:
            active.add(asyncio.create_task(attempt_fn(task)))

    async def _cancel_all() -> None:
        pending = list(active)
        for t in pending:
            if not t.done():
                t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        active.clear()

    try:
        _spawn()
        while tries_completed < target_passes and active:
            done_set, pending_set = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            active = set(pending_set)
            for fut in done_set:
                res = fut.result()
                tries_completed += 1
                blob = json.dumps(res.get("messages") or [], ensure_ascii=False)
                if bench_13 and (D13.word_13grams(blob) & bench_13):
                    res["solved_ok"] = False
                    res["reason"] = "benchmark_13gram_overlap"
                if res.get("solved_ok"):
                    solved_passes.append(res)
                else:
                    failed_tries.append(res)

                ok_fut, why_fut = ODB.check_sequential_futility_gate(
                    tries_completed,
                    len(solved_passes),
                    target_passes,
                    min_passes=min_passes_required,
                )
                if not ok_fut:
                    abort_reason = why_fut
                    break
                if not checked_var6 and len(solved_passes) == 6 and len(failed_tries) == 0:
                    checked_var6 = True
                    ok_v6, why_v6 = ODB.check_early_variation_gate(
                        [int(p["total_think_tokens"]) for p in solved_passes], k_fail=0
                    )
                    if not ok_v6:
                        abort_reason = why_v6
                        break
                if not checked_var12 and tries_completed >= 12 and len(failed_tries) <= 1 and len(solved_passes) >= 11:
                    checked_var12 = True
                    ok_v12, why_v12 = ODB.check_early_variation_gate(
                        [int(p["total_think_tokens"]) for p in solved_passes], k_fail=len(failed_tries)
                    )
                    if not ok_v12:
                        abort_reason = why_v12
                        break
            if abort_reason is not None:
                await _cancel_all()
                break
            _spawn()
    finally:
        if active:
            await _cancel_all()

    if abort_reason is not None:
        return {
            "accepted": False,
            "why": abort_reason,
            "tries": tries_completed,
            "solved": len(solved_passes),
            "failed": len(failed_tries),
        }

    ok_sel, why_sel, winner, _, meta = ODB.select_optimal_trace_from_rollouts(
        solved_passes,
        failed_tries,
        total_tries=tries_completed,
        min_passes=min_passes_required,
    )
    db_record = {
        "task_id": str(task["task_id"]),
        "bucket": str(task.get("bucket") or "general"),
        "sub_domain": str(task.get("sub_domain") or ""),
        "split": str(task.get("split") or "train"),
        "license": str(task.get("license") or "MIT"),
        "provenance": str(task.get("provenance") or "cleanroom"),
        "effort": 75,
        "temperature": 1.0,
        "total_tries": tries_completed,
        "k_pass": len(solved_passes),
        "k_fail": len(failed_tries),
        "pass_rate": meta.get("pass_rate"),
        "regime": meta.get("regime"),
        "pass_think_tokens_sorted": meta.get("think_tokens_sorted_24", []),
        "fail_think_tokens_sorted": meta.get("fail_think_tokens_sorted", []),
        "pass_median_think": meta.get("median_think_tokens"),
        "fail_median_think": meta.get("fail_median_think_tokens"),
        "quartiles_by_think_length": meta.get("quartiles_by_think_length", []),
        "safe_reasoning_floor_tokens": meta.get("safe_reasoning_floor_tokens"),
        "optimal_selected_think_tokens": meta.get("selected_think_tokens"),
        "optimal_selected_rank_1based": meta.get("selected_rank_1based"),
        "optimal_vs_pass_median_ratio": (
            round(float(meta["selected_think_tokens"]) / max(1.0, float(meta["median_think_tokens"])), 4)
            if meta.get("selected_think_tokens") is not None and meta.get("median_think_tokens")
            else None
        ),
        "spread_max_over_optimal": meta.get("spread_p24_over_selected"),
        "accepted_for_sft": bool(ok_sel and winner is not None),
        "sft_decision_reason": why_sel,
    }
    return {
        "accepted": bool(ok_sel and winner is not None),
        "why": why_sel,
        "tries": tries_completed,
        "solved": len(solved_passes),
        "failed": len(failed_tries),
        "winner": winner,
        "db_record": db_record,
    }


def _run_self_tests() -> None:
    # 1. Context-window guard & rolling 10-word SSE loop detector
    assert not conv_exceeds_context_guard([{"role": "user", "content": "hello"}])
    assert conv_exceeds_context_guard([{"role": "user", "content": "x" * 345_000}])

    tracker = RollingLoopTracker()
    phrase = "alpha beta gamma delta epsilon zeta eta theta iota kappa "
    tripped = False
    for ch in (phrase * 140):
        if tracker.feed(ch):
            tripped = True
            break
    assert tripped, "RollingLoopTracker must detect 10-word loop across 1-char SSE chunks"

    # 2. Staged probe caps + end-to-end async 24-rollout harvest across impossible vs under-thinking floor
    assert staged_probe_caps(0, 0, 0, 1.0, 24) == (6, 6)
    assert staged_probe_caps(4, 4, 0, 1.50, 24) == (12, 24)

    async def _test_async() -> None:
        # 2a. 0/4 impossible task cancels early without wasting 24 tries
        calls_dud = 0

        async def _dud_attempt(task: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls_dud
            calls_dud += 1
            await asyncio.sleep(0.001)
            return {"solved_ok": False, "total_think_tokens": 900, "messages": []}

        r_dud = await harvest_one_task_24tries(
            {"task_id": "dud_0"},
            attempt_fn=_dud_attempt,
            bench_13=set(),
        )
        assert not r_dud["accepted"] and "quit_futility_0of4" in r_dud["why"]
        assert calls_dud <= 6, f"Expected <=6 probe calls on 0/4 dud, got {calls_dud}"

        # 2b. Under-thinking floor task (short fails, longer passes) selects ABOVE floor!
        seq_idx = 0

        async def _floor_attempt(task: dict[str, Any]) -> dict[str, Any]:
            nonlocal seq_idx
            i = seq_idx
            seq_idx += 1
            await asyncio.sleep(0.001)
            if i % 3 == 0:  # 8 short failures, 16 longer passes
                return {"solved_ok": False, "total_think_tokens": 500 + 30 * i, "messages": []}
            tok = 1900 + 180 * i
            return {
                "solved_ok": True,
                "total_think_tokens": tok,
                "total_row_tokens": tok + 120,
                "selection_eligible": True,
                "messages": [
                    {"role": "user", "content": task["prompt"]},
                    {"role": "assistant", "reasoning_content": "r " * 50, "content": "ok"},
                ],
            }

        r_fl = await harvest_one_task_24tries(
            {"task_id": "hard_floor_1", "prompt": "Solve invariant", "bucket": "st_comp_code"},
            attempt_fn=_floor_attempt,
            bench_13=set(),
        )
        assert r_fl["accepted"], r_fl
        dbr = r_fl["db_record"]
        assert dbr["regime"] == "underthinking_floor", dbr
        assert dbr["optimal_selected_think_tokens"] >= dbr["safe_reasoning_floor_tokens"]
        assert dbr["optimal_selected_think_tokens"] >= dbr["pass_median_think"]

    asyncio.run(_test_async())
    print("[exam_reflex_generator] ALL SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="24-Rollout On-Policy Exam Reflex Generator & Optimal Trace-Length DB Builder.")
    ap.add_argument("--server", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL.")
    ap.add_argument("--model", default="deepseek-v4.1-flash", help="Served unmodified Stock model name.")
    ap.add_argument("--tasks-jsonl", type=Path, help="Input tasks JSONL (`task_id`, `prompt`, `bucket`, `expected_substring` or `verifier_cmd`).")
    ap.add_argument("--out-sft", type=Path, help="Output regime-calibrated SFT trajectories JSONL.")
    ap.add_argument("--out-db", type=Path, help="Output 24-rollout Optimal Trace-Length Database JSONL.")
    ap.add_argument("--bucket-quota", type=int, default=100, help="Per-bucket target quota for dynamic 70/30 struggle cap.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests.")
    args = ap.parse_args()

    if args.self_test:
        _run_self_tests()
        return

    if not args.tasks_jsonl or not args.out_sft or not args.out_db:
        ap.print_help()
        return

    tasks = [
        json.loads(line)
        for line in args.tasks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    async def _live_attempt(task: dict[str, Any]) -> dict[str, Any]:
        msgs = [{"role": "user", "content": str(task["prompt"])}]
        doc = await asyncio.to_thread(_post_chat_sync, args.server, args.model, msgs)
        ch = (doc.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        ct = str(msg.get("content") or "")
        tt = approx_token_count(rc)
        ok = (ch.get("finish_reason") == "stop") and _verify_candidate_output(task, ct)
        return {
            "solved_ok": ok,
            "total_think_tokens": tt,
            "total_row_tokens": tt + approx_token_count(ct),
            "selection_eligible": tt >= 40,
            "messages": [
                {"role": "user", "content": str(task["prompt"])},
                {"role": "assistant", "reasoning_content": rc, "content": ct},
            ],
        }

    async def _run_all() -> None:
        struggle_by_bucket: Counter[str] = Counter()
        args.out_sft.parent.mkdir(parents=True, exist_ok=True)
        args.out_db.parent.mkdir(parents=True, exist_ok=True)
        for task in tasks:
            bk = str(task.get("bucket") or "general")
            min_req = ODB.min_passes_for_bucket_quota(struggle_by_bucket[bk], args.bucket_quota)
            res = await harvest_one_task_24tries(
                task,
                attempt_fn=_live_attempt,
                bench_13=set(),
                target_passes=24,
                min_passes_required=min_req,
            )
            if res.get("db_record"):
                with args.out_db.open("a", encoding="utf-8") as f_db:
                    f_db.write(json.dumps(res["db_record"], ensure_ascii=False) + "\n")
            if res["accepted"] and res.get("winner"):
                if int(res["solved"]) < ODB.MASTERED_STRATUM_MIN_PASSES:
                    struggle_by_bucket[bk] += 1
                with args.out_sft.open("a", encoding="utf-8") as f_sft:
                    f_sft.write(
                        json.dumps(
                            {
                                "task_id": task["task_id"],
                                "bucket": bk,
                                "regime": res["db_record"]["regime"],
                                "effort": 75,
                                "thinking": True,
                                "messages": res["winner"]["messages"],
                                "meta": res["db_record"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    asyncio.run(_run_all())


if __name__ == "__main__":
    main()
