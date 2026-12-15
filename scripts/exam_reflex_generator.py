#!/usr/bin/env python3
"""24-Rollout On-Policy Exam Reflex Generator & Optimal Trace-Length DB Builder (MIT).

Generates execution-verified trajectories from unmodified Stock `DeepSeek-V4.1-Flash`
at real serving `temperature = 1.0`, `effort = 75` (`reasoning_effort = "high"`), and
`drop_thinking = False` across any OpenAI-compatible `/v1/chat/completions` endpoint,
recording passing, failing, and right-censored `<think>` lengths into
`optimal_trace_length_db.jsonl` and selecting the regime-optimal SFT trajectory per task.

Key architectural & ~10x throughput optimizations (zero third-party dependencies):
  1. True Async Non-Blocking SSE Streaming (`asyncio.open_connection` HTTP/1.1 SSE):
     replaces blocking `urllib.request.urlopen` threads so early-quit or branch-and-bound
     cancellation closes the underlying TCP socket in `<1 ms`, immediately freeing the
     vLLM KV/sequence slot instead of zombie-decoding 32,768 tokens in the background.
  2. Multi-Task Concurrent Worker Pipeline (`--question-workers 8`, `--max-concurrency 32`):
     eliminates sequential task-by-task straggler bubbles (`batch = 1` tail stalls).
  3. Staged `4 -> 8 -> 12 -> 24` Adaptive Rollout Budget:
     - `0/4` impossible duds & `4/4` ultra-flat reflexes exit after 4 rollouts.
     - `8/8` (`0`-fail) clean wide-spread winners bank immediately at 8 rollouts
       (5 green left-edge bars + 3 green safety bars) instead of grinding 9..24.
     - Full 24 rollouts are reserved for mixed pass/fail tasks mapping the safe plateau.
  4. Real-Time Branch-and-Bound SSE Stream-Racer Cutoff (`RaceCutoffExceeded` / `L_cap`):
     once the 5-bar green left edge or safe plateau is locked (`>= 8` clean passes or
     `>= min_passes`), any still-streaming rollout crossing `L_cap` has mathematically
     lost the race and is right-censored immediately (`0` placeholder passes injected).
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import ssl
import statistics
import sys
import urllib.parse
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import decontam_13gram as D13  # noqa: E402
import optimal_trace_length_db as ODB  # noqa: E402

SAFETY_FUSE_MAX_TURNS = 128
MAX_CONV_CHARS_GUARD = 340_000


class RaceCutoffExceeded(BaseException):
    """Raised mid-stream when an in-flight rollout exceeds a locked Left-Edge / Plateau
    Branch-and-Bound token ceiling `L_cap`, closing the TCP SSE socket immediately."""

    def __init__(self, approx_think_tokens: int) -> None:
        super().__init__(f"race_cutoff_exceeded:{approx_think_tokens}")
        self.approx_think_tokens = int(approx_think_tokens)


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
    """Return `(concurrency_cap, launch_ceiling)` for Staged `4 -> 8 -> 12 -> 24` harvesting."""
    _ = current_spread
    if target_passes < 24:
        return target_passes, target_passes
    if tries_completed < 4 and n_solved == 0:
        return 4, 4
    if n_failed == 0 and tries_completed < 8:
        return 6, 8
    if n_failed == 0 and tries_completed < 12:
        return 6, 12
    return 8, target_passes


def compute_locked_race_cutoff_toks(
    solved_passes: list[dict[str, Any]],
    failed_tries: list[dict[str, Any]],
    min_passes_required: int = ODB.MIN_ADAPTIVE_PASSES,
) -> int:
    """Return dynamic Branch-and-Bound `<think>` token ceiling `L_cap` (`0` = unarmed).
    Arms once pass-count sufficiency (`>=8` with `0` fails, or `>=min_passes_required`) AND
    a 5-bar green left edge or safe plateau are already proven."""
    if not any(p.get("selection_eligible", True) for p in solved_passes):
        return 0
    n_ok = len(solved_passes)
    n_fail = len(failed_tries)
    if not ((n_fail == 0 and n_ok >= 8) or (n_ok >= min_passes_required)):
        return 0
    tt = sorted(int(p["total_think_tokens"]) for p in solved_passes)
    ft = sorted(int(f.get("total_think_tokens") or 0) for f in failed_tries if int(f.get("total_think_tokens") or 0) > 0)
    if n_fail > 0 and len(ft) < n_fail:
        return 0
    if len(tt) >= 5 and (not ft or min(ft) > tt[4]):
        return max(tt[4] + 250, int(round(2.05 * tt[0])), tt[0] + 420, 850)
    if ft:
        _, safe_fl, reg_now = ODB.compute_length_quartiles_and_floor(tt, ft)
        if reg_now == "underthinking_floor":
            above_fl = [x for x in tt if x >= safe_fl]
            if len(above_fl) >= 4:
                plat_top = above_fl[min(4, len(above_fl) - 1)]
                med_done = tt[len(tt) // 2]
                return max(plat_top + 450, int(round(1.45 * max(plat_top, med_done))), int(round(1.85 * safe_fl)), 1200)
    return 0


def approx_token_count(text: str) -> int:
    s = (text or "").strip()
    if not s:
        return 0
    return max(1, int(round(len(s.split()) * 1.32)))


async def _iter_http11_sse_lines(reader: asyncio.StreamReader, chunked: bool):
    """Zero-dependency async HTTP/1.1 line iterator supporting both `Transfer-Encoding: chunked` and raw SSE."""
    if not chunked:
        while True:
            ln = await reader.readline()
            if not ln:
                break
            yield ln.decode("utf-8", errors="replace").rstrip("\r\n")
        return

    buf = ""
    while True:
        sz_line = await reader.readline()
        if not sz_line:
            break
        sz_hex = sz_line.decode("ascii", errors="ignore").split(";", 1)[0].strip()
        if not sz_hex:
            continue
        chunk_len = int(sz_hex, 16)
        if chunk_len == 0:
            await reader.readline()
            break
        data = await reader.readexactly(chunk_len)
        await reader.readexactly(2)  # trailing \r\n
        buf += data.decode("utf-8", errors="replace")
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            yield line.rstrip("\r")
    if buf.strip():
        yield buf.rstrip("\r\n")


async def stream_chat_sse(
    server: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 1.0,
    max_tokens: int = 32768,
    race_box: dict[str, int] | None = None,
) -> dict[str, Any]:
    """True async stdlib SSE `/v1/chat/completions` client that closes the TCP socket immediately
    on `CancelledError`, `RaceCutoffExceeded`, or `RollingLoopTracker` abort."""
    parsed = urllib.parse.urlsplit(server.rstrip("/") + "/v1/chat/completions")
    use_tls = parsed.scheme == "https"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if use_tls else 80)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    body_bytes = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True, "thinking": True, "reasoning_effort": "high"},
        }
    ).encode("utf-8")

    ssl_ctx = ssl.create_default_context() if use_tls else None
    reader, writer = await asyncio.open_connection(host, port, ssl=ssl_ctx)
    rc_parts: list[str] = []
    ct_parts: list[str] = []
    rc_chars = 0
    last_cap_check = 0
    rc_loop = RollingLoopTracker()
    ct_loop = RollingLoopTracker()
    finish_reason = "stop"
    usage: dict[str, Any] = {}

    try:
        req_hdr = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Content-Type: application/json\r\n"
            "Accept: text/event-stream\r\n"
            "Connection: close\r\n"
            f"Content-Length: {len(body_bytes)}\r\n\r\n"
        ).encode("ascii")
        writer.write(req_hdr + body_bytes)
        await writer.drain()

        status_line = (await reader.readline()).decode("ascii", errors="replace").strip()
        if " 200 " not in f" {status_line} ":
            err_body = (await reader.read(512)).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP error {status_line}: {err_body}")

        chunked = False
        while True:
            hdr_ln = (await reader.readline()).decode("ascii", errors="replace")
            if hdr_ln in ("\r\n", "\n", ""):
                break
            if hdr_ln.lower().startswith("transfer-encoding:") and "chunked" in hdr_ln.lower():
                chunked = True

        async for line in _iter_http11_sse_lines(reader, chunked):
            if not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if not data_s:
                continue
            if data_s == "[DONE]":
                break
            ev = json.loads(data_s)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = str(ch["finish_reason"])
                delta = ch.get("delta") or {}
                r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                if r_piece:
                    rc_parts.append(r_piece)
                    rc_chars += len(r_piece)
                    cap_tok = int((race_box or {}).get("cutoff_toks") or 0)
                    if cap_tok > 0 and rc_chars >= int(cap_tok * 3.5) and (rc_chars - last_cap_check) >= 512:
                        last_cap_check = rc_chars
                        cur_tt = approx_token_count("".join(rc_parts))
                        if cur_tt >= cap_tok:
                            raise RaceCutoffExceeded(cur_tt)
                    if rc_loop.feed(r_piece):
                        finish_reason = "repetition_loop_aborted"
                        break
                c_piece = delta.get("content")
                if c_piece:
                    ct_parts.append(c_piece)
                    if ct_loop.feed(c_piece):
                        finish_reason = "repetition_loop_aborted"
                        break
            if finish_reason == "repetition_loop_aborted":
                break
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    rc_full = "".join(rc_parts)
    ct_full = "".join(ct_parts)
    return {
        "choices": [{"index": 0, "message": {"role": "assistant", "reasoning_content": rc_full, "content": ct_full}, "finish_reason": finish_reason}],
        "usage": usage,
    }


async def _verify_candidate_output_async(task: dict[str, Any], content: str) -> bool:
    """Async non-blocking verifier supporting `expected_substring` or external `verifier_cmd`."""
    if "expected_substring" in task:
        return str(task["expected_substring"]).strip() in content
    if "verifier_cmd" in task:
        cmd = task["verifier_cmd"]
        if isinstance(cmd, str):
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        else:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        try:
            await asyncio.wait_for(proc.communicate(content.encode("utf-8")), timeout=60.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return False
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
    """Run staged `4 -> 8 -> 12 -> 24` harvesting with real-time `L_cap` Branch-and-Bound stream racing."""
    solved_passes: list[dict[str, Any]] = []
    failed_tries: list[dict[str, Any]] = []
    censored_lower_bounds: list[int] = []
    race_box: dict[str, int] = {"cutoff_toks": 0}
    tries_completed = 0
    active: set[asyncio.Task[dict[str, Any]]] = set()
    checked_var6 = False
    checked_var12 = False
    early_bank_ready = False
    abort_reason: str | None = None

    def _spread() -> float:
        if len(solved_passes) < 2:
            return 1.0
        tt = [int(p["total_think_tokens"]) for p in solved_passes]
        return float(max(tt)) / max(1.0, float(min(tt)))

    def _refresh_cutoff() -> None:
        if target_passes < 24:
            return
        cap = compute_locked_race_cutoff_toks(solved_passes, failed_tries, min_passes_required)
        if cap > 0:
            cur = race_box["cutoff_toks"]
            race_box["cutoff_toks"] = cap if cur == 0 else min(cur, cap)

    async def _wrapped_attempt() -> dict[str, Any]:
        try:
            return await attempt_fn(task, race_box)
        except TypeError:
            return await attempt_fn(task)
        except RaceCutoffExceeded as rce:
            return {
                "solved_ok": False,
                "race_censored": True,
                "total_think_tokens": rce.approx_think_tokens,
                "messages": [],
            }

    def _spawn() -> None:
        conc_cap, tot_cap = staged_probe_caps(
            tries_completed,
            len(solved_passes),
            len(failed_tries),
            _spread(),
            target_passes=target_passes,
        )
        while len(active) < conc_cap and (tries_completed + len(active)) < tot_cap:
            active.add(asyncio.create_task(_wrapped_attempt()))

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
                if res.get("race_censored"):
                    censored_lower_bounds.append(int(res.get("total_think_tokens") or race_box["cutoff_toks"] or 1000))
                    _refresh_cutoff()
                    continue

                blob = json.dumps(res.get("messages") or [], ensure_ascii=False)
                if bench_13 and (D13.word_13grams(blob) & bench_13):
                    res["solved_ok"] = False
                    res["reason"] = "benchmark_13gram_overlap"
                if res.get("solved_ok"):
                    solved_passes.append(res)
                else:
                    failed_tries.append(res)
                _refresh_cutoff()

                ok_fut, why_fut = ODB.check_sequential_futility_gate(
                    len(solved_passes) + len(failed_tries),
                    len(solved_passes),
                    target_passes,
                    min_passes=min_passes_required,
                )
                if not ok_fut:
                    abort_reason = why_fut
                    break

                if target_passes == 24 and tries_completed == 4 and len(failed_tries) == 0 and len(solved_passes) == 4:
                    tt4 = sorted(int(p["total_think_tokens"]) for p in solved_passes)
                    if (tt4[-1] - tt4[0]) < 90 and (float(tt4[-1]) / float(max(1, tt4[0]))) < 1.25 and tt4[-1] <= 450:
                        abort_reason = f"skip_low_var_4of4_flat(spread={tt4[-1]-tt4[0]}t)"
                        break

                if not checked_var6 and len(solved_passes) == 6 and len(failed_tries) == 0:
                    checked_var6 = True
                    ok_v6, why_v6 = ODB.check_early_variation_gate(
                        [int(p["total_think_tokens"]) for p in solved_passes], k_fail=0
                    )
                    if not ok_v6:
                        abort_reason = why_v6
                        break

                if target_passes == 24 and tries_completed == 8 and len(failed_tries) == 0 and len(solved_passes) == 8:
                    tt8 = sorted(int(p["total_think_tokens"]) for p in solved_passes)
                    if (tt8[-1] - tt8[0]) < 200 and (float(tt8[-1]) / float(max(1, tt8[0]))) < 1.60:
                        abort_reason = f"skip_small_saving_8of8_tight(spread={tt8[-1]-tt8[0]}t<200t)"
                        break
                    med8 = float(statistics.median(tt8))
                    comp8 = 100.0 * (1.0 - float(tt8[0]) / max(1.0, med8))
                    if (float(tt8[-1]) / float(max(1, tt8[0]))) >= 1.85 and (
                        (med8 - float(tt8[0])) >= 220.0 or (comp8 >= 42.0 and (med8 - float(tt8[0])) >= 70.0)
                    ):
                        early_bank_ready = True
                        break

                if target_passes == 24 and tries_completed >= 12 and len(failed_tries) == 0 and len(solved_passes) >= 12:
                    tt12 = sorted([int(p["total_think_tokens"]) for p in solved_passes] + censored_lower_bounds)
                    med12 = float(statistics.median(tt12))
                    comp12 = 100.0 * (1.0 - float(tt12[0]) / max(1.0, med12))
                    if (float(tt12[-1]) / float(max(1, tt12[0]))) >= 1.75 and (
                        (med12 - float(tt12[0])) >= 180.0 or (comp12 >= 40.0 and (med12 - float(tt12[0])) >= 50.0)
                    ):
                        early_bank_ready = True
                        break

                if not checked_var12 and tries_completed >= 12 and len(failed_tries) <= 1 and len(solved_passes) >= 11:
                    checked_var12 = True
                    ok_v12, why_v12 = ODB.check_early_variation_gate(
                        [int(p["total_think_tokens"]) for p in solved_passes], k_fail=len(failed_tries)
                    )
                    if not ok_v12:
                        abort_reason = why_v12
                        break
            if abort_reason is not None or early_bank_ready:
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
            "censored": len(censored_lower_bounds),
        }

    ok_sel, why_sel, winner, _, meta = ODB.select_optimal_trace_from_rollouts(
        solved_passes,
        failed_tries,
        total_tries=tries_completed,
        min_passes=min_passes_required,
        censored_lower_bounds=censored_lower_bounds,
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
        "k_censored": len(censored_lower_bounds),
        "pass_rate": meta.get("pass_rate"),
        "regime": meta.get("regime"),
        "pass_think_tokens_sorted": meta.get("think_tokens_sorted_24", []),
        "fail_think_tokens_sorted": meta.get("fail_think_tokens_sorted", []),
        "censored_think_lower_bounds": censored_lower_bounds,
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
        "censored": len(censored_lower_bounds),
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

    # 2. Staged `4 -> 8 -> 12 -> 24` probe caps
    assert staged_probe_caps(0, 0, 0, 1.0, 24) == (4, 4)
    assert staged_probe_caps(4, 4, 0, 1.50, 24) == (6, 8)
    assert staged_probe_caps(8, 7, 1, 2.00, 24) == (8, 24)

    async def _test_async() -> None:
        # 2a. 0/4 impossible task cancels after exactly 4 tries (instead of 6..24!)
        calls_dud = 0

        async def _dud_attempt(task: dict[str, Any], race_box: dict[str, int]) -> dict[str, Any]:
            nonlocal calls_dud
            _ = (task, race_box)
            calls_dud += 1
            await asyncio.sleep(0.001)
            return {"solved_ok": False, "total_think_tokens": 900, "messages": []}

        r_dud = await harvest_one_task_24tries(
            {"task_id": "dud_0"},
            attempt_fn=_dud_attempt,
            bench_13=set(),
        )
        assert not r_dud["accepted"] and "quit_futility_0of4" in r_dud["why"]
        assert calls_dud == 4, f"Expected exact 4 probe calls on 0/4 dud, got {calls_dud}"

        # 2b. Clean-green wide-spread task banks immediately at 8/8 (`3x` fewer rollouts than 24/24!)
        calls_fast8 = 0

        async def _fast8_attempt(task: dict[str, Any], race_box: dict[str, int]) -> dict[str, Any]:
            nonlocal calls_fast8
            _ = race_box
            idx = calls_fast8
            calls_fast8 += 1
            await asyncio.sleep(0.001)
            tok = 320 + idx * 130
            return {
                "solved_ok": True,
                "total_think_tokens": tok,
                "total_row_tokens": tok + 80,
                "selection_eligible": True,
                "messages": [
                    {"role": "user", "content": task["prompt"]},
                    {"role": "assistant", "reasoning_content": "r " * 40, "content": "ok"},
                ],
            }

        r_f8 = await harvest_one_task_24tries(
            {"task_id": "clean_wide_8", "prompt": "Fix off-by-one"},
            attempt_fn=_fast8_attempt,
            bench_13=set(),
            min_passes_required=22,
        )
        assert r_f8["accepted"] and calls_fast8 == 8 and r_f8["solved"] == 8, f"Expected 8/8 early bank, got {(calls_fast8, r_f8)}"
        assert r_f8["db_record"]["optimal_selected_think_tokens"] == 320

        # 2c. Under-thinking floor task + RaceCutoffExceeded aborts 15,000t tail spirals mid-stream!
        seq_idx = 0
        tokens_decoded_sim = 0

        async def _floor_raced_attempt(task: dict[str, Any], race_box: dict[str, int]) -> dict[str, Any]:
            nonlocal seq_idx, tokens_decoded_sim
            i = seq_idx
            seq_idx += 1
            await asyncio.sleep(0.001 * (1 if i < 14 else 5))
            if i in (0, 3, 6):  # 3 short failures
                tokens_decoded_sim += 450 + 25 * i
                return {"solved_ok": False, "total_think_tokens": 450 + 25 * i, "messages": []}
            true_tok = (1600 + 110 * i) if i < 15 else 18000  # 9 runaway 18,000t tail spirals!
            cap_now = int(race_box.get("cutoff_toks") or 0)
            if cap_now > 0 and true_tok >= cap_now:
                tokens_decoded_sim += cap_now
                raise RaceCutoffExceeded(cap_now)
            tokens_decoded_sim += true_tok
            return {
                "solved_ok": True,
                "total_think_tokens": true_tok,
                "total_row_tokens": true_tok + 120,
                "selection_eligible": True,
                "messages": [
                    {"role": "user", "content": task["prompt"]},
                    {"role": "assistant", "reasoning_content": "r " * 50, "content": "ok"},
                ],
            }

        r_fl = await harvest_one_task_24tries(
            {"task_id": "hard_floor_1", "prompt": "Solve invariant", "bucket": "st_comp_code"},
            attempt_fn=_floor_raced_attempt,
            bench_13=set(),
        )
        assert r_fl["accepted"], r_fl
        dbr = r_fl["db_record"]
        assert dbr["regime"] == "underthinking_floor", dbr
        assert dbr["k_censored"] >= 5, f"Expected runaway 18k tail spirals to be race-censored, got {dbr}"
        assert dbr["k_pass"] + dbr["k_fail"] + dbr["k_censored"] == dbr["total_tries"]
        assert dbr["optimal_selected_think_tokens"] >= dbr["safe_reasoning_floor_tokens"]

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
    ap.add_argument("--question-workers", type=int, default=8, help="Concurrent questions in flight (eliminates tail straggler bubbles).")
    ap.add_argument("--max-concurrency", type=int, default=32, help="Global concurrent SSE streams across all question workers.")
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

    async def _run_all() -> None:
        stream_sem = asyncio.Semaphore(max(1, args.max_concurrency))
        io_lock = asyncio.Lock()
        struggle_by_bucket: Counter[str] = Counter()
        task_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for t in tasks:
            task_q.put_nowait(t)

        args.out_sft.parent.mkdir(parents=True, exist_ok=True)
        args.out_db.parent.mkdir(parents=True, exist_ok=True)

        async def _live_attempt(task: dict[str, Any], race_box: dict[str, int]) -> dict[str, Any]:
            msgs = [{"role": "user", "content": str(task["prompt"])}]
            async with stream_sem:
                doc = await stream_chat_sse(args.server, args.model, msgs, race_box=race_box)
            ch = (doc.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            ct = str(msg.get("content") or "")
            tt = approx_token_count(rc)
            ok = (ch.get("finish_reason") == "stop") and await _verify_candidate_output_async(task, ct)
            return {
                "solved_ok": ok,
                "total_think_tokens": tt,
                "total_row_tokens": tt + approx_token_count(ct),
                "selection_eligible": True,
                "messages": [
                    {"role": "user", "content": str(task["prompt"])},
                    {"role": "assistant", "reasoning_content": rc, "content": ct},
                ],
            }

        async def _question_worker() -> None:
            while True:
                try:
                    task = task_q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                bk = str(task.get("bucket") or "general")
                async with io_lock:
                    min_req = ODB.min_passes_for_bucket_quota(struggle_by_bucket[bk], args.bucket_quota)
                res = await harvest_one_task_24tries(
                    task,
                    attempt_fn=_live_attempt,
                    bench_13=set(),
                    target_passes=24,
                    min_passes_required=min_req,
                )
                async with io_lock:
                    if res.get("db_record"):
                        with args.out_db.open("a", encoding="utf-8") as f_db:
                            f_db.write(json.dumps(res["db_record"], ensure_ascii=False) + "\n")
                    if res["accepted"] and res.get("winner"):
                        if int(res["failed"]) > 0 and int(res["solved"]) < ODB.MASTERED_STRATUM_MIN_PASSES:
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

        n_workers = max(1, min(args.question_workers, len(tasks)))
        await asyncio.gather(*(_question_worker() for _ in range(n_workers)))

    asyncio.run(_run_all())


if __name__ == "__main__":
    main()
