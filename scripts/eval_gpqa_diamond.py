#!/usr/bin/env python3
"""OpenAI-compatible GPQA Diamond (`198` questions) Evaluator at Native `High` Reasoning Effort.

Evaluates any local `sushi` (Apple Silicon Mac) or `vLLM` (CUDA) OpenAI-compatible `/v1/chat/completions`
endpoint at `effort = 75` (`reasoning_effort = "high"`), `temperature = 1.0`, `top_p = 1.0`, `max_tokens = 65536`,
using a fixed deterministic per-(question, epoch) option permutation (`seed = 20261206 + q_idx * 1009 + ep * 37`)
and resumable `samples.jsonl` checkpointing, then automatically prints Rein et al.'s official
`High-level domain` (`Physics`, `Chemistry`, `Biology`) and `Subdomain` breakdown.

Usage:
  python3 scripts/eval_gpqa_diamond.py --server http://127.0.0.1:8000 --arm my_sc_1pass --concurrency 8
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
from pathlib import Path
import random
import re
import statistics
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
GPQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
CACHE_CSV = REPO_ROOT / "bench_cache" / "gpqa_diamond.csv"

import score_gpqa_domains as Scorer  # noqa: E402

QUERY_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. "
    "Think step by step before answering.\n\n"
    "{Question}\n\n"
    "A) {A}\n"
    "B) {B}\n"
    "C) {C}\n"
    "D) {D}"
)

ANS_PATTERNS = [
    re.compile(r"(?im)(?:^|\n)\s*\**(?:Final\s+)?Answer\**\s*:\s*[\*`$\(\s]*([A-D])[\*`$\)\s]*(?:$|\n|\.)"),
    re.compile(r"(?-i:\bAnswer\s*:\s*[\*`$\(\s]*([A-D])[\*`$\)\s]*(?=$|\s|[.,;]))"),
    re.compile(r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?\(?[\s\\,;!\*]*([A-D])[\s\\,;!\*]*\)?\}?\s*\}"),
    re.compile(r"\\boxed\{[^{}]*=\s*\(?[\s\\,;!\*]*([A-D])[\s\\,;!\*]*\)?\s*\}"),
    re.compile(r"(?i)\b(?:correct\s+(?:answer|option|choice)\s+is|final\s+choice\s+is)\s*[\*`$\(\s]*([A-D])[\*`$\)\s]*(?=$|\s|[.,;])"),
]


def ensure_gpqa_csv(csv_path: Path = CACHE_CSV) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GPQA_URL, timeout=60) as r:
            csv_path.write_bytes(r.read())
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert len(rows) == 198, f"Expected 198 GPQA Diamond rows, got {len(rows)}"
    return rows


def extract_choice(text: str) -> str | None:
    if not text:
        return None
    best_pos = -1
    best_letter: str | None = None
    for pat in ANS_PATTERNS[:4]:
        ms = list(pat.finditer(text))
        if ms and ms[-1].start() >= best_pos:
            cand = ms[-1].group(1)
            if cand in ("A", "B", "C", "D"):
                best_pos = ms[-1].start()
                best_letter = cand
    if best_letter is not None:
        return best_letter
    ms_fb = [m for m in ANS_PATTERNS[4].finditer(text) if m.group(1) in ("A", "B", "C", "D")]
    return ms_fb[-1].group(1) if ms_fb else None


def build_items(rows: list[dict[str, Any]], epochs: int = 1) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for ep in range(epochs):
        for q_idx, row in enumerate(rows):
            rec_id = str(row.get("Record ID") or f"q_{q_idx:03d}").strip()
            rng = random.Random(20261206 + q_idx * 1009 + ep * 37)
            perm = rng.sample(range(4), 4)
            raw_choices = [
                row["Correct Answer"].strip(),
                row["Incorrect Answer 1"].strip(),
                row["Incorrect Answer 2"].strip(),
                row["Incorrect Answer 3"].strip(),
            ]
            shuffled = [raw_choices[i] for i in perm]
            gold_letter = "ABCD"[shuffled.index(raw_choices[0])]
            items.append({
                "sample_key": f"{rec_id}__ep{ep}",
                "record_id": rec_id,
                "q_idx": q_idx,
                "epoch": ep,
                "subdomain": row["Subdomain"].strip(),
                "gold": gold_letter,
                "prompt": QUERY_TEMPLATE.format(
                    Question=row["Question"].strip(),
                    A=shuffled[0],
                    B=shuffled[1],
                    C=shuffled[2],
                    D=shuffled[3],
                ),
            })
    return items


async def run_eval(
    server: str,
    arm: str,
    out_dir: Path,
    *,
    model: str = "",
    epochs: int = 1,
    concurrency: int = 8,
    effort: int = 75,
    temperature: float = 1.0,
    max_tokens: int = 65536,
) -> None:
    import httpx

    rows = ensure_gpqa_csv()
    items = build_items(rows, epochs=epochs)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_p = out_dir / "samples.jsonl"

    done_keys: set[str] = set()
    completed: list[dict[str, Any]] = []
    if samples_p.is_file():
        for ln in samples_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_keys.add(r["sample_key"])
                completed.append(r)

    todo = [it for it in items if it["sample_key"] not in done_keys]
    print(f"[gpqa-{arm}] {len(done_keys)}/{len(items)} cached; evaluating {len(todo)} at c={concurrency}, effort={effort}", flush=True)

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency + 8)) as client:
        model_id = model
        if not model_id:
            r_m = await client.get(f"{server.rstrip('/')}/v1/models", timeout=30.0)
            model_id = r_m.json()["data"][0]["id"]

        async def _worker(it: dict[str, Any]) -> None:
            async with sem:
                payload = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": it["prompt"]}],
                    "temperature": temperature,
                    "top_p": 1.0,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort},
                }
                resp_json = None
                for attempt in range(3):
                    try:
                        r = await client.post(f"{server.rstrip('/')}/v1/chat/completions", json=payload, timeout=7200.0)
                        if r.status_code == 200:
                            resp_json = r.json()
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(2.0 * (attempt + 1))

                if resp_json is None:
                    rec = {
                        "sample_key": it["sample_key"],
                        "record_id": it["record_id"],
                        "q_idx": it["q_idx"],
                        "epoch": it["epoch"],
                        "subdomain": it["subdomain"],
                        "gold": it["gold"],
                        "pred": None,
                        "correct": 0,
                        "finish_reason": "http_error",
                        "completion_tokens": 0,
                    }
                else:
                    ch = (resp_json.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    pred = extract_choice(str(msg.get("content") or ""))
                    rec = {
                        "sample_key": it["sample_key"],
                        "record_id": it["record_id"],
                        "q_idx": it["q_idx"],
                        "epoch": it["epoch"],
                        "subdomain": it["subdomain"],
                        "gold": it["gold"],
                        "pred": pred,
                        "correct": 1 if pred == it["gold"] else 0,
                        "finish_reason": ch.get("finish_reason"),
                        "completion_tokens": int((resp_json.get("usage") or {}).get("completion_tokens") or 0),
                    }
                async with lock:
                    with samples_p.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    completed.append(rec)
                    n_done = len(completed)
                    if n_done % 25 == 0 or n_done == len(items):
                        acc = 100.0 * sum(x["correct"] for x in completed) / max(1, n_done)
                        med_t = statistics.median(x["completion_tokens"] for x in completed)
                        print(f"[gpqa-{arm}] {n_done}/{len(items)} ({acc:.2f}% acc, median_tok={med_t:.0f})", flush=True)

        await asyncio.gather(*(_worker(it) for it in todo))

    mf_items = Scorer.load_metadata()
    report = Scorer.score_single(samples_p, mf_items)
    (out_dir / "domain_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def run_self_test() -> None:
    assert extract_choice("Step 1... Therefore\nAnswer: C") == "C"
    assert extract_choice("Final result: \\boxed{B}") == "B"
    assert extract_choice("No valid option selected.") is None
    print("[eval_gpqa_diamond] self-test PASSED (answer-choice extractor verified).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate GPQA Diamond (official Rein et al. domains) against an OpenAI endpoint.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    ap.add_argument("--arm", default="exam_reflex_1pass")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    out_dir = args.out or (REPO_ROOT / "runs" / f"gpqa_diamond_{args.arm}")
    asyncio.run(run_eval(args.server, args.arm, out_dir, model=args.model, epochs=args.epochs, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
