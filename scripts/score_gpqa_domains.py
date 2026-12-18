#!/usr/bin/env python3
"""Official Rein et al. `GPQA Diamond` Domain & Subdomain Paired Scorer (Zero External Dependencies).

Scores single-epoch (`198` Qs) or multi-epoch (`4 × 198 = 792` Qs) `GPQA Diamond` runs strictly by
Rein et al.'s official `gpqa_diamond.csv` taxonomy (`High-level domain` and `Subdomain` columns —
zero custom/invented buckets):

  Official `High-level domain` (`198` questions):
    - `Chemistry` (`93` Qs): Organic Chemistry (`72`), Chemistry (general) (`20`), Inorganic Chemistry (`1`)
    - `Physics`   (`86` Qs): Quantum Mechanics (`25`), Physics (general) (`19`), High-energy particle physics (`14`),
                             Astrophysics (`13`), Relativistic Mechanics (`7`), Electromagnetism and Photonics (`6`),
                             Condensed Matter Physics (`1`), Optics and Acoustics (`1`)
    - `Biology`   (`19` Qs): Molecular Biology (`15`), Genetics (`4`)

Usage:
  python3 scripts/score_gpqa_domains.py --self-test
  python3 scripts/score_gpqa_domains.py --paired \
    receipts/stock_1214/gpqa_diamond_4epoch_outcomes.jsonl \
    receipts/tiny_erc1_1214/gpqa_diamond_4epoch_outcomes.jsonl
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA_JSON = REPO_ROOT / "data" / "gpqa_diamond_metadata.json"
DEFAULT_STOCK_1214 = REPO_ROOT / "receipts" / "stock_1214" / "gpqa_diamond_4epoch_outcomes.jsonl"
DEFAULT_TINY_ERC1 = REPO_ROOT / "receipts" / "tiny_erc1_1214" / "gpqa_diamond_4epoch_outcomes.jsonl"

EXPECTED_DOMAIN_COUNTS = {"Chemistry": 93, "Physics": 86, "Biology": 19}
EXPECTED_SUBDOMAIN_COUNTS = {
    "Organic Chemistry": 72,
    "Quantum Mechanics": 25,
    "Chemistry (general)": 20,
    "Physics (general)": 19,
    "Molecular Biology": 15,
    "High-energy particle physics": 14,
    "Astrophysics": 13,
    "Relativistic Mechanics": 7,
    "Electromagnetism and Photonics": 6,
    "Genetics": 4,
    "Condensed Matter Physics": 1,
    "Inorganic Chemistry": 1,
    "Optics and Acoustics": 1,
}


def load_metadata(meta_path: Path = METADATA_JSON) -> list[dict[str, Any]]:
    doc = json.loads(meta_path.read_text(encoding="utf-8"))
    items = sorted(doc["items"], key=lambda x: int(x["q_idx"]))
    assert len(items) == 198, f"Expected 198 GPQA Diamond items, got {len(items)}"
    dom_counts: dict[str, int] = defaultdict(int)
    sub_counts: dict[str, int] = defaultdict(int)
    for idx, it in enumerate(items):
        assert int(it["q_idx"]) == idx, f"Non-contiguous q_idx at {idx}: {it}"
        dom_counts[it["high_level_domain"]] += 1
        sub_counts[it["subdomain"]] += 1
    assert dict(dom_counts) == EXPECTED_DOMAIN_COUNTS, f"Domain count mismatch: {dict(dom_counts)}"
    assert dict(sub_counts) == EXPECTED_SUBDOMAIN_COUNTS, f"Subdomain count mismatch: {dict(sub_counts)}"
    return items


def load_outcomes(jsonl_path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows.append(
                {
                    "epoch": int(r.get("epoch", 0)),
                    "q_idx": int(r["q_idx"] if r.get("q_idx") is not None else r["idx"]),
                    "correct": bool(r["correct"]),
                    "completion_tokens": int(r.get("completion_tokens") or 0),
                }
            )
    rows.sort(key=lambda r: (r["epoch"], r["q_idx"]))
    return rows


def exact_two_sided_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _summarize_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["correct"])
    toks = [r["completion_tokens"] for r in rows]
    by_q: dict[int, list[int]] = defaultdict(list)
    for r in rows:
        by_q[r["q_idx"]].append(1 if r["correct"] else 0)
    epochs = len(rows) // max(1, len(by_q))
    q_means = [sum(v) / len(v) for v in by_q.values()]
    if len(q_means) > 1:
        m = sum(q_means) / len(q_means)
        var = sum((x - m) ** 2 for x in q_means) / (len(q_means) * (len(q_means) - 1))
        se_pct = round(100.0 * math.sqrt(var), 2)
    else:
        se_pct = 0.0
    out: dict[str, Any] = {
        "questions": len(by_q),
        "samples": n,
        "passed": passed,
        "accuracy_pct": round(100.0 * passed / max(1, n), 2),
        "cluster_stderr_pct": se_pct,
        "mean_tokens": round(float(statistics.mean(toks)), 1) if toks else 0.0,
        "median_tokens": round(float(statistics.median(toks)), 1) if toks else 0.0,
    }
    if epochs > 1 and all(len(v) == epochs for v in by_q.values()):
        out[f"pass_count_histogram_0_to_{epochs}"] = {
            str(k): sum(1 for v in by_q.values() if sum(v) == k) for k in range(epochs + 1)
        }
    return out


def score_single(outcomes_jsonl: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    rows = load_outcomes(outcomes_jsonl)
    meta = {int(it["q_idx"]): it for it in items}
    by_domain = {}
    for dom in ("Physics", "Chemistry", "Biology"):
        by_domain[dom] = _summarize_slice([r for r in rows if meta[r["q_idx"]]["high_level_domain"] == dom])
    by_sub = {}
    for sub in sorted(EXPECTED_SUBDOMAIN_COUNTS, key=lambda s: (-EXPECTED_SUBDOMAIN_COUNTS[s], s)):
        by_sub[sub] = _summarize_slice([r for r in rows if meta[r["q_idx"]]["subdomain"] == sub])
    return {
        "file": str(outcomes_jsonl.relative_to(REPO_ROOT) if outcomes_jsonl.is_relative_to(REPO_ROOT) else outcomes_jsonl),
        "overall": _summarize_slice(rows),
        "by_high_level_domain": by_domain,
        "by_subdomain": by_sub,
    }


def score_paired(
    ref_jsonl: Path,
    cand_jsonl: Path,
    items: list[dict[str, Any]],
    bootstrap_iters: int = 4000,
) -> dict[str, Any]:
    ref_rows = load_outcomes(ref_jsonl)
    cand_rows = load_outcomes(cand_jsonl)
    ref_map = {(r["epoch"], r["q_idx"]): r for r in ref_rows}
    cand_map = {(r["epoch"], r["q_idx"]): r for r in cand_rows}
    assert set(ref_map) == set(cand_map), "Reference and candidate (epoch, q_idx) keys must match 1:1"
    keys = sorted(ref_map)
    meta = {int(it["q_idx"]): it for it in items}

    wins = sum(1 for k in keys if cand_map[k]["correct"] and not ref_map[k]["correct"])
    losses = sum(1 for k in keys if (not cand_map[k]["correct"]) and ref_map[k]["correct"])
    p_val = exact_two_sided_mcnemar_p(wins, losses)

    q_deltas: dict[int, list[float]] = defaultdict(list)
    for k in keys:
        q_deltas[k[1]].append((1.0 if cand_map[k]["correct"] else 0.0) - (1.0 if ref_map[k]["correct"] else 0.0))
    q_ids = sorted(q_deltas)
    q_mean_delta = {qi: sum(vals) / len(vals) for qi, vals in q_deltas.items()}
    rng = random.Random(20261218)
    boots = sorted(
        100.0 * sum(q_mean_delta[rng.choice(q_ids)] for _ in range(len(q_ids))) / len(q_ids)
        for _ in range(bootstrap_iters)
    )
    lo_idx = int(0.025 * bootstrap_iters)
    hi_idx = int(0.975 * bootstrap_iters)

    def _pair_slice(pred: Any) -> dict[str, Any]:
        r_sub = [ref_map[k] for k in keys if pred(k[1])]
        c_sub = [cand_map[k] for k in keys if pred(k[1])]
        rs = _summarize_slice(r_sub)
        cs = _summarize_slice(c_sub)
        w_s = sum(1 for k in keys if pred(k[1]) and cand_map[k]["correct"] and not ref_map[k]["correct"])
        l_s = sum(1 for k in keys if pred(k[1]) and (not cand_map[k]["correct"]) and ref_map[k]["correct"])
        return {
            "questions": cs["questions"],
            "samples": cs["samples"],
            "reference": rs,
            "candidate": cs,
            "delta_accuracy_pp": round(100.0 * (cs["passed"] - rs["passed"]) / max(1, cs["samples"]), 2),
            "net_sample_wins": cs["passed"] - rs["passed"],
            "discordant_wins_losses": [w_s, l_s],
        }

    overall_ref = _summarize_slice(ref_rows)
    overall_cand = _summarize_slice(cand_rows)
    by_dom = {
        dom: _pair_slice(lambda qi, d=dom: meta[qi]["high_level_domain"] == d)
        for dom in ("Physics", "Chemistry", "Biology")
    }
    by_sub = {
        sub: _pair_slice(lambda qi, s=sub: meta[qi]["subdomain"] == s)
        for sub in sorted(EXPECTED_SUBDOMAIN_COUNTS, key=lambda s: (-EXPECTED_SUBDOMAIN_COUNTS[s], s))
    }

    return {
        "paired_samples": len(keys),
        "paired_questions": len(q_ids),
        "reference_file": str(ref_jsonl.relative_to(REPO_ROOT) if ref_jsonl.is_relative_to(REPO_ROOT) else ref_jsonl),
        "candidate_file": str(cand_jsonl.relative_to(REPO_ROOT) if cand_jsonl.is_relative_to(REPO_ROOT) else cand_jsonl),
        "overall": {
            "reference": overall_ref,
            "candidate": overall_cand,
            "delta_accuracy_pp": round(100.0 * (overall_cand["passed"] - overall_ref["passed"]) / len(keys), 2),
            "delta_accuracy_cluster_95ci_pp": [round(boots[lo_idx], 2), round(boots[hi_idx], 2)],
            "delta_mean_tokens_pct": round(
                100.0 * (overall_cand["mean_tokens"] - overall_ref["mean_tokens"]) / max(1.0, overall_ref["mean_tokens"]),
                2,
            ),
            "mcnemar_paired_samples": {
                "candidate_win_reference_lose": wins,
                "candidate_lose_reference_win": losses,
                "net_wins": wins - losses,
                "exact_two_sided_p": round(p_val, 6),
            },
        },
        "by_high_level_domain": by_dom,
        "by_subdomain": by_sub,
    }


def run_self_test() -> None:
    items = load_metadata()
    res = score_paired(DEFAULT_STOCK_1214, DEFAULT_TINY_ERC1, items)
    ov = res["overall"]
    assert res["paired_samples"] == 792 and res["paired_questions"] == 198
    assert ov["reference"]["passed"] == 710 and ov["reference"]["accuracy_pct"] == 89.65
    assert ov["candidate"]["passed"] == 729 and ov["candidate"]["accuracy_pct"] == 92.05
    assert ov["delta_accuracy_pp"] == 2.40
    assert ov["mcnemar_paired_samples"]["candidate_win_reference_lose"] == 30
    assert ov["mcnemar_paired_samples"]["candidate_lose_reference_win"] == 11
    assert ov["mcnemar_paired_samples"]["exact_two_sided_p"] == 0.004324
    assert ov["candidate"]["pass_count_histogram_0_to_4"]["4"] == 175
    assert ov["reference"]["pass_count_histogram_0_to_4"]["4"] == 162

    # Verify official High-level domains & exact 72-question Organic Chemistry count (4 * 72 = 288)
    assert res["by_high_level_domain"]["Physics"]["candidate"]["passed"] == 329
    assert res["by_high_level_domain"]["Chemistry"]["candidate"]["passed"] == 336
    assert res["by_high_level_domain"]["Biology"]["candidate"]["passed"] == 64
    org = res["by_subdomain"]["Organic Chemistry"]
    assert org["questions"] == 72 and org["samples"] == 288
    assert org["reference"]["passed"] == 249 and org["candidate"]["passed"] == 261
    assert org["delta_accuracy_pp"] == 4.17
    qm = res["by_subdomain"]["Quantum Mechanics"]
    assert qm["samples"] == 100 and qm["candidate"]["passed"] == 100
    mb = res["by_subdomain"]["Molecular Biology"]
    assert mb["samples"] == 60 and mb["reference"]["passed"] == 47 and mb["candidate"]["passed"] == 52
    print("[score_gpqa_domains] self-test PASSED (792-pair TinyERC1 vs Stock 1214 & all 13 official subdomains verified).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score GPQA Diamond outcomes by official Rein et al. domains & subdomains.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--paired", type=Path, nargs=2, metavar=("REFERENCE_JSONL", "CANDIDATE_JSONL"))
    ap.add_argument("--outcomes", type=Path, nargs="*", default=[])
    ap.add_argument("--write-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    items = load_metadata()
    if args.paired:
        out = score_paired(args.paired[0], args.paired[1], items)
    elif args.outcomes:
        out = {"runs": [score_single(p, items) for p in args.outcomes]}
    else:
        out = score_paired(DEFAULT_STOCK_1214, DEFAULT_TINY_ERC1, items)

    txt = json.dumps(out, indent=2) + "\n"
    if args.write_json is not None:
        args.write_json.write_text(txt, encoding="utf-8")
    print(txt, end="")


if __name__ == "__main__":
    main()
