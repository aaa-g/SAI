#!/usr/bin/env python3
"""Evaluate SAI's local neural LM on downloaded SOTA benchmarks and log CU.

Saves named benchmark entries to `sota_benchmarks/results.json`, including:
  - Run name
  - Per-benchmark scores and macro average
  - Compute Units (CU) and decode tokens/s measured at run time

Usage:
    python run_benchmarks.py --name "SmolLM2-135M-int8-baseline"
    python run_benchmarks.py --name "my-opt" --limit 50 --backend c
    python run_benchmarks.py --list
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

from sai.compute import ComputeTracker
from sai.neural import Runner

BENCH_DIR = Path(__file__).resolve().parent / "sota_benchmarks"
RESULTS_PATH = BENCH_DIR / "results.json"
DEFAULT_ORDER = [
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "mmlu",
    "winogrande",
    "boolq",
    "gsm8k",
]
LETTERS = ("A", "B", "C", "D", "E")
Q20 = float(1 << 20)


def _log_softmax_target(scores, target_id):
    """Exact log-softmax probability of `target_id` from Q20 integer logits."""
    peak = max(scores)
    shifted = [(s - peak) / Q20 for s in scores]
    # Sum exp in float64 (safe since shifted <= 0)
    log_z = math.log(sum(math.exp(v) for v in shifted))
    return shifted[target_id] - log_z


def _eval_mc_qa(runner, items):
    """Single-pass multiple-choice evaluation (ARC-Easy, ARC-Challenge, MMLU)."""
    tok = runner.tokenizer
    model = runner.model
    letter_ids = [tok.encode(" " + ch)[0] for ch in LETTERS]

    correct = 0
    for item in items:
        choices = item["choices"]
        lines = [f"Question: {item['question']}"]
        for i, ch_text in enumerate(choices):
            lines.append(f"{LETTERS[i]}. {ch_text}")
        lines.append("Answer:")
        prompt_ids = tok.encode("\n".join(lines))

        model.reset()
        for tid in prompt_ids:
            model.step(tid)
        scores = model.scores()

        k = min(len(choices), len(letter_ids))
        pred = max(range(k), key=lambda i: scores[letter_ids[i]])
        if pred == item["answer_index"]:
            correct += 1
    return correct, len(items), "acc"


def _eval_bool_qa(runner, items):
    """Single-pass Yes/No reading comprehension evaluation (BoolQ)."""
    tok = runner.tokenizer
    model = runner.model
    no_id = tok.encode(" No")[0]
    yes_id = tok.encode(" Yes")[0]

    correct = 0
    for item in items:
        prompt = (
            f"Passage: {item['passage']}\n"
            f"Question: {item['question']}?\n"
            f"Answer (Yes or No):"
        )
        prompt_ids = tok.encode(prompt)

        model.reset()
        for tid in prompt_ids:
            model.step(tid)
        scores = model.scores()

        pred = 1 if scores[yes_id] > scores[no_id] else 0
        if pred == item["answer_index"]:
            correct += 1
    return correct, len(items), "acc"


def _eval_mc_continuation(runner, items):
    """Length-normalized continuation log-likelihood (HellaSwag, WinoGrande)."""
    tok = runner.tokenizer
    model = runner.model

    correct = 0
    for item in items:
        prompt_ids = tok.encode(item["prompt"])
        best_idx = 0
        best_score = -1e18

        for idx, choice in enumerate(item["choices"]):
            cont_ids = tok.encode(" " + choice)
            if not cont_ids:
                continue
            model.reset()
            for tid in prompt_ids:
                model.step(tid)
            logprob = 0.0
            for j, tid in enumerate(cont_ids):
                scores = model.scores()
                logprob += _log_softmax_target(scores, tid)
                if j + 1 < len(cont_ids):
                    model.step(tid)
            # Standard acc_norm: normalize by character length of completion
            norm_score = logprob / max(1, len(choice))
            if norm_score > best_score:
                best_score = norm_score
                best_idx = idx

        if best_idx == item["answer_index"]:
            correct += 1
    return correct, len(items), "acc_norm"


def _extract_number(text):
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    return nums[-1].replace(",", "")


def _numbers_equal(pred_str, gold_str):
    if pred_str is None:
        return False
    try:
        return abs(float(pred_str) - float(gold_str)) < 1e-6
    except ValueError:
        return pred_str.strip() == gold_str.strip()


def _eval_math_gen(runner, items, mode="deterministic", max_tokens=96):
    """Generative exact-match evaluation for GSM8K."""
    correct = 0
    for item in items:
        prompt = (
            "Solve the math problem step by step and write the final numeric "
            "answer after ####.\n\n"
            f"Question: {item['question']}"
        )
        reply = runner.reply([("user", prompt)], count=max_tokens, mode=mode)
        pred = _extract_number(reply)
        if _numbers_equal(pred, item["answer"]):
            correct += 1
    return correct, len(items), "exact_match"


def _load_jsonl(path, limit):
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def _load_results():
    if not RESULTS_PATH.is_file():
        return []
    return json.loads(RESULTS_PATH.read_text("utf-8"))


def _save_entry(entry, append=False):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    entries = _load_results()
    if not append:
        entries = [e for e in entries if e.get("name") != entry["name"]]
    entries.append(entry)
    RESULTS_PATH.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def _print_table(entries):
    if not entries:
        print("No saved benchmark runs found.")
        return
    bench_names = []
    for e in entries:
        for b in e.get("scores", {}):
            if b not in bench_names:
                bench_names.append(b)

    header = ["Name", "CU", "Decode"] + bench_names + ["Avg"]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---"] * len(header)) + " |")
    for e in entries:
        cu_str = f"{e['cu']:.2f} CU" if e.get("cu") is not None else "N/A"
        tps_str = f"{e['decode_tps']:.2f} tok/s" if e.get("decode_tps") is not None else "N/A"
        row = [e["name"], cu_str, tps_str]
        for b in bench_names:
            sc = e.get("scores", {}).get(b)
            row.append(f"{sc['accuracy']:.1f}%" if sc else "—")
        row.append(f"{e['average_score']:.1f}%")
        print("| " + " | ".join(row) + " |")


def main():
    parser = argparse.ArgumentParser(
        description="Run SOTA benchmarks on SAI's local neural LM and record CU."
    )
    parser.add_argument("--name", default="baseline", help="Label to save this run under.")
    parser.add_argument("--backend", choices=["auto", "c", "python"], default="auto")
    parser.add_argument("--mode", choices=["deterministic", "random"], default="deterministic")
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Items to evaluate per benchmark (default: 50; 0 = all downloaded).",
    )
    parser.add_argument(
        "--gsm8k-limit",
        type=int,
        default=20,
        help="Items to evaluate for generative GSM8K (default: 20; 0 = use --limit).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=DEFAULT_ORDER,
        help="Run only specific benchmark(s).",
    )
    parser.add_argument("--append", action="store_true", help="Append even if --name already exists.")
    parser.add_argument("--list", action="store_true", help="Print saved benchmark runs and exit.")
    args = parser.parse_args()

    if args.list:
        _print_table(_load_results())
        return

    selected = args.only or [b for b in DEFAULT_ORDER if (BENCH_DIR / f"{b}.jsonl").is_file()]
    if not selected:
        sys.exit("No benchmarks found in sota_benchmarks/. Run `python get_benchmarks.py` first.")

    runner = Runner(args.backend, lambda msg: print(f"[neural] {msg}", file=sys.stderr, flush=True))
    runner.load()

    # Measure Compute Units (CU) via SAI's built-in ComputeTracker
    print("[benchmark] Measuring Compute Units (CU)...", flush=True)
    cu_run = runner.benchmark()
    tracker = ComputeTracker()
    cu_units, baseline_tps, is_baseline = tracker.record(cu_run, label=args.name)
    cu_val = round(cu_units, 4) if cu_units is not None else None
    print(
        f"[benchmark] Backend={cu_run.backend.upper()} | "
        f"Decode={cu_run.tokens_per_second:.2f} tok/s | "
        f"CU={cu_val if cu_val is not None else 'N/A'}"
        + (" (baseline set)" if is_baseline else f" (baseline {baseline_tps:.2f} tok/s)"),
        flush=True,
    )

    scores = {}
    for name in selected:
        path = BENCH_DIR / f"{name}.jsonl"
        if not path.is_file():
            print(f"[benchmark] Skipping missing {path}", flush=True)
            continue

        cap = args.gsm8k_limit if (name == "gsm8k" and args.gsm8k_limit > 0) else args.limit
        items = _load_jsonl(path, cap)
        kind = items[0]["kind"] if items else ""
        t0 = perf_counter()

        print(f"[benchmark] Running {name} ({len(items)} items, {kind})...", flush=True)
        if kind == "mc_qa":
            correct, total, metric = _eval_mc_qa(runner, items)
        elif kind == "bool_qa":
            correct, total, metric = _eval_bool_qa(runner, items)
        elif kind == "mc_continuation":
            correct, total, metric = _eval_mc_continuation(runner, items)
        elif kind == "math_gen":
            correct, total, metric = _eval_math_gen(runner, items, mode=args.mode)
        else:
            raise ValueError(f"Unknown benchmark kind: {kind}")

        elapsed = perf_counter() - t0
        acc = (100.0 * correct / total) if total else 0.0
        scores[name] = {
            "accuracy": round(acc, 2),
            "correct": correct,
            "total": total,
            "metric": metric,
            "seconds": round(elapsed, 2),
        }
        print(
            f"  -> {name}: {acc:.2f}% ({correct}/{total}, {metric}) in {elapsed:.1f}s",
            flush=True,
        )

    avg = round(sum(s["accuracy"] for s in scores.values()) / max(1, len(scores)), 2)
    entry = {
        "name": args.name,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": cu_run.backend,
        "mode": args.mode,
        "cu": round(cu_val, 2) if cu_val is not None else None,
        "decode_tps": round(cu_run.tokens_per_second, 2) if cu_run.tokens_per_second else None,
        "baseline_tps": round(baseline_tps, 2) if baseline_tps else None,
        "prefill_seconds": round(cu_run.prefill_seconds, 3),
        "average_score": avg,
        "scores": scores,
    }
    _save_entry(entry, append=args.append)

    print("\n[benchmark] Saved results to sota_benchmarks/results.json\n")
    _print_table(_load_results())


if __name__ == "__main__":
    main()
