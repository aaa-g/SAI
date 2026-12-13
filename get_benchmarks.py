#!/usr/bin/env python3
"""Download free, open-access SOTA small-LM benchmarks into sota_benchmarks/.

Uses only the Python standard library (no pip packages required) via the
HuggingFace Datasets Server HTTP API. All items are normalized into a clean
JSONL schema so evaluation scripts stay simple, reproducible, and fast.

Usage:
    python get_benchmarks.py              # download 200 stratified items/benchmark
    python get_benchmarks.py --limit 500  # custom cap per benchmark
    python get_benchmarks.py --only hellaswag arc_easy gsm8k
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

OUT_DIR = Path(__file__).resolve().parent / "sota_benchmarks"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "SAI-SOTA-Benchmarks/1.0"

BENCHMARKS = {
    "hellaswag": {
        "dataset": "Rowan/hellaswag",
        "config": "default",
        "split": "validation",
        "kind": "mc_continuation",
        "description": "Commonsense NLI sentence completion (4-way)",
        "license": "MIT",
    },
    "arc_easy": {
        "dataset": "allenai/ai2_arc",
        "config": "ARC-Easy",
        "split": "test",
        "kind": "mc_qa",
        "description": "Grade-school science multiple-choice (Easy)",
        "license": "CC-BY-SA-4.0",
    },
    "arc_challenge": {
        "dataset": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "split": "test",
        "kind": "mc_qa",
        "description": "Grade-school science multiple-choice (Challenge)",
        "license": "CC-BY-SA-4.0",
    },
    "mmlu": {
        "dataset": "cais/mmlu",
        "config": "all",
        "split": "test",
        "kind": "mc_qa",
        "description": "Massive Multitask Language Understanding (57 subjects)",
        "license": "MIT",
    },
    "winogrande": {
        "dataset": "allenai/winogrande",
        "config": "winogrande_xl",
        "split": "validation",
        "kind": "mc_continuation",
        "description": "Commonsense pronoun resolution (2-way)",
        "license": "Apache-2.0",
    },
    "boolq": {
        "dataset": "google/boolq",
        "config": "default",
        "split": "validation",
        "kind": "bool_qa",
        "description": "Reading comprehension Yes/No questions",
        "license": "CC-BY-SA-3.0",
    },
    "gsm8k": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "kind": "math_gen",
        "description": "Grade-school math word problems (exact numeric match)",
        "license": "MIT",
    },
}


def _fetch_json(url, retries=4):
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def _fetch_page(dataset, config, split, offset, length):
    params = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    return _fetch_json(f"{HF_ROWS_URL}?{params}")


def _normalize_row(name, row):
    if name == "hellaswag":
        label = int(row["label"]) if str(row.get("label", "")).isdigit() else -1
        if label < 0:
            return None
        ctx = (row.get("ctx") or f"{row.get('ctx_a', '')} {row.get('ctx_b', '')}").strip()
        return {
            "id": str(row.get("ind", "")),
            "kind": "mc_continuation",
            "prompt": ctx,
            "choices": [e.strip() for e in row["endings"]],
            "answer_index": label,
        }

    if name in ("arc_easy", "arc_challenge"):
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        key = str(row["answerKey"]).strip()
        if key not in labels:
            return None
        return {
            "id": str(row.get("id", "")),
            "kind": "mc_qa",
            "question": row["question"].strip(),
            "choices": [t.strip() for t in texts],
            "answer_index": labels.index(key),
        }

    if name == "mmlu":
        return {
            "id": f"mmlu_{row.get('subject', 'general')}",
            "kind": "mc_qa",
            "subject": row.get("subject", ""),
            "question": row["question"].strip(),
            "choices": [str(c).strip() for c in row["choices"]],
            "answer_index": int(row["answer"]),
        }

    if name == "winogrande":
        ans = str(row.get("answer", "")).strip()
        if ans not in ("1", "2"):
            return None
        sentence = row["sentence"]
        if "_" not in sentence:
            return None
        prefix, suffix = sentence.split("_", 1)
        return {
            "id": f"wg_{hashlib.md5(sentence.encode()).hexdigest()[:8]}",
            "kind": "mc_continuation",
            "prompt": prefix.rstrip(),
            "choices": [
                (row["option1"].strip() + suffix).strip(),
                (row["option2"].strip() + suffix).strip(),
            ],
            "answer_index": int(ans) - 1,
        }

    if name == "boolq":
        return {
            "id": f"boolq_{hashlib.md5(row['question'].encode()).hexdigest()[:8]}",
            "kind": "bool_qa",
            "passage": row["passage"].strip()[:900],
            "question": row["question"].strip(),
            "choices": ["No", "Yes"],
            "answer_index": 1 if bool(row["answer"]) else 0,
        }

    if name == "gsm8k":
        raw_ans = row["answer"]
        m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", raw_ans)
        if not m:
            return None
        target = m.group(1).replace(",", "")
        return {
            "id": f"gsm8k_{hashlib.md5(row['question'].encode()).hexdigest()[:8]}",
            "kind": "math_gen",
            "question": row["question"].strip(),
            "answer": target,
        }

    return None


def download_benchmark(name, spec, limit):
    """Download up to `limit` items evenly strided across the full split."""
    probe = _fetch_page(spec["dataset"], spec["config"], spec["split"], 0, 1)
    total = int(probe.get("num_rows_total", 0))
    target_count = total if limit <= 0 else min(limit, total)

    items = []
    if target_count <= 0:
        return items, total

    # Stride evenly across the dataset (crucial for MMLU so all 57 subjects are covered)
    if target_count < total and total > 100:
        batch_size = min(20, target_count)
        num_batches = max(1, (target_count + batch_size - 1) // batch_size)
        step = max(batch_size, (total - batch_size) // max(1, num_batches - 1)) if num_batches > 1 else 0
        offsets = [min(total - batch_size, i * step) for i in range(num_batches)]
    else:
        batch_size = 100
        offsets = list(range(0, target_count, batch_size))

    for offset in offsets:
        need = min(batch_size, target_count - len(items))
        if need <= 0:
            break
        page = _fetch_page(spec["dataset"], spec["config"], spec["split"], offset, need)
        for wrapped in page.get("rows", []):
            norm = _normalize_row(name, wrapped["row"])
            if norm is not None:
                items.append(norm)
            if len(items) >= target_count:
                break

    return items, total


def main():
    parser = argparse.ArgumentParser(
        description="Download top free SOTA small-LM benchmarks into sota_benchmarks/."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Max items per benchmark (0 = full split, default: 200 stratified).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(BENCHMARKS.keys()),
        help="Download only the specified benchmark(s).",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = args.only or list(BENCHMARKS.keys())

    manifest_path = OUT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.is_file() else {"benchmarks": {}}
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for name in selected:
        spec = BENCHMARKS[name]
        print(f"[get_benchmarks] Downloading {name} ({spec['dataset']} / {spec['split']})...", flush=True)
        items, total = download_benchmark(name, spec, args.limit)
        out_file = OUT_DIR / f"{name}.jsonl"
        payload = "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n"
        out_file.write_text(payload, encoding="utf-8")
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        manifest["benchmarks"][name] = {
            **spec,
            "file": out_file.name,
            "count": len(items),
            "split_total": total,
            "sha256": digest,
        }
        print(f"  -> saved {len(items)}/{total} items to {out_file.name} (sha256:{digest})", flush=True)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[get_benchmarks] Done. Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
