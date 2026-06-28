"""Summarize repair performance by error type across model result files.

The script groups records by ``major_error_type``, counts the total and accepted
samples in each group, calculates acceptance rates, and writes both a console
table and a JSON summary report.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def load_records(file_path: Path) -> List[Dict[str, Any]]:
    """Load records from a JSON list file or a JSONL file."""
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    # Result files in this project may use a .jsonl suffix while storing a JSON list.
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            return [obj]
    except json.JSONDecodeError:
        pass

    # Fallback to strict JSONL: one JSON object per line.
    records: List[Dict[str, Any]] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc}") from exc
        if isinstance(item, dict):
            records.append(item)
    return records


def normalize_major_type(value: Any) -> str:
    s = str(value).strip() if value is not None else ""
    return s if s else "__UNKNOWN__"


def accept_to_int(value: Any) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        return 1 if value != 0 else 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        return 1 if lowered in {"1", "true", "yes", "y"} else 0
    return 0


def build_major_stats(
    records: List[Dict[str, Any]],
    major_key: str,
    accept_key: str,
) -> Dict[str, Dict[str, float]]:
    """Aggregate total and accepted counts for each major error type."""
    stats = defaultdict(lambda: {"total_count": 0, "accept_count": 0})

    for item in records:
        major = normalize_major_type(item.get(major_key))
        stats[major]["total_count"] += 1
        stats[major]["accept_count"] += accept_to_int(item.get(accept_key, False))

    result: Dict[str, Dict[str, float]] = {}
    for major, values in stats.items():
        total = int(values["total_count"])
        accept_count = int(values["accept_count"])
        accept_rate = (accept_count / total) if total > 0 else 0.0
        result[major] = {
            "total_count": total,
            "accept_count": accept_count,
            "avg_score": accept_rate,
        }
    return result


def format_rate(value: float) -> str:
    return f"{value:.4f}"


def print_table(
    rows: List[Dict[str, Any]],
    title: str,
) -> None:
    print(f"\n===== {title} =====")
    header = (
        f"{'major_error_type':30} "
        f"{'accept/total':22} {'avg_score':10}"
    )
    print(header)
    print("-" * len(header))

    for row in rows:
        major = row["major_error_type"]
        ratio = f"{row['accept_count']}/{row['total_count']}"
        print(
            f"{major:30} "
            f"{ratio:22} {format_rate(row['avg_score']):10}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute accept counts and accept rates by major_error_type for multiple DebugEval result files."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=[
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-Output/code_repair/cot/answer_cot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-decomo-100-Output/code_repair/cot/answer_cot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-Output/code_repair/zero_shot/answer_zero_shot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-decomo-100-Output/code_repair/zero_shot/answer_zero_shot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-7B-Instruct-Output/code_repair/cot/answer_cot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-7B-Instruct-decomo-Output/code_repair/cot/answer_cot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-7B-Instruct-Output/code_repair/zero_shot/answer_zero_shot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-7B-Instruct-decomo-Output/code_repair/zero_shot/answer_zero_shot.jsonl",
        ],
        help="List of result files to analyze.",
    )
    parser.add_argument("--major-key", default="major_error_type", help="Field name for the major error type.")
    parser.add_argument("--accept-key", default="accept", help="Field name for the accept flag.")
    parser.add_argument(
        "--output-json",
        default="./major_error_type_statistic.json",
        help="Path to the output statistics JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    per_file_results: List[Dict[str, Any]] = []
    for file_str in args.files:
        file_path = Path(file_str)
        records = load_records(file_path)
        stats = build_major_stats(records, args.major_key, args.accept_key)
        rows = []
        for major in sorted(stats.keys()):
            row = {
                "major_error_type": major,
                "total_count": stats[major]["total_count"],
                "accept_count": stats[major]["accept_count"],
                "avg_score": stats[major]["avg_score"],
            }
            rows.append(row)

        print(f"Loaded file: {file_path}; records: {len(records)}")
        print_table(rows, title=str(file_path))

        per_file_results.append(
            {
                "file": str(file_path),
                "record_count": len(records),
                "rows": rows,
            }
        )

    output = {
        "major_key": args.major_key,
        "accept_key": args.accept_key,
        "results": per_file_results,
    }
    output_path = Path(args.output_json)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nStatistics written to: {output_path}")


if __name__ == "__main__":
    main()
