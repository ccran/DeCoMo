"""Measure code differences between DebugEval completions and reference repairs.

The script extracts code from answer tags or code fences, matches source samples
by ``question_id`` and ``language``, verifies the buggy code, and calculates
line-level edit distances. It outputs detailed rows, per-file summaries, and
pairwise comparisons.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import editdistance


ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_PATTERN = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```", re.DOTALL)


def normalize_language(language: Any) -> str:
    if language is None:
        return ""
    return str(language).strip().lower()


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", "\n").strip()


def split_lines(text: str) -> List[str]:
    return text.split("\n")


def line_edit_distance(a: str, b: str) -> int:
    a_lines = split_lines(a)
    b_lines = split_lines(b)
    return editdistance.eval(a_lines, b_lines)


def extract_first_fenced_code(text: str) -> Optional[str]:
    match = CODE_FENCE_PATTERN.search(text)
    if not match:
        return None
    code = normalize_text(match.group(1))
    return code if code else None


def extract_completion_code(completion: Any, allow_plain_fallback: bool) -> Tuple[Optional[str], str]:
    """Extract the model answer from tagged or fenced completion text."""
    if completion is None:
        return None, "none"

    text = str(completion)

    answer_match = ANSWER_PATTERN.search(text)
    if answer_match:
        answer_body = answer_match.group(1).strip()

        answer_fenced = extract_first_fenced_code(answer_body)
        if answer_fenced:
            return answer_fenced, "answer_fence"

        answer_plain = normalize_text(answer_body)
        if answer_plain:
            return answer_plain, "answer_plain"

    full_fenced = extract_first_fenced_code(text)
    if full_fenced:
        return full_fenced, "full_fence"

    if allow_plain_fallback:
        full_plain = normalize_text(text)
        if full_plain:
            return full_plain, "full_plain"

    return None, "none"


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """Read source records from a strict JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL record at {path}:{line_no} is not an object")
            yield obj


def read_generated_json(path: Path) -> List[Dict[str, Any]]:
    """Read generated results stored as a JSON list."""
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"Generated file {path} must be a JSON list")

    result: List[Dict[str, Any]] = []
    for idx, item in enumerate(obj):
        if not isinstance(item, dict):
            raise ValueError(f"Generated item index {idx} in {path} is not an object")
        result.append(item)
    return result


def source_key(item: Dict[str, Any]) -> Tuple[str, str]:
    return str(item.get("question_id", "")).strip(), normalize_language(item.get("language"))


def safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def delta(b: Optional[float], a: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return b - a


@dataclass
class RowResult:
    generated_json: str
    index: int
    question_id: str
    language: str
    extract_mode: str
    source_found: bool
    buggy_code_match: Optional[bool]
    answer_extracted: bool
    distance_to_correct: Optional[int]
    normalized_distance: Optional[float]
    error: Optional[str]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute completion-vs-correct_code diff statistics.")
    parser.add_argument(
        "--source-jsonl",
        help="Path to source JSONL file",
        default="../eval/COAST/Data/DebugEval/eval/debugevalsuite_task3.jsonl",
    )
    parser.add_argument(
        "--generated-json",
        nargs="+",
        help="Path(s) to generated JSON list file(s)",
        default=[
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-decomo-100-Output/code_repair/zero_shot/answer_zero_shot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-Output/code_repair/zero_shot/answer_zero_shot.jsonl",
        ],
    )
    parser.add_argument(
        "--output-json",
        default="./diffstatistic_report_base.json",
        help="Path to output report JSON",
    )

    parser.add_argument(
        "--allow-plain-fallback",
        dest="allow_plain_fallback",
        action="store_true",
        help="Allow final full-plain fallback when no fenced code is found.",
    )
    parser.add_argument(
        "--no-plain-fallback",
        dest="allow_plain_fallback",
        action="store_false",
        help="Disable full-plain fallback and only use extracted fenced/plain answer content.",
    )
    parser.set_defaults(allow_plain_fallback=False)

    args = parser.parse_args()

    source_path = Path(args.source_jsonl)
    generated_paths = [Path(p) for p in args.generated_json]
    output_path = Path(args.output_json)

    source_index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for src in read_jsonl(source_path):
        key = source_key(src)
        if key in source_index:
            print(f"Warning: duplicate source key found and overwritten: {key}")
        source_index[key] = src
    print(f"source_index built with {len(source_index)} entries")

    all_rows: List[RowResult] = []
    per_file_summary: List[Dict[str, Any]] = []
    per_file_metric_maps: Dict[str, Dict[str, Dict[Tuple[str, str], float]]] = {}

    for generated_path in generated_paths:
        generated = read_generated_json(generated_path)

        completion_to_ground_truth_distance_values: List[int] = []
        buggy_to_completion_distance_values: List[int] = []
        buggy_to_ground_truth_distance_values: List[int] = []

        buggy_match_count = 0
        buggy_check_count = 0
        source_found_count = 0
        answer_extracted_count = 0

        extract_mode_counts: Dict[str, int] = {
            "answer_fence": 0,
            "answer_plain": 0,
            "full_fence": 0,
            "full_plain": 0,
            "none": 0,
        }

        completion_to_gt_map: Dict[Tuple[str, str], float] = {}
        buggy_to_completion_map: Dict[Tuple[str, str], float] = {}
        buggy_to_gt_map: Dict[Tuple[str, str], float] = {}
        repair_progress_map: Dict[Tuple[str, str], float] = {}

        for idx, item in enumerate(generated):
            qid, lang = source_key(item)
            src = source_index.get((qid, lang))
            source_found = src is not None
            if source_found:
                source_found_count += 1

            completion_code, extract_mode = extract_completion_code(
                item.get("completion").replace('correct_solution\n',''),
                allow_plain_fallback=args.allow_plain_fallback,
            )
            extract_mode_counts[extract_mode] = extract_mode_counts.get(extract_mode, 0) + 1

            answer_extracted = completion_code is not None
            if answer_extracted:
                answer_extracted_count += 1

            buggy_match: Optional[bool] = None
            distance: Optional[int] = None
            norm_distance: Optional[float] = None
            error: Optional[str] = None

            if not source_found:
                error = "source_not_found"
            else:
                src_buggy = normalize_text(src.get("buggy_code"))
                gen_buggy = normalize_text(item.get("buggy_code"))
                buggy_match = src_buggy == gen_buggy

                buggy_check_count += 1
                if buggy_match:
                    buggy_match_count += 1

                correct_code = normalize_text(src.get("correct_code"))
                buggy_to_ground_truth_distance = line_edit_distance(gen_buggy, correct_code)
                buggy_to_ground_truth_distance_values.append(buggy_to_ground_truth_distance)

                if not answer_extracted:
                    error = "completion_not_found"
                else:
                    completion_clean = normalize_text(completion_code)

                    distance = line_edit_distance(completion_clean, correct_code)
                    comp_line_count = len(split_lines(completion_clean))
                    correct_line_count = len(split_lines(correct_code))
                    max_line_count = max(comp_line_count, correct_line_count, 1)
                    norm_distance = distance / max_line_count

                    completion_to_ground_truth_distance_values.append(distance)
                    completion_to_gt_map[(qid, lang)] = float(distance)

                    buggy_to_completion_distance = line_edit_distance(gen_buggy, completion_clean)
                    buggy_to_completion_distance_values.append(buggy_to_completion_distance)
                    buggy_to_completion_map[(qid, lang)] = float(buggy_to_completion_distance)

                    buggy_to_gt_map[(qid, lang)] = float(buggy_to_ground_truth_distance)

                    repair_progress = (
                        (buggy_to_ground_truth_distance - distance)
                        / max(buggy_to_ground_truth_distance, 1)
                    )
                    repair_progress_map[(qid, lang)] = repair_progress

            all_rows.append(
                RowResult(
                    generated_json=str(generated_path),
                    index=idx,
                    question_id=qid,
                    language=lang,
                    extract_mode=extract_mode,
                    source_found=source_found,
                    buggy_code_match=buggy_match,
                    answer_extracted=answer_extracted,
                    distance_to_correct=distance,
                    normalized_distance=norm_distance,
                    error=error,
                )
            )

        per_file_metric_maps[str(generated_path)] = {
            "completion_to_ground_truth": completion_to_gt_map,
            "buggy_to_completion": buggy_to_completion_map,
            "buggy_to_ground_truth": buggy_to_gt_map,
            "repair_progress": repair_progress_map,
        }

        per_file_summary.append(
            {
                "generated_json": str(generated_path),
                "allow_plain_fallback": args.allow_plain_fallback,
                "generated_total": len(generated),
                "source_found_count": source_found_count,
                "source_found_rate": (source_found_count / len(generated)) if generated else 0.0,
                "answer_extracted_count": answer_extracted_count,
                "answer_extracted_rate": (answer_extracted_count / len(generated)) if generated else 0.0,
                "extract_mode_counts": extract_mode_counts,
                "buggy_check_count": buggy_check_count,
                "buggy_match_count": buggy_match_count,
                "buggy_match_rate": (buggy_match_count / buggy_check_count) if buggy_check_count else 0.0,
                "completion_to_ground_truth_distance_count": len(completion_to_ground_truth_distance_values),
                "completion_to_ground_truth_distance_avg": safe_mean([float(v) for v in completion_to_ground_truth_distance_values]),
                "completion_to_ground_truth_distance_min": min(completion_to_ground_truth_distance_values)
                if completion_to_ground_truth_distance_values else None,
                "completion_to_ground_truth_distance_max": max(completion_to_ground_truth_distance_values)
                if completion_to_ground_truth_distance_values else None,
                "buggy_to_completion_distance_count": len(buggy_to_completion_distance_values),
                "buggy_to_completion_distance_avg": safe_mean([float(v) for v in buggy_to_completion_distance_values]),
                "buggy_to_completion_distance_min": min(buggy_to_completion_distance_values)
                if buggy_to_completion_distance_values else None,
                "buggy_to_completion_distance_max": max(buggy_to_completion_distance_values)
                if buggy_to_completion_distance_values else None,
                "buggy_to_ground_truth_distance_count": len(buggy_to_ground_truth_distance_values),
                "buggy_to_ground_truth_distance_avg": safe_mean([float(v) for v in buggy_to_ground_truth_distance_values]),
                "buggy_to_ground_truth_distance_min": min(buggy_to_ground_truth_distance_values)
                if buggy_to_ground_truth_distance_values else None,
                "buggy_to_ground_truth_distance_max": max(buggy_to_ground_truth_distance_values)
                if buggy_to_ground_truth_distance_values else None,
            }
        )

    pairwise_common_subset: List[Dict[str, Any]] = []
    file_paths = list(per_file_metric_maps.keys())

    for i in range(len(file_paths)):
        for j in range(i + 1, len(file_paths)):
            file_a = file_paths[i]
            file_b = file_paths[j]

            pred_gt_a = per_file_metric_maps[file_a]["completion_to_ground_truth"]
            pred_gt_b = per_file_metric_maps[file_b]["completion_to_ground_truth"]
            buggy_pred_a = per_file_metric_maps[file_a]["buggy_to_completion"]
            buggy_pred_b = per_file_metric_maps[file_b]["buggy_to_completion"]
            buggy_gt_a = per_file_metric_maps[file_a]["buggy_to_ground_truth"]
            buggy_gt_b = per_file_metric_maps[file_b]["buggy_to_ground_truth"]
            repair_a = per_file_metric_maps[file_a]["repair_progress"]
            repair_b = per_file_metric_maps[file_b]["repair_progress"]

            common_keys = set(pred_gt_a.keys()) & set(pred_gt_b.keys())

            pred_gt_a_values = [pred_gt_a[k] for k in common_keys]
            pred_gt_b_values = [pred_gt_b[k] for k in common_keys]
            buggy_pred_a_values = [buggy_pred_a[k] for k in common_keys if k in buggy_pred_a]
            buggy_pred_b_values = [buggy_pred_b[k] for k in common_keys if k in buggy_pred_b]
            buggy_gt_a_values = [buggy_gt_a[k] for k in common_keys if k in buggy_gt_a]
            buggy_gt_b_values = [buggy_gt_b[k] for k in common_keys if k in buggy_gt_b]
            repair_a_values = [repair_a[k] for k in common_keys if k in repair_a]
            repair_b_values = [repair_b[k] for k in common_keys if k in repair_b]

            avg_pred_gt_a = safe_mean(pred_gt_a_values)
            avg_pred_gt_b = safe_mean(pred_gt_b_values)
            avg_buggy_pred_a = safe_mean(buggy_pred_a_values)
            avg_buggy_pred_b = safe_mean(buggy_pred_b_values)
            avg_buggy_gt_a = safe_mean(buggy_gt_a_values)
            avg_buggy_gt_b = safe_mean(buggy_gt_b_values)
            avg_repair_a = safe_mean(repair_a_values)
            avg_repair_b = safe_mean(repair_b_values)

            pairwise_common_subset.append(
                {
                    "generated_json_a": file_a,
                    "generated_json_b": file_b,
                    "common_extracted_count": len(common_keys),

                    "completion_to_ground_truth_distance_avg_a_on_common": avg_pred_gt_a,
                    "completion_to_ground_truth_distance_avg_b_on_common": avg_pred_gt_b,
                    "completion_to_ground_truth_distance_delta_b_minus_a": delta(avg_pred_gt_b, avg_pred_gt_a),

                    "buggy_to_completion_distance_avg_a_on_common": avg_buggy_pred_a,
                    "buggy_to_completion_distance_avg_b_on_common": avg_buggy_pred_b,
                    "buggy_to_completion_distance_delta_b_minus_a": delta(avg_buggy_pred_b, avg_buggy_pred_a),

                    "buggy_to_ground_truth_distance_avg_on_common": avg_buggy_gt_a,
                    "buggy_to_ground_truth_distance_avg_a_on_common": avg_buggy_gt_a,
                    "buggy_to_ground_truth_distance_avg_b_on_common": avg_buggy_gt_b,

                    "repair_progress_avg_a_on_common": avg_repair_a,
                    "repair_progress_avg_b_on_common": avg_repair_b,
                    "repair_progress_delta_b_minus_a": delta(avg_repair_b, avg_repair_a),
                }
            )

    summary: Dict[str, Any] = {
        "allow_plain_fallback": args.allow_plain_fallback,
        "generated_json_files": [str(p) for p in generated_paths],
        "generated_files_count": len(generated_paths),
        "per_file": per_file_summary,
        "pairwise_common_subset": pairwise_common_subset,
    }

    output = {
        "summary": summary,
        "rows": [asdict(r) for r in all_rows],
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
