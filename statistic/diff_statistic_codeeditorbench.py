"""Measure differences between CodeEditorBench repairs and reference solutions.

The script matches ``problem_id`` to the source ``idx``, extracts repaired code
from answer tags, code fences, or plain text, and calculates line-level edit
distances against buggy code and candidate solutions. It keeps the minimum
distance for multiple solutions and outputs details, summaries, and comparisons.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import editdistance


ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_PATTERN = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```", re.DOTALL)


def normalize_text(value: Any) -> str:
	if value is None:
		return ""
	return str(value).replace("\r\n", "\n").strip()


def normalize_language(value: Any) -> str:
	if value is None:
		return ""
	return str(value).strip().lower()


def normalize_id(value: Any) -> str:
	if value is None:
		return ""
	return str(value).strip()


def split_lines(text: str) -> List[str]:
	return [line for line in text.split("\n")]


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


def extract_target_code(value: Any, allow_plain_fallback: bool) -> Tuple[Optional[str], str]:
	"""Extract code from answer tags, code fences, or optionally plain text."""
	if value is None:
		return None, "none"

	text = str(value)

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
	"""Yield object records from a JSONL file with line-numbered errors."""
	with path.open("r", encoding="utf-8") as f:
		for line_no, raw in enumerate(f, start=1):
			line = raw.strip()
			if not line:
				continue
			try:
				obj = json.loads(line)
			except json.JSONDecodeError as exc:
				raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
			if not isinstance(obj, dict):
				raise ValueError(f"JSONL item at {path}:{line_no} is not an object")
			yield obj


def normalize_solutions(value: Any) -> List[str]:
	if value is None:
		return []
	if isinstance(value, list):
		return [normalize_text(v) for v in value if normalize_text(v)]
	only = normalize_text(value)
	return [only] if only else []


def safe_mean(values: List[float]) -> Optional[float]:
	if not values:
		return None
	return sum(values) / len(values)


def delta(b: Optional[float], a: Optional[float]) -> Optional[float]:
	if a is None or b is None:
		return None
	return b - a


def best_solution_distance(generated_code: str, candidates: List[str]) -> Tuple[Optional[int], Optional[int], Optional[float]]:
	"""Find the closest reference solution by line-level edit distance."""
	if not candidates:
		return None, None, None

	best_idx: Optional[int] = None
	best_dist: Optional[int] = None
	best_norm: Optional[float] = None
	for idx, sol in enumerate(candidates):
		dist = line_edit_distance(generated_code, sol)
		pred_line_count = len(split_lines(generated_code))
		sol_line_count = len(split_lines(sol))
		max_line_count = max(pred_line_count, sol_line_count, 1)
		norm = dist / max_line_count
		if best_dist is None or dist < best_dist:
			best_dist = dist
			best_idx = idx
			best_norm = norm

	return best_dist, best_idx, best_norm


def pairwise_min_distance(left: List[str], right: List[str]) -> Optional[int]:
	if not left or not right:
		return None

	best: Optional[int] = None
	for l in left:
		for r in right:
			dist = line_edit_distance(l, r)
			if best is None or dist < best:
				best = dist
	return best


def min_distance_to_candidates(query: str, candidates: List[str]) -> Optional[int]:
	if not query or not candidates:
		return None

	best: Optional[int] = None
	for cand in candidates:
		dist = line_edit_distance(query, cand)
		if best is None or dist < best:
			best = dist
	return best


@dataclass
class RowResult:
	target_jsonl: str
	index: int
	problem_id: str
	source_idx: Optional[str]
	source_found: bool
	language: str
	source_code_language: str
	language_match: Optional[bool]
	extract_mode: str
	code_present: bool
	solutions_count: int
	best_solution_index: Optional[int]
	distance_to_solution: Optional[int]
	normalized_distance: Optional[float]
	error: Optional[str]


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Compute code-vs-solutions editdistance report for CodeEditorBench JSONL files.")
	parser.add_argument("--source-jsonl", default="../eval/CodeEditorBench/data/code_debug_primary.jsonl", help="Path to source JSONL file")
	parser.add_argument(
		"--target-jsonl",
		nargs="+",
		help="Path(s) to target JSONL file(s)",
		default=[
			"../eval/CodeEditorBench/judge/backup/Qwen2_5_7B_Instruct_decomo_primary_0_end.jsonl",
			"../eval/CodeEditorBench/judge/backup/Qwen2_5_7B_Instruct_primary_0_end.jsonl",
		],
	)
	parser.add_argument("--output-json", default="./diffstatistic_codeeditorbench_report.json", help="Output report JSON path")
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
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	source_path = Path(args.source_jsonl)
	target_paths = [Path(p) for p in args.target_jsonl]
	output_path = Path(args.output_json)

	source_index: Dict[str, Dict[str, Any]] = {}
	for src in read_jsonl(source_path):
		key = normalize_id(src.get("idx"))
		if key:
			if key in source_index:
				print(f"Warning: duplicate source key found and overwritten: {key}")
			source_index[key] = src

	all_rows: List[RowResult] = []
	per_file_summary: List[Dict[str, Any]] = []
	per_file_metric_maps: Dict[str, Dict[str, Dict[str, float]]] = {}

	for target_path in target_paths:
		rows = list(read_jsonl(target_path))

		completion_to_ground_truth_distance_values: List[int] = []
		buggy_to_completion_distance_values: List[int] = []
		buggy_to_ground_truth_distance_values: List[int] = []

		source_found_count = 0
		code_present_count = 0
		code_extracted_count = 0
		language_check_count = 0
		language_match_count = 0

		extract_mode_counts: Dict[str, int] = {
			"answer_fence": 0,
			"answer_plain": 0,
			"full_fence": 0,
			"full_plain": 0,
			"none": 0,
		}

		completion_to_gt_map: Dict[str, float] = {}
		buggy_to_completion_map: Dict[str, float] = {}
		buggy_to_gt_map: Dict[str, float] = {}
		repair_progress_map: Dict[str, float] = {}

		for row_idx, target in enumerate(rows):
			problem_id = normalize_id(target.get("problem_id"))
			source_item = source_index.get(problem_id)
			source_found = source_item is not None
			if source_found:
				source_found_count += 1

			language = normalize_language(target.get("language"))
			source_language = normalize_language(source_item.get("code_language")) if source_item else ""
			language_match: Optional[bool] = None

			if source_found:
				language_match = language == source_language
				language_check_count += 1
				if language_match:
					language_match_count += 1

			raw_code = target.get("code")
			code_present = bool(normalize_text(raw_code))
			if code_present:
				code_present_count += 1

			generated_code, extract_mode = extract_target_code(
				raw_code, allow_plain_fallback=args.allow_plain_fallback
			)
			extract_mode_counts[extract_mode] = extract_mode_counts.get(extract_mode, 0) + 1

			code_extracted = bool(generated_code)
			if code_extracted:
				code_extracted_count += 1

			solutions = normalize_solutions(source_item.get("solutions")) if source_item else []
			incorrect_solutions = normalize_solutions(source_item.get("incorrect_solutions")) if source_item else []
			error: Optional[str] = None
			dist: Optional[int] = None
			best_idx: Optional[int] = None
			norm_dist: Optional[float] = None

			if not source_found:
				error = "source_not_found"
			else:
				buggy_to_ground_truth_distance = pairwise_min_distance(incorrect_solutions, solutions)
				if buggy_to_ground_truth_distance is not None:
					buggy_to_ground_truth_distance_values.append(buggy_to_ground_truth_distance)

				if not code_present:
					error = "target_code_empty"
				elif not code_extracted:
					error = "completion_not_found"
				elif not solutions:
					error = "source_solutions_empty"
				else:
					dist, best_idx, norm_dist = best_solution_distance(generated_code, solutions)
					if dist is not None:
						completion_to_ground_truth_distance_values.append(dist)
						completion_to_gt_map[problem_id] = float(dist)

					buggy_to_completion_distance = min_distance_to_candidates(generated_code, incorrect_solutions)
					if buggy_to_completion_distance is not None:
						buggy_to_completion_distance_values.append(buggy_to_completion_distance)
						buggy_to_completion_map[problem_id] = float(buggy_to_completion_distance)

					if buggy_to_ground_truth_distance is not None:
						buggy_to_gt_map[problem_id] = float(buggy_to_ground_truth_distance)
						repair_progress_map[problem_id] = (
							(buggy_to_ground_truth_distance - dist)
							/ max(buggy_to_ground_truth_distance, 1)
						)

			all_rows.append(
				RowResult(
					target_jsonl=str(target_path),
					index=row_idx,
					problem_id=problem_id,
					source_idx=normalize_id(source_item.get("idx")) if source_item else None,
					source_found=source_found,
					language=language,
					source_code_language=source_language,
					language_match=language_match,
					extract_mode=extract_mode,
					code_present=code_present,
					solutions_count=len(solutions),
					best_solution_index=best_idx,
					distance_to_solution=dist,
					normalized_distance=norm_dist,
					error=error,
				)
			)

		per_file_metric_maps[str(target_path)] = {
			"completion_to_ground_truth": completion_to_gt_map,
			"buggy_to_completion": buggy_to_completion_map,
			"buggy_to_ground_truth": buggy_to_gt_map,
			"repair_progress": repair_progress_map,
		}

		total = len(rows)
		per_file_summary.append(
			{
				"target_jsonl": str(target_path),
				"allow_plain_fallback": args.allow_plain_fallback,
				"target_total": total,
				"source_index_total": len(source_index),
				"source_found_count": source_found_count,
				"source_found_rate": (source_found_count / total) if total else 0.0,
				"code_present_count": code_present_count,
				"code_present_rate": (code_present_count / total) if total else 0.0,
				"code_extracted_count": code_extracted_count,
				"code_extracted_rate": (code_extracted_count / total) if total else 0.0,
				"extract_mode_counts": extract_mode_counts,
				"language_check_count": language_check_count,
				"language_match_count": language_match_count,
				"language_match_rate": (language_match_count / language_check_count) if language_check_count else 0.0,
				"completion_to_ground_truth_distance_count": len(completion_to_ground_truth_distance_values),
				"completion_to_ground_truth_distance_avg": safe_mean([float(v) for v in completion_to_ground_truth_distance_values]),
				"completion_to_ground_truth_distance_min": min(completion_to_ground_truth_distance_values)
				if completion_to_ground_truth_distance_values
				else None,
				"completion_to_ground_truth_distance_max": max(completion_to_ground_truth_distance_values)
				if completion_to_ground_truth_distance_values
				else None,
				"buggy_to_completion_distance_count": len(buggy_to_completion_distance_values),
				"buggy_to_completion_distance_avg": safe_mean([float(v) for v in buggy_to_completion_distance_values]),
				"buggy_to_completion_distance_min": min(buggy_to_completion_distance_values)
				if buggy_to_completion_distance_values
				else None,
				"buggy_to_completion_distance_max": max(buggy_to_completion_distance_values)
				if buggy_to_completion_distance_values
				else None,
				"buggy_to_ground_truth_distance_count": len(buggy_to_ground_truth_distance_values),
				"buggy_to_ground_truth_distance_avg": safe_mean([float(v) for v in buggy_to_ground_truth_distance_values]),
				"buggy_to_ground_truth_distance_min": min(buggy_to_ground_truth_distance_values)
				if buggy_to_ground_truth_distance_values
				else None,
				"buggy_to_ground_truth_distance_max": max(buggy_to_ground_truth_distance_values)
				if buggy_to_ground_truth_distance_values
				else None,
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
					"target_jsonl_a": file_a,
					"target_jsonl_b": file_b,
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

	summary = {
		"allow_plain_fallback": args.allow_plain_fallback,
		"target_jsonl_files": [str(p) for p in target_paths],
		"target_files_count": len(target_paths),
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
