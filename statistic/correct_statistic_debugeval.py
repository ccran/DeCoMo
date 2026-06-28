"""Find DebugEval samples fixed by DeCoMo but not by the comparison methods.

The script matches records by ``question_id`` and ``language``, builds acceptance
maps for the primary and comparison results, selects samples accepted only by the
primary result, and writes their source code and model outputs to a text report.
"""

import argparse
import json
from pathlib import Path


def build_record_key(item: dict, id_key: str, language_key: str):
    return str(item.get(id_key, "")), str(item.get(language_key, ""))


def load_jsonl_records(file_path: Path):
    """Load source JSONL records and index them by question id and language."""
    records = {}
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                records[build_record_key(item, "question_id", "language")] = item
            except json.JSONDecodeError as e:
                print(f"Warning: failed to parse {file_path}:{line_no}: {e}")
    return records


def load_json_records(file_path: Path):
    """Load a result file whose top-level JSON value must be a list."""
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{file_path} top-level value is not a list")
    return data


def extract_dict_by_question_id(
    file_path: Path,
    question_id,
    language,
    id_key: str = "question_id",
    language_key: str = "language",
):
    records = load_json_records(file_path)
    target_key = (str(question_id), str(language))
    for item in records:
        if not isinstance(item, dict):
            continue
        if build_record_key(item, id_key, language_key) == target_key:
            return item
    return None


def build_accept_map(records, id_key: str, language_key: str, accept_key: str):
    """Build a lookup showing whether each problem was accepted."""
    accept_map = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        if id_key not in item or language_key not in item:
            continue
        record_key = build_record_key(item, id_key, language_key)
        is_accept = bool(item.get(accept_key, False))
        accept_map[record_key] = is_accept
    return accept_map


def find_a_only_accept(a_map, other_maps):
    """Return records accepted by A and rejected or missing in every comparison file."""
    result = []
    for record_key, a_accept in a_map.items():
        if not a_accept:
            continue
        others_not_accept = all(
            not other_map.get(record_key, False) for other_map in other_maps
        )
        if others_not_accept:
            result.append(record_key)
    return sorted(result)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find problems accepted in the primary result file but not accepted in the comparison files."
    )
    parser.add_argument(
        "-a_file",
        help="Path to the primary JSON result file.",
        default="../eval/COAST/Qwen2.5-Coder-3B-Instruct-decomo-100-Output/code_repair/cot/answer_cot.jsonl",
    )
    parser.add_argument(
        "-other_files",
        nargs="*",
        help="Path(s) to comparison JSON result files.",
        default=[
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-Output/code_repair/zero_shot/answer_zero_shot.jsonl",
            "../eval/COAST/Qwen2.5-Coder-3B-Instruct-Output/code_repair/cot/answer_cot.jsonl",
        ],
    )
    parser.add_argument(
        "--id-key", default="question_id", help="Problem id field name. Default: question_id."
    )
    parser.add_argument(
        "--language-key", default="language", help="Language field name. Default: language."
    )
    parser.add_argument(
        "--accept-key", default="accept", help="Accept flag field name. Default: accept."
    )
    parser.add_argument(
        "--source-jsonl",
        default="../eval/COAST/Data/DebugEval/eval/debugevalsuite_task3.jsonl",
        help="Path to the DebugEval source JSONL file.",
    )
    parser.add_argument(
        "--output",
        default="./statistic.txt",
        help="Path to the text report.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    a_path = Path(args.a_file)
    other_paths = [Path(p) for p in args.other_files]
    statistic_txt_path = Path(args.output)
    output_lines = []

    def log(message=""):
        text = str(message)
        print(text)
        output_lines.append(text)

    a_records = load_json_records(a_path)
    other_records = [load_json_records(path) for path in other_paths]
    log(f"Loaded primary file: {a_path}; records: {len(a_records)}")
    for path, records in zip(other_paths, other_records):
        log(f"Loaded comparison file: {path}; records: {len(records)}")

    a_map = build_accept_map(a_records, args.id_key, args.language_key, args.accept_key)
    other_maps = [
        build_accept_map(records, args.id_key, args.language_key, args.accept_key)
        for records in other_records
    ]

    record_keys = find_a_only_accept(a_map, other_maps)
    dataset_records = load_jsonl_records(Path(args.source_jsonl))

    log(f"Primary file: {a_path}")
    log(f"Comparison files: {', '.join(str(p) for p in other_paths)}")
    log(f"Problems accepted only by the primary file: {len(record_keys)}")
    log("(question_id, language) list:")
    for question_id, language in record_keys:
        log("-" * 40)
        log((question_id, language))
        decomo_matched = extract_dict_by_question_id(
            a_path,
            question_id,
            language,
            args.id_key,
            args.language_key,
        )
        other_matched = [
            extract_dict_by_question_id(
                path,
                question_id,
                language,
                args.id_key,
                args.language_key,
            )
            for path in other_paths
        ]
        dataset_item = dataset_records.get((question_id, language), {})
        log(f"[Buggy Code]:\n {dataset_item.get('buggy_code', 'N/A')}")
        log(f'[Correct Code]:\n {dataset_item.get("correct_code", "N/A")}')
        log(f"DeCoMo result:\n{json.dumps(decomo_matched, ensure_ascii=False, indent=2)}")
        log(f"zero-shot result:\n{json.dumps(other_matched[0], ensure_ascii=False, indent=2)}")
        log(f"cot result:\n{json.dumps(other_matched[1], ensure_ascii=False, indent=2)}")

    with statistic_txt_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n")
    print(f"Statistics written to: {statistic_txt_path}")


if __name__ == "__main__":
    main()
