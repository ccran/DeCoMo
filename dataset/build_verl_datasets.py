"""
DeCoMo RL datasets generation script.
"""

from typing import Dict
import ast
import argparse
import os
import json
import asyncio
from collections import Counter
from datasets import load_dataset, concatenate_datasets, Dataset
import random
try:
    from .syntax_perturbation import gen_syntax_bug, remove_code_comment_empty
    from .structure_perturbation import gen_structure_bug
    from .semantic_perturbation import gen_semantic_bug_batch
    from .sandboxfusion_util import get_pass_rate, run_ruff_on_code_stdin, select_test_samples
except ImportError:  # Allow running this file directly.
    from syntax_perturbation import gen_syntax_bug, remove_code_comment_empty
    from structure_perturbation import gen_structure_bug
    from semantic_perturbation import gen_semantic_bug_batch
    from sandboxfusion_util import get_pass_rate, run_ruff_on_code_stdin, select_test_samples


SYSTEM_PROMPT = """
You are given a buggy Python program (no line numbers). Requirement/tests may be provided.

# Your job:
* At each intermediate step, apply exactly one edit to the code (insert, delete, or replace a contiguous block of one or more lines).
* After all fixes, output the full corrected program.

# Line numbering:
Infer line numbers yourself (first line = 1; blank lines count).

# Output format:
Intermediate step:
Step k: <think>Reason about which lines you will edit, what kind of edit (INSERT_BEFORE / REPLACE / DELETE) you will perform, and why.</think> <answer>
OP: {{INSERT_BEFORE | REPLACE | DELETE}}
START_LINE: {{start_line_number}}
END_LINE: {{end_line_number}}
CONTENT:
{{one or more full lines of code as a contiguous block, with correct indentation}} </answer>

Final step:
Step {{last}}: Final code <think>Reason about the final solution.</think> <answer>
{{full_corrected_program}} </answer>

# Rules:
* START_LINE and END_LINE are 1-based line indices in the current version of the code.
* For REPLACE: replace lines [START_LINE, END_LINE] with the lines in CONTENT.
* For INSERT_BEFORE: insert the lines in CONTENT immediately before START_LINE (END_LINE is ignored but still must be a valid integer ≥ START_LINE).
* For DELETE: delete lines [START_LINE, END_LINE]; CONTENT can be left empty.
* CONTENT must start on the line immediately after “CONTENT:” and may contain one or more lines of code (a single contiguous block).
* Preserve indentation exactly for every line in CONTENT.
* Do not use code fences (e.g., ```python) in intermediate steps.
* Output only inside <think> and <answer> tags.
* The final step must output the full corrected program.

Solve this task step by step.
"""


def diff_code(orig_code: str, new_code: str):
    import difflib

    diff = difflib.unified_diff(
        orig_code.splitlines(),
        new_code.splitlines(),
        fromfile="original",
        tofile="perturbed",
        lineterm="",
    )
    diff_text = "\n".join(diff)
    print(f"diff:\n{diff_text}\n")


def rl_perturbation(args) -> Dict:
    task_map = {
        "none": lambda code, **kwargs: (code, "no perturbation"),
        "syntax": gen_syntax_bug,
        "structure": gen_structure_bug,
        "semantic": gen_semantic_bug_batch,
    }
    final_output_dir = f"{args.output_dir}-{args.task}"
    os.makedirs(final_output_dir, exist_ok=True)
    raw_dataset = load_dataset(args.input_dir, split="train")  # .select(range(5))

    # Clamp the processing range.
    total_len = len(raw_dataset)
    start_idx = max(0, args.range_start)
    end_idx = min(
        total_len, args.range_end if args.range_end is not None else total_len
    )
    if start_idx >= end_idx:
        raise ValueError(
            f"Invalid range: start={start_idx}, end={end_idx}, total={total_len}"
        )
    raw_dataset = raw_dataset.select(range(start_idx, end_idx))
    print(f"Processing range [{start_idx}, {end_idx}), size={len(raw_dataset)}")
    loop = None
    if args.task == "semantic":
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    def apply_perturbation_batch(batch):
        code_list = [remove_code_comment_empty(c) for c in batch["code"]]
        data_source_list = []
        prompt_list = []
        reward_model_list = []
        func = task_map[args.task]
        buggy_code_list = [""] * len(batch["requirements"])
        buggy_info_list = [""] * len(batch["requirements"])
        if args.task == "semantic":
            test_samples = [
                select_test_samples(t, max_num=3, max_len=2000) for t in batch["test"]
            ]
            buggy_code_list, buggy_info_list = loop.run_until_complete(
                func(
                    requirement_batch=batch["requirements"],
                    code_batch=code_list,
                    test_batch=test_samples,
                )
            )
        # build datasets
        for requirement, code, tests, buggy_code, buggy_info in zip(
            batch["requirements"],
            code_list,
            batch["test"],
            buggy_code_list,
            buggy_info_list,
        ):
            if args.task != "semantic":
                buggy_code, buggy_info = func(requirement=requirement, code=code)
            if not isinstance(buggy_code, str) or not buggy_code.strip():
                continue
            if isinstance(buggy_info, list):
                buggy_info = "\n".join(
                    [
                        f"{idx+1}. {buggy_item}"
                        for idx, buggy_item in enumerate(buggy_info)
                        if len(buggy_item.strip())
                    ]
                )
            data_source_list.append(args.task)
            prompt_list.append(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"# Requirement: {requirement}\n# Buggy Code:\n{buggy_code}",
                    },
                ]
            )
            # calculate pass rate and failed cases
            if code.strip() == buggy_code.strip():
                pass_rate = 1.0
                failed_cases = None
                buggy_ruff_issues = 0
            else:
                pass_rate_dict = get_pass_rate(tests, buggy_code, "python")
                pass_rate = pass_rate_dict.get("pass_rate", 0.0)
                failed_cases = pass_rate_dict.get("failed_test_cases_idx", [])
                # ruff issue count on buggy code
                buggy_ruff_issues = run_ruff_on_code_stdin(
                    buggy_code,
                    select=["F", "E9", "B"],
                    timeout_sec=30,
                )
            reward_model_list.append(
                {
                    "style": "rule",
                    "ground_truth": {
                        "language": "python",
                        "requirement": requirement,
                        "code": code,
                        "test": tests,
                        "buggy_code": buggy_code,
                        "buggy_info": buggy_info,
                        "buggy_initial_pass_rate": pass_rate,
                        "buggy_initial_failed_test_case": failed_cases,
                        "buggy_ruff_issues": buggy_ruff_issues,
                    },
                }
            )
        return {
            "data_source": [args.task] * len(prompt_list),
            "prompt": prompt_list,
            "ability": ["code"] * len(prompt_list),
            "reward_model": reward_model_list,
        }

    processed = {"data_source": [], "prompt": [], "ability": [], "reward_model": []}

    def _append_batch(res):
        for k in processed:
            processed[k].extend(res[k])

    def _save_progress(offset):
        if len(processed["data_source"]) == 0:
            return
        ds_partial = Dataset.from_dict(processed)
        out_partial = os.path.join(final_output_dir, f"partial_{offset}.parquet")
        ds_partial.to_parquet(out_partial)
        resume_path = os.path.join(final_output_dir, "resume.json")
        with open(resume_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "next_start": start_idx + len(processed["data_source"]),
                    "end": end_idx,
                    "partial_file": out_partial,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(
            f"[checkpoint] saved {len(ds_partial)} samples to {out_partial}; resume info at {resume_path}"
        )

    try:
        for offset in range(0, len(raw_dataset), args.batch_size):
            batch = raw_dataset.select(
                range(offset, min(offset + args.batch_size, len(raw_dataset)))
            )
            print(f"Processing batch offset {offset + start_idx} ...")
            res = apply_perturbation_batch(batch)
            _append_batch(res)
        raw_dataset = Dataset.from_dict(processed)
    except Exception as e:
        print(f"Exception during rl_perturbation: {e}")
        _save_progress(start_idx + offset - args.batch_size)
        raise
    finally:
        if loop is not None and not loop.is_closed():
            loop.close()
    TRAIN_SIZE = int(len(raw_dataset) * args.train_scale)
    VAL_SIZE = int(len(raw_dataset) * args.val_scale)
    assert len(raw_dataset) >= TRAIN_SIZE + VAL_SIZE
    if TRAIN_SIZE > 0:
        train_dataset = raw_dataset.select(range(TRAIN_SIZE))
        train_dataset.to_parquet(os.path.join(final_output_dir, "train.parquet"))
        print(f"train size: {len(train_dataset)}")
    if VAL_SIZE > 0:
        val_dataset = raw_dataset.select(range(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE))
        val_dataset.to_parquet(os.path.join(final_output_dir, "val.parquet"))
        print(f"val size: {len(val_dataset)}")


def show_datasets(args):
    from datasets import load_dataset

    show_no_bugs = False
    dest_dir = f"{args.output_dir}-mixed-task-{args.seed}-2242"
    # dest_dir = f"{args.output_dir}-{args.task}"
    ds = load_dataset(dest_dir, split="train")
    print(f"Loading dataset from {dest_dir}. length: {len(ds)}")
    # print("Sample item:", json.dumps(ds[0], indent=2))
    ds_counter = Counter()
    for item in ds:
        ds_counter[item["data_source"]] += 1
        if item["reward_model"]["ground_truth"]["buggy_code"] is None:
            ds_counter["empty_buggy_code"] += 1
        if item["reward_model"]["ground_truth"]["buggy_initial_pass_rate"] < 1.0:
            ds_counter["pass<1.0"] += 1
        if item["reward_model"]["ground_truth"]["buggy_initial_pass_rate"] == 1.0:
            ds_counter["pass=1.0"] += 1
            if show_no_bugs:
                print(f'{"*"*10} Found no buggy code! {"*"*10}')
                origi_code = item["reward_model"]["ground_truth"]["code"]
                buggy_code = item["reward_model"]["ground_truth"]["buggy_code"]
                diff_code(origi_code, buggy_code)
                len_tests = len(item["reward_model"]["ground_truth"]["test"])
                print(f"Number of tests: {len_tests}")
    print(ds_counter)
    # spotlight.show(ds)

def mix_task_datasets(args):
    all_task = ["syntax", "structure", "semantic", "mix"]

    # pass rate < 1.0 and buggy_code is not None
    def _filter_pass_rate(ds):
        return ds.filter(
            lambda x: isinstance(x["reward_model"]["ground_truth"]["buggy_code"], str)
            and bool(x["reward_model"]["ground_truth"]["buggy_code"].strip())
            and x["reward_model"]["ground_truth"]["buggy_initial_pass_rate"] < 1.0
        )

    ratio = [2, 2, 4, 2]  # syntax, structure, semantic, mix
    # ratio = [0, 0, 10, 0]  # only semantic
    # ratio = [10,0,0,0]  # only syntax
    # ratio = [0,10,0,0]  # only structure
    ratio_suffix = "".join([str(r) for r in ratio])
    out_dir = f"{args.output_dir}-mixed-task-{args.seed}-{ratio_suffix}"
    os.makedirs(out_dir, exist_ok=True)
    for split_name, out_file, max_ds_size, none_ds_size in [
        (
            "train",
            "train.parquet",
            args.max_mixed_train - args.max_mixed_none_train,
            args.max_mixed_none_train,
        ),
        (
            "validation",
            "val.parquet",
            args.max_mixed_val - args.max_mixed_none_val,
            args.max_mixed_none_val,
        ),
    ]:
        datasets_per_task = [
            _filter_pass_rate(
                load_dataset(f"{args.input_dir}-{task}", split=split_name)
            )
            for task in all_task
        ]
        none_dataset = (
            load_dataset(f"{args.input_dir}-none", split=split_name)
            .shuffle(seed=args.seed)
            .select(range(none_ds_size))
        )
        none_per_task_size = len(none_dataset) // len(datasets_per_task)
        subsets = [
            concatenate_datasets(
                [
                    datasets_per_task[i]
                    .shuffle(seed=args.seed)
                    .select(range(int(max_ds_size * ratio[i] / sum(ratio)))),
                    none_dataset.select(
                        range(i * none_per_task_size, (i + 1) * none_per_task_size)
                    ),
                ]
            ).shuffle(seed=args.seed)
            for i in range(len(datasets_per_task))
        ]
        mixed_ds = concatenate_datasets(subsets)
        mixed_ds.to_parquet(os.path.join(out_dir, out_file))


def mix_perturbation(args):
    def _mix_perturbation_map(example):
        example["data_source"] = "mix"
        buggy_code = example["reward_model"]["ground_truth"]["buggy_code"]
        # Further perturb buggy_code: 50% structural and 50% syntactic.
        if random.random() < 0.5:
            buggy_code, buggy_info = gen_structure_bug(buggy_code)
        else:
            buggy_code, buggy_info = gen_syntax_bug(buggy_code)
        example["reward_model"]["ground_truth"]["buggy_code"] = buggy_code
        example["reward_model"]["ground_truth"]["buggy_info"] += (
            buggy_info
            if isinstance(buggy_info, str)
            else "\n".join(
                [
                    f"{idx+1}. {buggy_item}"
                    for idx, buggy_item in enumerate(buggy_info)
                    if len(buggy_item.strip())
                ]
            )
        )
        example["prompt"] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"# Requirement: {example['reward_model']['ground_truth']['requirement']}\n# Buggy Code:\n{buggy_code}",
            },
        ]
        # re-calculate pass rate and failed cases
        tests = example["reward_model"]["ground_truth"]["test"]
        pass_rate_dict = get_pass_rate(tests, buggy_code, "python")
        pass_rate = pass_rate_dict.get("pass_rate", 0.0)
        failed_cases = pass_rate_dict.get("failed_test_cases_idx", [])
        example["reward_model"]["ground_truth"]["buggy_initial_pass_rate"] = pass_rate
        example["reward_model"]["ground_truth"][
            "buggy_initial_failed_test_case"
        ] = failed_cases
        # re-calculate ruff issues
        buggy_ruff_issues = run_ruff_on_code_stdin(
            buggy_code,
            select=["F", "E9", "B"],
            timeout_sec=30,
        )
        example["reward_model"]["ground_truth"]["buggy_ruff_issues"] = buggy_ruff_issues
        return example

    for split in ["train", "validation"]:
        ds = load_dataset(args.input_dir, split=split)
        ds = ds.filter(
            lambda x: isinstance(x["reward_model"]["ground_truth"]["buggy_code"], str)
            and bool(x["reward_model"]["ground_truth"]["buggy_code"].strip())
            and x["reward_model"]["ground_truth"]["buggy_initial_pass_rate"] < 1.0
        )
        ds = ds.map(_mix_perturbation_map)
        ds.to_parquet(os.path.join(args.output_dir, f"{split}.parquet"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        default="./preprocess-CodeContests-perturbation",
    )
    parser.add_argument(
        "--output_dir",
        default="./preprocess-CodeContests-perturbation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument(
        "--task",
        type=str,
        default="none",
        choices=["syntax", "structure", "semantic", "none"],
    )
    parser.add_argument("--train_scale", type=float, default=0.9)
    parser.add_argument("--val_scale", type=float, default=0.1)
    parser.add_argument("--range_start", type=int, default=0, help="Start index (inclusive)")
    parser.add_argument(
        "--range_end", type=int, default=None, help="End index (exclusive); defaults to the end"
    )
    parser.add_argument(
        "--max-mixed-train", type=int, default=12800, help="Maximum number of mixed training samples"
    )
    parser.add_argument(
        "--max-mixed-val", type=int, default=1280, help="Maximum number of mixed validation samples"
    )
    parser.add_argument(
        "--max-mixed-none-train",
        type=int,
        default=200,
        help="Maximum number of mixed unperturbed training samples",
    )
    parser.add_argument(
        "--max-mixed-none-val",
        type=int,
        default=20,
        help="Maximum number of mixed unperturbed validation samples",
    )
    args = parser.parse_args()
    random.seed(args.seed)

    rl_perturbation(args)
    # mix_perturbation(args)
    # mix_task_datasets(args)
    show_datasets(args)
