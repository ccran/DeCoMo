import re
from typing import Callable, Tuple, Dict, List, Optional
import random
from sandbox_fusion import submit_safe_async, SubmitRequest, TestConfig
import subprocess
import json
import math
import re
import random
import ast
import asyncio
import os

sandbox_urls = [
    url.strip()
    for url in os.getenv("SANDBOX_FUSION_URLS", "http://localhost:18038").split(",")
    if url.strip()
]
# Intermediate reward: 0.2; final reward: 1.0.
sandbox_timeout_sec = 60
code_run_timeout_sec = 60
max_retries = 3
# reward params
intermediate_coeff = 0.2
final_coeff = 1.0
intermediate_max_steps = 50
# fixed regress params
pass_rate_coeff = 1.0
# ruff params
ruff_coeff = 0.05
saturation_ruff = 10
# edit line penalty
edit_line_coeff = 0.5
max_edit_lines = 20
pass_rate_threshold = 0.8


# Submit code through SandboxFusion to obtain the pass rate and related information.
async def get_pass_rate(all_tests, code, language="python", id=0):
    test_config = TestConfig(
        dataset_type="CommonOJDataset",
        provided_data={"test": all_tests},
        language=language,
        run_timeout=code_run_timeout_sec,
        extra={"run_all_cases": True},
    )
    submit_request = SubmitRequest(
        id=0,
        dataset="dataset_id",
        config=test_config,
        completion=f"```{language}\n{code}\n```",
    )
    try:
        ans = await asyncio.wait_for(
            submit_safe_async(
                submit_request, random.choice(sandbox_urls), max_attempts=max_retries
            ),
            timeout=sandbox_timeout_sec,
        )
        pass_counter = 0
        passed_test_cases_idx = []
        for test_idx, test_item in enumerate(ans.tests, start=1):
            if test_item.passed:
                pass_counter += 1
                passed_test_cases_idx.append(test_idx)
        return {
            "pass_rate": pass_counter / len(all_tests),
            "passed_test_cases_idx": passed_test_cases_idx,
            "failed_test_cases_idx": list(
                set(range(1, len(all_tests) + 1)) - set(passed_test_cases_idx)
            ),
            "msg": f"Passed {pass_counter} out of {len(all_tests)} tests",
            "id": id,
        }
    except asyncio.TimeoutError:
        return {
            "pass_rate": 0,
            "passed_test_cases_idx": [],
            "failed_test_cases_idx": list(range(1, len(all_tests) + 1)),
            "msg": f"TimeoutError passed 0 out of {len(all_tests)} tests",
            "id": id,
        }
    except Exception:
        return {
            "pass_rate": 0,
            "passed_test_cases_idx": [],
            "failed_test_cases_idx": list(range(1, len(all_tests) + 1)),
            "msg": f"Exception occurred, passed 0 out of {len(all_tests)} tests",
            "id": id,
        }


# ====== Regex patterns for matching <think> / <answer> ======

pattern_think_answer = re.compile(
    r"<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>", re.DOTALL
)

# Fields used by intermediate steps.
pattern_op = re.compile(r"OP\s*:\s*(\w+)", re.IGNORECASE)
pattern_start_line = re.compile(r"START_LINE\s*:\s*(\d+)", re.IGNORECASE)
pattern_end_line = re.compile(r"END_LINE\s*:\s*(\d+)", re.IGNORECASE)
pattern_content_block = re.compile(r"CONTENT:\s*\n(?P<code>[\s\S]*)$", re.DOTALL)

# Complete code from the final step; prefer parsing a ```python ... ``` code block.
pattern_code_fence = re.compile(
    r"```(?:python)?\s*\n(?P<code>.*?)\n```" r"|```(?:python)?\s*(?P<code2>.*?)```",
    re.DOTALL,
)


def _extract_steps(raw: str) -> List[Tuple[str, str]]:
    """
    Extract all (think, answer_block) pairs from the model output.
    """
    steps = []
    for m in pattern_think_answer.finditer(raw):
        think = m.group("think").strip()
        answer_block = m.group("answer").strip()
        steps.append((think, answer_block))
    return steps


def _parse_edit_answer(answer_block: str) -> Tuple[str, int, int, str]:
    """
    Parse one intermediate step's <answer> block.

    Expected format:

        OP: REPLACE
        START_LINE: 5
        END_LINE: 7
        CONTENT:
        <one or more lines of code, indentation preserved>

    Returns:
        (op, start_line, end_line, code_block)
        where code_block is a single string that may contain multiple lines.
    """
    # OP
    m_op = pattern_op.search(answer_block)
    if not m_op:
        raise ValueError("No OP field found")
    op = m_op.group(1).upper()

    # START_LINE
    m_start = pattern_start_line.search(answer_block)
    if not m_start:
        raise ValueError("No START_LINE field found")
    start_line = int(m_start.group(1))

    # END_LINE
    m_end = pattern_end_line.search(answer_block)
    if not m_end:
        raise ValueError("No END_LINE field found")
    end_line = int(m_end.group(1))

    # CONTENT block (everything after `CONTENT:` until end of block)
    m_code = pattern_content_block.search(answer_block)
    if not m_code:
        code_block = ""
    else:
        code_block = m_code.group("code")
    # Do not call strip(), so leading whitespace on every line is preserved.
    # Use rstrip("\n") if trailing blank lines should be removed.
    code_block = code_block.rstrip("\n")

    return op, start_line, end_line, code_block


def _parse_final_code_answer(answer_block: str) -> str:
    """
    Parse the complete code from the final <answer>.
    - If it contains ```python ... ``` or ``` ... ```, prefer the code block content.
    - Otherwise, treat the entire answer_block as code.
    """
    m = pattern_code_fence.search(answer_block)
    if m:
        code = m.group("code") or m.group("code2")
        return code.strip("\n")
    # If there is no code fence, treat the entire block as code.
    return answer_block.strip("\n")


def _parse_model_output(raw: str):
    """
    Parse the complete model output.
    Returns:
      edits: [{
          "think": str,
          "line": int,
          "code": str,   # The repaired line.
      }, ...]
      final_code: str  # The final complete code.
    """
    steps = _extract_steps(raw)
    if not steps:
        raise ValueError("No <think>/<answer> pairs found")

    edits: List[Dict] = []
    parse_fail_count = 0
    # Unpack in Python: use the last step as the final result and the rest as intermediate edits.
    *middle_steps, last_step = steps

    # Parse intermediate edits, if any.
    for think, answer_block in middle_steps:
        try:
            op, start_line, end_line, code_block = _parse_edit_answer(answer_block)
            edits.append(
                {
                    "think": think,
                    "op": op,
                    "start_line": start_line,
                    "end_line": end_line,
                    "code": code_block,
                }
            )
        except Exception as e:
            # Skip this edit if parsing fails.
            parse_fail_count += 1

    # Parse the complete code from the final step.
    last_think, last_answer_block = last_step
    final_code = _parse_final_code_answer(last_answer_block)
    return edits, final_code, parse_fail_count


async def compute_reward(model_output: str, ground_truth: Dict) -> Tuple[float, Dict]:
    try:
        edits, final_code, parse_fail_count = _parse_model_output(model_output)
    except Exception as e:
        info = {
            "final_reward": 0.0,
            "final_code": None,
            "intermediate_reward": 0.0,
            "intermediate_edits": [],
            "msg": f"parse_error: {e}",
            "parse_fail_count": 0,
        }
        return 0.0, info

    # 1. Test the final code to obtain the final reward.
    FINAL_FORMAT_REWARD = 0.1
    if final_coeff > 0:
        pass_rate, R_final_test_info = await run_testcase_final_rewards(
            ground_truth, final_code
        )
        R_final = pass_rate + FINAL_FORMAT_REWARD
    else:
        R_final = 0.0
        R_final_test_info = "Final coefficient is 0"
    # 2. Calculate rewards for the intermediate steps.
    R_inter, R_inter_msg = await run_testcase_intermediate_rewards(ground_truth, edits)
    # R_inter -= format_fail_penalty * parse_fail_count
    # 3. Total reward.
    reward = final_coeff * R_final + intermediate_coeff * R_inter
    info = {
        "final_reward": R_final,
        "final_code": final_code,
        "intermediate_reward": R_inter,
        "intermediate_edits": edits,
        "msg": f"Final test info: {R_final_test_info}\nIntermediate test info:\n{R_inter_msg}",
        "parse_fail_count": parse_fail_count,
    }
    return reward, info


async def run_testcase_final_rewards(ground_truth: Dict, final_code: str):
    tests = ground_truth["test"]
    language = ground_truth.get("language", "python")
    # syntax check
    try:
        ast.parse(final_code)
    except SyntaxError:
        return 0.0, "Syntax Error"
    # pass rate as final reward
    pass_rate_dict = await get_pass_rate(tests, final_code, language)
    return pass_rate_dict["pass_rate"], pass_rate_dict["msg"]


from typing import List, Dict, Any


def apply_edit_block(code_lines: List[str], edit: Dict[str, Any]):
    """
    Apply a multiline edit (insert, delete, or replace) to a list of code lines.
    Edit conventions:
        - op: "REPLACE" | "INSERT_BEFORE" | "DELETE" (default: "REPLACE")
        - Line numbers:
            * Prefer start_line / end_line.
            * If absent, use line, equivalent to start_line=end_line=line.
        - code:
            * Used by REPLACE / INSERT_BEFORE; may be a multiline string.
            * May be omitted for DELETE.
    Line numbers are 1-based and apply to the current code state.
    """
    op = edit.get("op", "REPLACE").upper()

    if "start_line" in edit:
        start_line = edit["start_line"]

    if "end_line" in edit:
        end_line = edit["end_line"]
    else:
        end_line = start_line

    new_code_lines = list(code_lines)
    n = len(new_code_lines)

    # Perform a basic line-number validity check.
    # INSERT_BEFORE may insert before n+1, which is equivalent to appending.
    if start_line < 1 or start_line > n + 1:
        # Invalid line number: ignore this edit and return the original code.
        return new_code_lines, 0
    if end_line < start_line:
        # Invalid range: ignore the edit.
        return new_code_lines, 0

    # Parse the code block, which may span multiple lines.
    block_lines: List[str] = []
    if (
        op in ("REPLACE", "INSERT_BEFORE")
        and "code" in edit
        and edit["code"] is not None
    ):
        block_lines = str(edit["code"]).splitlines()

    if op == "REPLACE":
        # Replace [start_line, end_line] with block_lines, which may have a different length.
        # Python slices exclude the right endpoint, so end_line can be used directly.
        start_idx = max(start_line - 1, 0)
        end_idx = min(end_line, n)
        new_code_lines[start_idx:end_idx] = block_lines
        return new_code_lines, end_idx - start_idx

    elif op == "INSERT_BEFORE":
        # Insert block_lines before start_line.
        insert_idx = min(max(start_line - 1, 0), n)
        for i, l in enumerate(block_lines):
            new_code_lines.insert(insert_idx + i, l)
        return new_code_lines, len(block_lines)

    elif op == "DELETE":
        # Delete the [start_line, end_line] range.
        start_idx = max(start_line - 1, 0)
        end_idx = min(end_line, n)
        if start_idx < end_idx:
            del new_code_lines[start_idx:end_idx]
        return new_code_lines, end_idx - start_idx

    # Ignore unknown operations.
    return new_code_lines, 0


async def run_testcase_intermediate_rewards(ground_truth: Dict, edits: List[Dict]):
    buggy_code = ground_truth["buggy_code"].strip()
    tests = ground_truth["test"]
    language = ground_truth.get("language", "python")
    code_lines = buggy_code.splitlines()
    current_code = "\n".join(code_lines)
    # limit the number of considered intermediate steps
    limited_edits = edits[:intermediate_max_steps]
    step_ruff_issues = [ground_truth["buggy_ruff_issues"]]
    step_pass_rates = [ground_truth["buggy_initial_pass_rate"]] + [0.0] * len(
        limited_edits
    )
    step_codes = [buggy_code]
    step_edit_lines = [0]
    step_intermediate_rewards = []
    step_msg = ""
    step_tasks = []
    # prepare tasks
    for step_idx, edit in enumerate(limited_edits, start=1):
        #  apply edits
        code_lines, edit_lines = apply_edit_block(code_lines, edit)
        current_code = "\n".join(code_lines)
        # print(f"current_code after step {step_idx}:\n{current_code}\n---")
        try:
            ast.parse(current_code)
            if current_code not in step_codes:
                step_tasks.append(
                    get_pass_rate(tests, current_code, language, id=step_idx)
                )
            # pass_rate_dict = await get_pass_rate(tests, current_code, language)
            # cur_pass_rate = pass_rate_dict.get("pass_rate", 0.0)
        except SyntaxError:
            pass
        step_edit_lines.append(edit_lines)
        step_codes.append(current_code)
    # execute tasks, get pass rates
    step_results = await asyncio.gather(*step_tasks)
    for res in step_results:
        # print(f'result for step {res["id"]}: {res}')
        step_pass_rates[res["id"]] = res.get("pass_rate", 0.0)
    # calculate rewards
    for step_idx, edit in enumerate(limited_edits, start=1):
        # 1. best so far pass rate
        cur_pass_rate = step_pass_rates[step_idx]
        best_pass_rate = max(step_pass_rates[:step_idx])
        R_pass_best = pass_rate_coeff * max(
            0.0, math.tanh((cur_pass_rate - best_pass_rate))
        )
        # prev_pass_rate = step_pass_rates[step_idx - 1]
        # cur_pass_rate = step_pass_rates[step_idx]
        # R_pass_best = pass_rate_coeff * math.tanh(cur_pass_rate - prev_pass_rate)
        # 2. ruff rewards
        cur_ruff_issues = run_ruff_on_code_stdin(
            step_codes[step_idx],
            select=["F", "E9", "B"],
        )
        best_ruff = min(step_ruff_issues)
        R_step_ruff = ruff_coeff * max(
            0.0, math.tanh((best_ruff - cur_ruff_issues) / float(saturation_ruff))
        )
        # prev_ruff = step_ruff_issues[step_idx - 1]
        # R_step_ruff = ruff_coeff * math.tanh(
        #     (prev_ruff - cur_ruff_issues) / float(saturation_ruff)
        # )
        # 3. edit penalty
        R_edit_penalty = -edit_line_coeff * (
            min(step_edit_lines[step_idx] / max_edit_lines, 1) ** 2
        )
        # calculate step sum reward
        step_intermediate_rewards.append(R_pass_best + R_step_ruff + R_edit_penalty)
        step_msg += f"Step {step_idx}: R_pass_best={R_pass_best:.4f} R_edit_penalty={R_edit_penalty:.4f} R_ruff={R_step_ruff:.4f} Total={step_intermediate_rewards[-1]:.4f}\n"
        step_ruff_issues.append(cur_ruff_issues)
    # print(f'discounted_rewards: {discounted_rewards} raw_rewards: {raw_rewards} pass_rates: {pass_rates[1:]}')
    format_rewards = 0.1 if len(limited_edits) else 0.0
    # discounted_rewards = sum(
    #     (gamma**i) * r for i, r in enumerate(step_intermediate_rewards)
    # )
    return sum(step_intermediate_rewards) + format_rewards, step_msg


def run_ruff_on_code_stdin(
    code: str,
    *,
    ruff_bin: str = "ruff",
    select: Optional[List[str]] = None,
    ignore: Optional[List[str]] = None,
    timeout_sec: int = 10,
) -> int:
    """
    Run ruff on a code string via stdin.
    Return number of lint issues.
    """
    cmd = [
        ruff_bin,
        "check",
        "--output-format",
        "json",
        "--stdin-filename",
        "tmp.py",
        "-",
    ]

    if select:
        cmd += ["--select", ",".join(select)]
    if ignore:
        cmd += ["--ignore", ",".join(ignore)]

    proc = subprocess.run(
        cmd,
        input=code,
        text=True,
        capture_output=True,
        timeout=timeout_sec,
    )

    # ruff exit codes:
    # 0 = no issues
    # 1 = lint issues found
    # 2 = ruff error
    if proc.returncode == 2:
        raise RuntimeError(f"ruff failed:\n{proc.stderr}")

    if not proc.stdout.strip():
        return 0

    issues = json.loads(proc.stdout)
    # print(f'Ruff Issues: {issues}')
    return len(issues)


async def test_for_run_testcase():
    buggy_code = """
a = input()b = input()
if a>b:
    print(a+b)
else:
    print(a+b)
"""
    test_cases = [
        {"input": {"stdin": "3\n2"}, "output": {"stdout": "\n1\n"}},
        {"input": {"stdin": "2\n3"}, "output": {"stdout": "5"}},
    ]
    model_output = """
<think>missing ,</think>
<answer>
OP: REPLACE
START_LINE: 1
END_LINE: 1
CONTENT: 
a,b = int(input()),int(input())
</answer> 

<think>logic error</think>
<answer>
OP: INSERT_BEFORE
START_LINE: 2
END_LINE: 3
CONTENT:

    print(a)
    print(b)

</answer> 

<think>logic error</think>
<answer>
OP: DELETE
START_LINE: 2
END_LINE: 3
CONTENT: 
</answer> 

<think>logic error</think>
<answer>
OP: REPLACE
START_LINE: 2
END_LINE: 3
CONTENT: 

if a > b:
    print(a-b)

</answer> 

Step 3: Final code
<think>This is the complete repaired program.</think>
<answer>
```python
a,b = int(input()),int(input())
if a>b:
    print(a-b)
else:
    print(a+b)
```
</answer> 
Step 4: Final code
<think>This is the complete repaired program.</think>
<answer>
```python
a,b = int(input()),int(input())
if a>b:
    print(a-b)
else:
    print(a+b)
```
</answer> 
Step 5: Final code
<think>This is the complete repaired program.</think>
<answer>
```python
a,b = int(input()),int(input())
if a>b:
    print(a-b)
else:
    print(a+b)
```
</answer> 
"""
    reward, info = await compute_reward(
        model_output=model_output,
        ground_truth={
            "test": test_cases,
            "buggy_code": buggy_code,
            "buggy_initial_pass_rate": 0.0,
            "buggy_ruff_issues": 2,
        },
    )

    print("reward:", reward)
    import json

    print("info:", json.dumps(info, indent=2, ensure_ascii=False))


# entrypoint
async def compute_score(data_source, solution_str, ground_truth, extra_info):
    score, info = await compute_reward(solution_str, ground_truth)
    if info["final_reward"] >= pass_rate_threshold and random.random() < 0.1:
        # if True:
        info_json = json.dumps(info, indent=2, ensure_ascii=False)
        requirement = ground_truth.get("requirement", "")
        buggy_code = ground_truth.get("buggy_code", "")
        log_info = f"Source:{data_source}\nRequirement:\n{requirement}\nBuggy Code:\n{buggy_code}\nAnswer:\n{solution_str}\nReward Info:\n{info_json}"
        print(log_info)
        # if swanlab.get_run() is not None:
        #     # add code to [verl/workers/reward_manager/naive.py] for pass the global_steps
        #     # global_steps = data.meta_info.get("global_steps", 0)
        #     # extra_info["global_steps"] = global_steps
        #     debug_text = swanlab.Text(log_info, caption=data_source)
        #     swanlab.log({"debug": debug_text})
    return score


if __name__ == "__main__":
    import asyncio

    # asyncio.run(test_for_run_testcase())
    code = """
if a > b:
    print(a)
"""
    print(run_ruff_on_code_stdin(code))
    pass
