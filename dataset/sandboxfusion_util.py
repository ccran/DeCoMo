import ast
from sandbox_fusion import submit_safe, SubmitRequest, TestConfig
import random
import subprocess
from typing import Callable, Tuple, Dict, List, Optional
import json
import os


def get_pass_rate(
    all_tests: List,
    code: str,
    language: str = "python",
    sandbox_urls: Optional[List[str]] = None,
) -> Dict:
    if sandbox_urls is None:
        sandbox_urls = [
            url.strip()
            for url in os.getenv("SANDBOX_FUSION_URLS", "http://localhost:18080").split(",")
            if url.strip()
        ]
    if not sandbox_urls:
        raise ValueError("At least one Sandbox Fusion URL must be configured")
    zero_pass_dict = {
        "pass_rate": 0.0,
        "passed_test_cases_idx": [],
        "failed_test_cases_idx": list(range(1, len(all_tests) + 1)),
    }
    if code is None or len(code.strip()) == 0:
        zero_pass_dict["msg"] = "No code provided"
        return zero_pass_dict
    if all_tests is None or len(all_tests) == 0:
        zero_pass_dict["msg"] = "No tests provided"
        return zero_pass_dict
    # syntax check
    try:
        ast.parse(code)
    except Exception:
        zero_pass_dict["msg"] = "Syntax Error"
        return zero_pass_dict
    # run tests
    test_config = TestConfig(
        dataset_type="CommonOJDataset",
        provided_data={"test": all_tests},
        language=language,
        extra={"run_all_cases": True},
    )
    submit_request = SubmitRequest(
        id=0,
        dataset="dataset_id",
        config=test_config,
        completion=f"```{language}\n{code}\n```",
    )
    ans = submit_safe(submit_request, random.choice(sandbox_urls))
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
    }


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

    try:
        proc = subprocess.run(
            cmd,
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
    except Exception as e:
        print(f"ruff error: {e}")
        return 0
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


def select_test_samples(tests: List, max_num: int = 3, max_len: int = 2000) -> List:
    # Randomly select at most max_num test cases.
    selected = random.sample(tests, min(len(tests), max_num))
    result = json.dumps(selected)
    # Reduce the number of test cases if the maximum length is exceeded.
    while len(result) > max_len and len(selected) > 1:
        selected = selected[:-1]
    result = json.dumps(selected) if len(selected) else ""
    return result
