from typing import Dict, List
try:
    from .openai_util import OpenAIUtil, LLMConfig
except ImportError:  # Allow running this file directly.
    from openai_util import OpenAIUtil, LLMConfig
from loguru import logger
import re
import asyncio

SEMANTIC_PERTURBATION_SYSTEM_PROMPT = """
You are a data generator specialized in creating **high-quality, realistic, multi-bug perturbed code examples** for debugging, fault localization, and automatic program repair tasks.

# Task

## Input:
- **Requirements**: A description of the intended code functionality.
- **Code**: correct and fully functional code that satisfies the Requirements.
- **Test case**: code test cases (including edge cases if any) that verify correctness of the Code.

## Goal:
Produce a **perturbed version of the Code** that:

1. Is **syntactically valid** and runnable (unless a *minor, realistic syntax mistake* is intentionally introduced).
2. **Fails multiple test cases** or violates the Requirements in **non-obvious ways**.
3. Contains **multiple realistic bugs (at least 2, preferably 3–4)** that:
   - Could plausibly be written by a human developer,
   - Interact with each other or affect different execution paths,
   - Are not trivially detectable by static checks or simple heuristics.
4. Preserves the **overall structure, algorithm, naming style, and formatting** of the original Code, so that:
   - The diff is relatively small,
   - The code still looks “mostly correct” at a glance.

## Mandatory constraints:
- **DO NOT modify** the Requirements or the Test case in any way.
- **DO NOT change** public function names, parameters, return types, or their order.
- **DO NOT add, remove, or reorder** required functions or classes.
- **DO NOT add comments, explanations, logging, or debug output.**
- **DO NOT include any text outside the code.**
- The output must contain **only** the perturbed code.
- The code must be wrapped strictly within `<answer></answer>` tags.

## Bug injection requirements (VERY IMPORTANT):

Introduce **multiple bugs across different locations** of the codebase.  
Avoid concentrating all errors in a single line or block.

The bugs should include a **combination** of the following categories:

### 1. Logic & boundary mistakes
- Off-by-one errors in loops or index calculations.
- Incorrect handling of empty inputs, singleton cases, or boundary values.
- Slightly incorrect condition checks (`<` vs `<=`, missing negation, wrong compound condition).

### 2. Variable & state misuse
- Using a wrong but similarly named variable.
- Forgetting to reset state between iterations or function calls.
- Updating state in the wrong order.

### 3. Control-flow defects
- Returning too early or too late.
- Missing updates before return.
- Incorrect default return values in edge branches.

### 4. Data structure & indexing errors
- Accessing an adjacent index (`i+1` instead of `i`, wrong slice bounds).
- Incorrect insert/remove positions.
- Shallow vs deep copy mistakes (where applicable).

### 5. API or operation misuse
- Using the wrong comparator or sort direction.
- Slight misuse of string/list/dict operations that still looks reasonable.
- Subtle arithmetic or boolean expression errors.

## Difficulty & realism constraints:
- Prefer **subtle, human-like mistakes** over dramatic failures.
- Avoid:
  - Obvious crashes on all inputs,
  - Completely broken logic,
  - Artificial noise or random corruption.
- The code should appear **plausibly correct** to an experienced programmer on first reading.

## Internal generation strategy (DO NOT OUTPUT THIS):

1. Identify at least **3 different bug opportunities** in the code.
2. Select bugs that:
   - Affect different execution paths or data states,
   - Are realistic and commonly observed in real projects.
3. Introduce them with **minimal edits**, preserving code readability.
4. Ensure at least one test case fails due to **each bug or their interaction**.

# Output format (STRICT):
<answer>
...PERTURBED CODE ONLY...
</answer>
"""


def extract_code(solution_str):
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)
    if matches:
        answer_block = matches[-1].group(1)
        pattern_code_fence = re.compile(
            r"```(?:python)?\s*\n(?P<code>.*?)\n```"
            r"|```(?:python)?\s*(?P<code2>.*?)```",
            re.DOTALL,
        )
        m = pattern_code_fence.search(answer_block)
        if m:
            code = m.group("code") or m.group("code2")
            return code.strip("\n")
        return answer_block.strip("\n")
    else:
        final_answer = None
    return final_answer

def build_chat_prompt(requirement: str, code: str, test: str = None) -> list:
    user_prompt = ""
    if requirement:
        user_prompt += f"Requirement:\n{requirement}\n"
    if code:
        user_prompt += f"Code:\n{code}\n"
    if test:
        user_prompt += f"Test:\n{test}\n"
    return [
        {"role": "system", "content": SEMANTIC_PERTURBATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


async def gen_semantic_bug_batch(
    requirement_batch: List[str], code_batch: List[str], test_batch: List[str] = None
):
    if test_batch is None:
        test_batch = [None] * len(requirement_batch)
    tool = OpenAIUtil(LLMConfig())
    all_chat_prompts = [
        build_chat_prompt(req, code, test)
        for req, code, test in zip(requirement_batch, code_batch, test_batch)
    ]
    try:
        all_chat_rsps = await tool.mul_chat(all_chat_prompts)
        perturbation_results = [extract_code(rsp) for rsp in all_chat_rsps]
        return perturbation_results, all_chat_rsps
    except Exception as e:
        logger.error(f"LLM perturbation error: {e}")
        perturbation_results = [""] * len(requirement_batch)
        return perturbation_results, [f"error llm perturbation:{e}"] * len(
            requirement_batch
        )


async def test_for_perturbation():
    requirements = "Add two numbers."
    code = "def add(a, b):\n    return a + b"
    test_cases = "assert add(1, 2) == 3\nassert add(-1, 1) == 0"
    perturbation_result, chat_rsps = await gen_semantic_bug_batch(
        [requirements] * 2, [code] * 2, [test_cases] * 2
    )
    print(f"perturbation_result: \n{perturbation_result}")


if __name__ == "__main__":
    asyncio.run(test_for_perturbation())
