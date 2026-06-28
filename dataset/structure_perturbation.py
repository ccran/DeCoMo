"""
Preprocess dataset for debug task.
"""

import copy
import random
from typing import Dict
import ast
try:
    from .syntax_perturbation import gen_syntax_bug_line
except ImportError:  # Allow running this file directly.
    from syntax_perturbation import gen_syntax_bug_line

no_bugs_probs = 0.3


class BugVisitor(ast.NodeTransformer):
    def visit_BinOp(self, node):
        if random.random() >= no_bugs_probs:
            node.left, node.right = node.right, node.left
        self.generic_visit(node)
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float, complex)):
            if random.random() >= no_bugs_probs:
                node.value += random.choice([1, -1])
        self.generic_visit(node)
        return node


def gen_ast_bug_line_by_idx(lines, line_index):
    lines[line_index], buggy_info = gen_ast_bug_line(lines[line_index])
    return lines, buggy_info


def gen_ast_bug_line(line):
    try:
        tree = ast.parse(line)
    except Exception:
        return line, f"no ast bug line to [{line}]"
    visitor = BugVisitor()
    modified_tree = visitor.visit(tree)
    changed_code = ast.unparse(modified_tree)
    return changed_code, f"ast change line [{line}] to [{changed_code}]"


def count_lines(text):
    return len(text.split("\n"))


def random_line(text):
    lines = text.split("\n")
    if len(lines) <= 1:
        return lines, 0
    non_empty_lines = [i for i, line in enumerate(lines) if line.strip()]
    if not non_empty_lines:
        return lines, 0
    line_index = random.choice(non_empty_lines)
    return lines, line_index


def delete_line(lines, line_index):
    del lines[line_index]
    return lines, f"delete line {line_index}"


def exchange_line(lines, line_index):
    if line_index == len(lines) - 1:
        return lines, f"no exchange line {line_index}"
    lines[line_index], lines[line_index + 1] = lines[line_index + 1], lines[line_index]
    return lines, f"exchange line {line_index} with line {line_index+1}"


def gen_debug_line_by_idx(lines, line_index):
    lines[line_index], buggy_info = gen_syntax_bug_line(lines[line_index])
    return lines, buggy_info


def gen_structure_bug(code: str, **kwargs):
    all_bug_func = [
        gen_ast_bug_line_by_idx,
        gen_debug_line_by_idx,
        delete_line,
        exchange_line,
    ]
    if "perturbation_times" in kwargs:
        perturbation_times = kwargs["perturbation_times"]
    else:
        perturbation_times = count_lines(code)
    buggy_info = []
    buggy_code = code
    for _ in range(random.randint(1, perturbation_times)):
        lines, line_index = random_line(buggy_code)
        bug_func = random.choice(all_bug_func)
        bug_lines, buggy_item_info = bug_func(copy.deepcopy(lines), line_index)
        buggy_code = "\n".join(bug_lines)
        buggy_info.append(buggy_item_info)
    return buggy_code, buggy_info


if __name__ == "__main__":
    for _ in range(100):
        code = """def add(a, b):
            return a + b + 1"""
        buggy_code, buggy_info = gen_structure_bug(code)
        # print(buggy_code)
        print(buggy_info)
