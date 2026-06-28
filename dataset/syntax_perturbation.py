import ast
import keyword
import random
import re
import string


no_bug_probs = 0.3
bugs_error_type_description = {
    "no_bug": "The line is correct and bug-free.",
    "assignment comparison error": "Mistaken use of '=' vs '=='.",
    "colon error": 'Missing or extra ":" in statements (e.g., "if", "for", "def")',
    "brackets error": 'Incorrect use or mismatch of "[" or "]"',
    "parentheses error": 'Incorrect use or mismatch of "(" or ")"',
    "separation error": 'Misuse or omission of "," or ";"',
    "quotation error": "Incorrect or unmatched quotes ' or \"",
    "arithmetic error": 'Wrong arithmetic operation ("+", "-", "*", "/", etc.)',
    "comparison error": 'Incorrect use of comparison operators ("!=", "<", ">=", etc.)',
    "assignment error": 'Incorrect compound assignment ("+=", "-=", "//=", etc.)',
    "bitwise error": 'Misuse of bitwise operators ("&", "|", "^", etc.)',
    "membership error": 'Wrong usage of "in" or "not in"',
    "logical error": 'Wrong usage of logical operators ("and", "or", "not")',
    "identity error": 'Incorrect use of "is", "is not"',
    "boolean error": 'Wrong boolean usage ("True", "False")',
    "other error": 'Other syntax mistakes (e.g., "." misuse)',
    "indent error": "code indent error",
    "variable access error": "Accessing invalid or undefined variables/functions/members.",
    "keyword access error": "Misuse of reserved keywords or illegal access.",
}

ops_groups = {
    "assignment comparison error": ["==", "="],
    "colon error": [":", ""],
    "brackets error": ["[", "]", ""],
    "parentheses error": ["(", ")", ""],
    "separation error": [",", ";", ""],
    "quotation error": ["'", '"', ""],
    "arithmetic error": ["+", "-", "*", "/", "%", "**", "//"],
    "comparison error": ["!=", ">", "<", ">=", "<="],
    "assignment error": ["+=", "-=", "*=", "/=", "%=", "**=", "//="],
    "bitwise error": ["&", "|", "^", "~", "<<", ">>"],
    "membership error": ["not in", "in"],
    "logical error": ["and", "or", "not"],
    "identity error": ["is not", "is"],
    "boolean error": ["True", "False"],
    "other error": [".", ""],
}

# reverse ops
ops_groups_reversed = {op: k for k, ops in ops_groups.items() for op in ops if len(op)}
ops_kw_list = [op for ops in ops_groups.values() for op in ops if len(op)]
kw_list = [item for item in keyword.kwlist if item not in ops_kw_list]


def replace_right(source, old, new, count=1):
    if len(old) == 0:
        return source
    parts = source.rsplit(old, count)
    return new.join(parts)


def replace_left(source, old, new, count=1):
    if len(old) == 0:
        return source
    parts = source.split(old, count)
    return new.join(parts)


def replace_symbol_once(
    line, origin_symbol, replace_symbol_list, random_policy="random"
):
    replaced_symbol = origin_symbol
    while replaced_symbol == origin_symbol:
        replaced_symbol = random.choice(replace_symbol_list)
    if random_policy == "random":
        random_dir = random.choice(["left", "right"])
    else:
        random_dir = random_policy
    ret_msg = (
        rf'symbol "{origin_symbol}" deleted '
        if replaced_symbol == ""
        else f'symbol "{origin_symbol}" replaced with "{replaced_symbol}" '
    )
    if random_dir == "left":
        return replace_left(line, origin_symbol, replaced_symbol, 1), ret_msg
    else:
        return replace_right(line, origin_symbol, replaced_symbol, 1), ret_msg


def replace_symbol_mul(line, origin_symbol, replace_symbol_list, count=1):
    assert count >= 0, "Count must be greater than or equal to 0"
    final_msg = ""
    for _ in range(count):
        line, msg = replace_symbol_once(line, origin_symbol, replace_symbol_list)
        final_msg += f",{msg}"
    return line, final_msg[1:]


def insert_symbol(line, origin_symbol, insert_symbol_list):
    insert_after_symbol_list = [s + origin_symbol for s in insert_symbol_list]
    insert_before_symbol_list = [origin_symbol + s for s in insert_symbol_list]
    return replace_symbol_once(
        line, origin_symbol, insert_after_symbol_list + insert_before_symbol_list
    )


def count_prefix_space(line):
    counter = 0
    for ch in line:
        if ch == " ":
            counter += 1
        else:
            break
    return counter


def filter_substrings(lst):
    return [s for s in lst if not any(s in other for other in lst if s != other)]


def symbol_in_line(line, symbol_list):
    all_symbol = {}
    for symbol in symbol_list:
        if symbol == "":
            continue
        if symbol not in keyword.kwlist:
            if symbol in line:
                all_symbol[symbol] = line.count(symbol)
        else:
            if symbol + " " in line:
                all_symbol[symbol] = line.count(symbol + " ")
            elif " " + symbol in line:
                all_symbol[symbol] = line.count(" " + symbol)
    stay_keys = filter_substrings(all_symbol.keys())
    return {key: all_symbol[key] for key in stay_keys}


"""
Replace the indent of a line of code with a random number of spaces.
"""


def replace_indent(line, standard_indent=4):
    indent_cnt = count_prefix_space(line)
    random_replace_cnt = random.randint(0, indent_cnt) // standard_indent
    if random_replace_cnt == 0:
        return line, ""
    replaced_line, msg = replace_symbol_once(
        line, " " * random_replace_cnt * standard_indent, [""], "left"
    )
    msg = f"{replaced_line}, indent reduced by {random_replace_cnt * standard_indent} spaces, cause indent error"
    return replaced_line, msg


"""
Replace the left and right sides of a dot in a line of code with random.
"""


def replace_dot_side(line):
    match = re.search(r"(\w+)\.(\w+)", line)
    if match:
        left_side = match.group(1)
        right_side = match.group(2)
        if random.random() < 0.5:
            line = random_keyword_operation(line, left_side + ".")
        else:
            line = random_keyword_operation(line, "." + right_side)
        return line
    return line, ""


"""
Randomly insert, replace, or delete keywords in a line of code.
"""


def random_keyword_operation(line, keyword):
    random_func = random.choice(
        [random_insert_keyword, random_edit_keyword, random_delete_keyword]
    )
    return random_func(line, keyword)


def random_insert_keyword(line, keyword):
    letters = list(string.ascii_lowercase)
    random_position = random.randint(0, len(keyword))
    char_to_insert = random.choice(letters)
    replaced_keyword = (
        keyword[:random_position] + char_to_insert + keyword[random_position:]
    )
    return replace_symbol_once(line, keyword, [replaced_keyword])


def random_edit_keyword(line, keyword):
    letters = list(string.ascii_lowercase)
    random_position = random.randint(0, len(keyword) - 1)
    char_to_edit = keyword[random_position]
    while char_to_edit == keyword[random_position]:
        char_to_edit = random.choice(letters)
    replaced_keyword = (
        keyword[:random_position] + char_to_edit + keyword[random_position + 1 :]
    )
    return replace_symbol_once(line, keyword, [replaced_keyword])


def random_delete_keyword(line, keyword):
    random_position = random.randint(0, len(keyword) - 1)
    replaced_keyword = keyword[:random_position] + keyword[random_position + 1 :]
    return replace_symbol_once(line, keyword, [replaced_keyword])


def gen_syntax_bug_line(line):
    ret_msg = ""
    # 1. skip bug inplant no bugs
    if random.random() < no_bug_probs:
        return line, ""
    # 2. inplant bug
    all_possible_bugs = []
    # indent replace
    indent_replaced_line, ret_msg = replace_indent(line)
    if indent_replaced_line != line:
        all_possible_bugs.append((indent_replaced_line, ret_msg))
        # dot side replace except for import self init operation
    if (" import" not in line) and ("import " not in line) and ("self." not in line):
        dot_side_replaced_line, ret_msg = replace_dot_side(line)
        if dot_side_replaced_line != line:
            all_possible_bugs.append(
                (
                    dot_side_replaced_line,
                    f"{dot_side_replaced_line}, {ret_msg}, cause variable access error",
                )
            )
    # keyword operator replace
    line_kws = symbol_in_line(line, kw_list + ops_kw_list)
    for kw, cnt in line_kws.items():
        # operator replace
        if kw in ops_kw_list:
            replace_cnt = random.randint(1, cnt)
            error_type = ops_groups_reversed[kw]
            kw_groups = ops_groups[error_type]
            ops_kw_changed_line, ret_msg = replace_symbol_mul(
                line, kw, kw_groups, replace_cnt
            )
            all_possible_bugs.append(
                (
                    ops_kw_changed_line,
                    f"{ops_kw_changed_line}, {ret_msg}, cause {error_type}",
                )
            )
        # keywords replace
        else:
            kw_changed_line, ret_msg = random_keyword_operation(line, kw)
            all_possible_bugs.append(
                (
                    kw_changed_line,
                    f"{kw_changed_line}, {ret_msg}, cause keyword access error",
                )
            )
    if len(all_possible_bugs):
        return random.choice(all_possible_bugs)
    else:
        return line, ""


# Remove blank comment lines from the code.
def remove_code_comment_empty(code):
    changed_code = re.sub(r"(\'\'\'[\s\S]*?\'\'\'|\"\"\"[\s\S]*?\"\"\")", "", code)
    try:
        ast.parse(code)
        code = changed_code
    except SyntaxError:
        pass
    code_split = [
        line
        for line in code.split("\n")
        if len(line.strip()) and not re.match(r"^\s*#", line.strip())
    ]
    return "\n".join(code_split)


# generate bug code
def gen_syntax_bug(code: str, **kwargs):
    bug_code_lines = []
    bug_msgs = []
    all_lines = code.split("\n")
    for line in all_lines:
        bug_code, bug_msg = gen_syntax_bug_line(line)
        bug_code_lines.append(bug_code)
        bug_msgs.append(bug_msg)
    return "\n".join(bug_code_lines), bug_msgs


if __name__ == "__main__":
    # test code
    test_code = "print(a,b)"
    print(gen_syntax_bug(test_code))
