import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--data_path", type=str, default="", help="Path to data")
parser.add_argument("--output_dir", type=str, default="", help="Output to data")
parser.add_argument(
    "--prompt_type",
    type=str,
    default="zero_shot",
    help="Prompt type",
    choices=["zero_shot", "cot"],
)
args = parser.parse_args()

refs = f"{args.output_dir}/error_code_localization/{args.prompt_type}/refs_{args.prompt_type}.txt"
pres = f"{args.output_dir}/error_code_localization/{args.prompt_type}/pres_{args.prompt_type}.txt"
path = args.data_path

refs = [i.strip() for i in open(refs, "r", encoding="utf8").readlines()]
pres = [i.strip() for i in open(pres, "r", encoding="utf8").readlines()]


def read_data_file(path):
    data = []
    with open(path, "r", encoding="utf8") as file:
        for line in file:
            item = json.loads(line)
            if item["task1_options"] != "":
                data.append(item)
    return data


data = read_data_file(path)
language = [i["language"] for i in data]

import numpy as np


def is_single_answer(answer):
    count = 0
    if "(A)" in answer:
        count += 1
    if "(B)" in answer:
        count += 1
    if "(C)" in answer:
        count += 1
    if "(D)" in answer:
        count += 1

    if count <= 1:
        return 1
    else:
        return 0


def calc_accuracy(refs, pres):
    if refs in pres and is_single_answer(pres):
        return 1
    else:
        return 0


dict = {}
all_score = []
for k in range(len(refs)):
    acc = calc_accuracy(refs[k], pres[k])
    if language[k] not in dict.keys():
        dict[language[k]] = []
    dict[language[k]].append(acc)
    all_score.append(acc)

# print(dict)
print("#" * 20 + " BUG Localization Task " + "#" * 20)
cpp_len = len(dict["cpp"]) if "cpp" in dict else 0
java_len = len(dict["java"]) if "java" in dict else 0
python_len = len(dict["python"]) if "python" in dict else 0
print(f"cpp_len:{cpp_len},java_len:{java_len},python_len:{python_len}")
print(
    f'BUG Location: all:{np.mean(all_score)*100:.1f} python:{np.mean(dict["python"])*100:.1f} cpp:{np.mean(dict["cpp"])*100:.1f} java:{np.mean(dict["java"])*100:.1f}'
)
