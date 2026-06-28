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

refs = f"{args.output_dir}/error_type_identification/{args.prompt_type}/refs_{args.prompt_type}.txt"
pres = f"{args.output_dir}/error_type_identification/{args.prompt_type}/pres_{args.prompt_type}.txt"
path = args.data_path

# BUG类型识别
# Qwen2.5-7B-Instruct
# all:0.12586206896551724
# python_syntax:0.1368421052631579
# python_reference:0.08947368421052632
# python_logic:0.16842105263157894
# python_multiple:0.09473684210526316
# python_all:0.12236842105263158
# cpp_syntax:0.055
# cpp_reference:0.06
# cpp_logic:0.35
# cpp_multiple:0.055
# cpp_all:0.13
# java_syntax:0.10526315789473684
# java_reference:0.06315789473684211
# java_logic:0.21052631578947367
# java_multiple:0.12105263157894737
# java_all:0.125

refs = [i.strip() for i in open(refs, "r", encoding="utf8").readlines()]
pres = [i.strip() for i in open(pres, "r", encoding="utf8").readlines()]


def read_data_file(path):
    data = []
    with open(path, "r", encoding="utf8") as file:
        for line in file:
            item = json.loads(line)
            if item["task2_choice"] != "":
                data.append(item)
    return data


data = read_data_file(path)

langs = [i["language"] for i in data]
errors = [j["major_error_type"] for j in data]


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

    if langs[k] not in dict.keys():
        dict[langs[k]] = {}
    if errors[k] not in dict[langs[k]].keys():
        dict[langs[k]][errors[k]] = []
    dict[langs[k]][errors[k]].append(acc)
    all_score.append(acc)

# print(dict)
print("#" * 20 + " BUG Identification Task " + "#" * 20)
print(f"all:{np.mean(all_score)}")
print(f'python_syntax:{np.mean(dict["python"]["syntax error"])}')
print(f'python_reference:{np.mean(dict["python"]["reference error"])}')
print(f'python_logic:{np.mean(dict["python"]["logic error"])}')
print(f'python_multiple:{np.mean(dict["python"]["multiple error"])}')
python_all = np.mean(
    dict["python"]["syntax error"]
    + dict["python"]["reference error"]
    + dict["python"]["logic error"]
    + dict["python"]["multiple error"]
)
print(f"python_all:{python_all}")

print(f'cpp_syntax:{np.mean(dict["cpp"]["syntax error"])}')
print(f'cpp_reference:{np.mean(dict["cpp"]["reference error"])}')
print(f'cpp_logic:{np.mean(dict["cpp"]["logic error"])}')
print(f'cpp_multiple:{np.mean(dict["cpp"]["multiple error"])}')
cpp_all = np.mean(
    dict["cpp"]["syntax error"]
    + dict["cpp"]["reference error"]
    + dict["cpp"]["logic error"]
    + dict["cpp"]["multiple error"]
)
print(f"cpp_all:{cpp_all}")


print(f'java_syntax:{np.mean(dict["java"]["syntax error"])}')
print(f'java_reference:{np.mean(dict["java"]["reference error"])}')
print(f'java_logic:{np.mean(dict["java"]["logic error"])}')
print(f'java_multiple:{np.mean(dict["java"]["multiple error"])}')
java_all = np.mean(
    dict["java"]["syntax error"]
    + dict["java"]["reference error"]
    + dict["java"]["logic error"]
    + dict["java"]["multiple error"]
)
print(f"java_all:{java_all}")


print(
    f"BUG Identification: all:{np.mean(all_score)*100:.1f} python:{python_all*100:.1f} cpp:{cpp_all*100:.1f} java:{java_all*100:.1f} "
)
