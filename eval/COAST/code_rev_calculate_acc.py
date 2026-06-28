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

refs_path = (
    f"{args.output_dir}/code_review/{args.prompt_type}/refs_{args.prompt_type}.txt"
)
pres_path = (
    f"{args.output_dir}/code_review/{args.prompt_type}/pres_{args.prompt_type}.txt"
)
reverse_refs_path = f"{args.output_dir}/code_review_reverse/{args.prompt_type}/refs_{args.prompt_type}.txt"
reverse_pres_path = f"{args.output_dir}/code_review_reverse/{args.prompt_type}/pres_{args.prompt_type}.txt"
path = args.data_path

# BUG代码判断
# all:0.7808333333333334
# 2400
# all_1:0.795
# 2400
# all_2:0.96625
# 2400
# python_syntax:0.6174496644295302
# python_reference:0.6936936936936937
# python_logic:0.45112781954887216
# python_multiple:0.8525798525798526
# python_all:0.72
# cpp_syntax:0.743421052631579
# cpp_reference:0.7833333333333333
# cpp_logic:0.5357142857142857
# cpp_multiple:0.8966346153846154
# cpp_all:0.8
# java_syntax:0.6901408450704225
# java_reference:0.8222222222222222
# java_logic:0.5769230769230769
# java_multiple:0.9284009546539379
# java_all:0.8225


refs = ["Code-" + i.strip() for i in open(refs_path, "r", encoding="utf8").readlines()]
pres = [i.strip() for i in open(pres_path, "r", encoding="utf8").readlines()]

reverse_refs = [
    "Code-" + i.strip()
    for i in open(reverse_refs_path, "r", encoding="utf8").readlines()
]
reverse_pres = [
    i.strip() for i in open(reverse_pres_path, "r", encoding="utf8").readlines()
]


def read_data_file(path):
    data = []
    with open(path, "r", encoding="utf8") as file:
        for line in file:
            item = json.loads(line)
            if item["task4"] == "True":
                data.append(item)
    return data


import json
import numpy as np


def judge(ref, pre):
    if ref in pre:
        return 1
    else:
        return 0


count = 0
dict = {}
all_1 = []
all_2 = []
all = []

data = read_data_file(path)

for item in data:
    language = item["language"]
    major = item["major_error_type"]
    if language not in dict.keys():
        dict[language] = {}
    if major not in dict[language].keys():
        dict[language][major] = []
    dict[language][major].append(
        judge(refs[count], pres[count])
        and judge(reverse_refs[count], reverse_pres[count])
    )
    all_1.append(judge(refs[count], pres[count]))
    all_2.append(judge(reverse_refs[count], reverse_pres[count]))
    all.append(
        judge(refs[count], pres[count])
        and judge(reverse_refs[count], reverse_pres[count])
    )
    count += 1

print("#" * 20 + " Code Recognition Task " + "#" * 20)
print(f"all acc:{np.mean(all)} all len:({len(all)})")
print(f"all_seq acc:{np.mean(all_1)} all_seq len:({len(all_1)})")
print(f"all_reverse acc:{np.mean(all_2)} all_reverse len:({len(all_2)})")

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
    f"Code Recognition: all:{np.mean(all)*100:.1f} python:{python_all*100:.1f} cpp:{cpp_all*100:.1f} java:{java_all*100:.1f}"
)
