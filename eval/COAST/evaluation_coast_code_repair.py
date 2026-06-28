import json
import requests
import os


def read_jsonl_file(path):
    data = []
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            item = json.loads(line)
            data.append(item)
    return data


def list_folders(directory):
    """列出指定目录下的所有文件夹"""
    folders = [
        f for f in os.listdir(directory) if os.path.isdir(os.path.join(directory, f))
    ]
    return folders


def list_files(directory):
    """列出指定目录下的所有文件"""
    folders = [
        f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))
    ]
    return folders


def build_oj_row(all_inputs, all_outputs):
    """Build a row for the OJ dataset."""
    row = {
        "id": 1,
        "labels": {
            "problem_format": "Standard",  # Optional, "Standard" by default
        },
        "test": [],
    }
    for input_data, output_data in zip(all_inputs, all_outputs):
        row["test"].append(
            {"input": {"stdin": input_data}, "output": {"stdout": output_data}}
        )
    return row


if __name__ == "__main__":
    print("#" * 20 + " Code Repair Task " + "#" * 20)
    import argparse
    from tqdm import tqdm

    parser = argparse.ArgumentParser()
    parser.add_argument("--sandbox_url", type=str, default="http://localhost:18038/submit", help="Sandbox URL")
    parser.add_argument("--test_case_dir", type=str, default="", help="Path to data")
    parser.add_argument("--output_dir", type=str, default="", help="Output to data")
    parser.add_argument(
        "--abs_output_path", type=str, default="", help="abs Output to data"
    )
    parser.add_argument("--language", type=str, default="all", help="language")
    parser.add_argument(
        "--prompt_type",
        type=str,
        default="zero_shot",
        help="Prompt type",
        choices=["zero_shot", "cot"],
    )
    args = parser.parse_args()
    result_path = f"{args.output_dir}/code_repair/{args.prompt_type}/results_{args.prompt_type}.jsonl"
    answer_path = f"{args.output_dir}/code_repair/{args.prompt_type}/answer_{args.prompt_type}.jsonl"
    if args.abs_output_path:
        result_path = args.abs_output_path
        answer_path = args.abs_output_path[:-6] + "_answer.jsonl"
    data_list = read_jsonl_file(result_path)
    acc = {"cpp": 0, "python": 0, "java": 0, "all": 0}
    all = {"cpp": 0, "python": 0, "java": 0, "all": 0}
    answer_list = []
    for data in tqdm(data_list):
        question_id = data["question_id"]
        language = data["language"]
        question_content = data["question_content"]
        buggy_code = data["buggy_code"]
        major_error_type = data["major_error_type"]
        minor_error_type = data["minor_error_type"]
        # match language
        if language != args.language and args.language != "all":
            continue
        completion = data["responses"][0]
        # print(question_id,completion)
        tests_input_path = f"{args.test_case_dir}/Input/{question_id}"
        tests_output_path = f"{args.test_case_dir}/Output/{question_id}"
        all_inputs = []
        all_outputs = []
        for f_in, f_out in zip(
            sorted(list_files(tests_input_path)), sorted(list_files(tests_output_path))
        ):
            with open(os.path.join(tests_input_path, f_in), "r", encoding="utf8") as f:
                input_data = f.read()
            with open(
                os.path.join(tests_output_path, f_out), "r", encoding="utf8"
            ) as f:
                output_data = f.read()
            all_inputs.append(input_data.strip())
            all_outputs.append(output_data.strip())
        row_data = build_oj_row(all_inputs, all_outputs)
        response = requests.post(
            args.sandbox_url,
            json={
                "dataset": "dataset_id",
                "id": 0,
                "config": {
                    "dataset_type": "CommonOJDataset",
                    "provided_data": row_data,
                    "language": language,
                    "run_timeout": 10,
                },
                "completion": completion,
            },
        )
        output = response.json()
        code_exist = len(output["extracted_code"]) > 0
        answer_list.append(
            {
                "question_id": question_id,
                "language": language,
                "code_exist": code_exist,
                "accept": output["accepted"],
                "minor_error_type": minor_error_type,
                "major_error_type": major_error_type,
                "question_content": question_content,
                "buggy_code": buggy_code,
                "completion": completion,
            }
        )
        # print(f"Evaluate Question ID: {question_id} language:{language} code_exist:{code_exist} Accepted: {output['accepted']}")
        # print(json.dumps(output, indent=2, ensure_ascii=False))
        # print(output['extracted_code'])
        all["all"] += 1
        all[language] += 1
        if output["accepted"]:
            acc["all"] += 1
            acc[language] += 1
        # print([test['passed'] for test in output['tests']])
    with open(answer_path, "w") as f:
        f.write(json.dumps(answer_list, indent=2, ensure_ascii=False))
        f.flush()
    print(f"Total Accepted: {acc['all']}")
    all_acc = acc["all"] / all["all"] if all["all"] else 0
    python_acc = acc["python"] / all["python"] if all["python"] else 0
    java_acc = acc["java"] / all["java"] if all["java"] else 0
    cpp_acc = acc["cpp"] / all["cpp"] if all["cpp"] else 0
    print(f"Total Accepted Rate: {all_acc:.2f}")
    print(f"Python Accepted: {acc['python']} Rate: {python_acc:.2f}")
    print(f"Java Accepted: {acc['java']} Rate: {java_acc:.2f}")
    print(f"C++ Accepted: {acc['cpp']} Rate: {cpp_acc:.2f}")
    print(
        f"Code Repair Task: all:{all_acc*100:.1f} python:{python_acc*100:.1f} cpp:{cpp_acc*100:.1f} java:{java_acc*100:.1f}"
    )
