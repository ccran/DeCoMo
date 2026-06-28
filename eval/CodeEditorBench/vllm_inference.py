import argparse
import importlib
import os
import re
import time

import jsonlines
import torch
from openai import OpenAI
from tqdm import tqdm

from dataset import JsonlDataset, my_collate_fn


def extract_code_from_output(output):
    if output is None or output.strip() == "":
        return ""
    answer_matches = re.findall(r"<answer>(.*?)</answer>", output, flags=re.DOTALL)
    if answer_matches:
        return answer_matches[-1].strip()
    return output


def evaluate(args, batch_prompts, client, generation_config):
    batch_output = []
    for prompt in batch_prompts:
        output = client.chat.completions.create(
            model=args.base_model,
            messages=[{"role": "user", "content": prompt}],
            **generation_config,
        )
        batch_output.append(output)
    return batch_output


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with the specified model and dataset."
    )
    parser.add_argument(
        "--base_model", required=True, type=str, help="Model name served by the API."
    )
    parser.add_argument(
        "--dataset",
        default="debug",
        choices=("debug", "translate", "polishment", "switch"),
        help="Name of dataset.",
    )
    parser.add_argument(
        "--input_data_dir", default="Input.jsonl", type=str, help="Path to input data."
    )
    parser.add_argument(
        "--output_data_dir",
        default="Output.jsonl",
        type=str,
        help="Path to output data.",
    )
    parser.add_argument(
        "--batch_size", default=16, type=int, help="Batch size for processing."
    )
    parser.add_argument(
        "--ds_type", default="primary", type=str, help="Dataset split type."
    )
    parser.add_argument(
        "--base_url",
        default="http://10.111.0.1:9012/v1/",
        type=str,
        help="Base URL for the OpenAI-compatible API.",
    )
    parser.add_argument(
        "--prompt_type",
        default="zero",
        choices=("zero", "three", "cot"),
        help="Prompt type.",
    )
    parser.add_argument(
        "--start_idx", default=0, type=int, help="Start index for data processing."
    )
    parser.add_argument(
        "--end_idx", default=-1, type=int, help="End index for data processing."
    )
    parser.add_argument(
        "--temperature",
        default=0.0,
        type=float,
        help="Sampling temperature for generation.",
    )
    parser.add_argument(
        "--top_p", default=0.9, type=float, help="Top-p for nucleus sampling."
    )
    parser.add_argument(
        "--max_tokens", default=2048, type=int, help="Maximum generated tokens."
    )

    args = parser.parse_args()
    print(args)

    module = importlib.import_module(f"prompt_function.prompt_{args.dataset}")
    # Choose prompt function
    model_id = args.base_model.lower()
    if "qwen" in model_id:
        model_choice = "Qwen"
    elif "wizard" in model_id:
        model_choice = "wizardcoder"
    elif "magic" in model_id:
        model_choice = "magicoder"
    elif "octo" in model_id:
        model_choice = "octocoder"
    elif "codefuse" in model_id:
        model_choice = "codefuse"
    elif "deepseek" in model_id:
        model_choice = "deepseek"
    elif "phind" in model_id:
        model_choice = "phind"
    elif "instruct-hf" in model_id:
        model_choice = "codellama-inst"
    elif "codellama-34b-hf" in model_id:
        model_choice = "codellama"
    elif "bloom" in model_id:
        model_choice = "bloom"
    elif "opencode" in model_id:
        model_choice = "deepseek"
    else:
        model_choice = "default"

    if args.prompt_type == "cot" and hasattr(module, "generate_prompt_cot"):
        prompt_function = module.generate_prompt_cot
    elif args.prompt_type == "cot" and args.dataset != "debug":
        raise ValueError(f"cot prompts are not supported for dataset: {args.dataset}")
    else:
        prompt_function = module.generate_prompt_group1

    # Set hyperparameters
    print(
        f"sample parameters: temperature={args.temperature}, top_p={args.top_p}, max_tokens={args.max_tokens}"
    )
    generation_config = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }

    # Input file name
    input_data_path = os.path.join(
        args.input_data_dir, f"code_{args.dataset}_{args.ds_type}.jsonl"
    )
    model_name = args.base_model.split("/")[-1].replace("-", "_").replace(".", "_")
    # Output file name
    # Make sure the directory exists
    end = args.end_idx if args.end_idx != -1 else "end"
    if args.prompt_type == "zero":
        output_data_path = os.path.join(
            args.output_data_dir,
            f"code_{args.dataset}/{model_name}_{args.ds_type}_{args.start_idx}_{end}.jsonl",
        )
    elif args.prompt_type == "three":
        output_data_path = os.path.join(
            args.output_data_dir,
            f"code_{args.dataset}/Few_Shot_{model_name}_{args.ds_type}_{args.start_idx}_{end}.jsonl",
        )
    elif args.prompt_type == "cot":
        output_data_path = os.path.join(
            args.output_data_dir,
            f"code_{args.dataset}/Cot_{model_name}_{args.ds_type}_{args.start_idx}_{end}.jsonl",
        )
    else:
        raise ValueError("Invalid prompt type.")

    os.makedirs(os.path.dirname(output_data_path), exist_ok=True)

    print(f"Input file: {input_data_path}")
    print(f"Output file: {output_data_path}")

    meta_data_flag = False
    if os.path.exists(output_data_path):
        output_data = jsonlines.open(output_data_path, mode="a", flush=True)
        with open(output_data_path, "r") as f:
            line_count = sum(1 for _ in f)
            print(
                f"Output file exists. Appending to {output_data_path}. Line count: {line_count}"
            )
        if line_count >= 1:
            meta_data_flag = True
        # Update start index
        args.start_idx = max(0, line_count - 1)
    else:
        output_data = jsonlines.open(output_data_path, mode="w", flush=True)

    # Load data
    if args.end_idx == -1:
        args.end_idx = None
    dataset = JsonlDataset(input_data_path)[args.start_idx : args.end_idx]
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, collate_fn=my_collate_fn
    )

    client = OpenAI(api_key="none", base_url=args.base_url)

    start_time = time.time()

    # Inference
    for batch in tqdm(dataloader, desc="Inference"):
        batch_prompts = prompt_function(batch, model_choice, args.prompt_type)
        batch_output = evaluate(args, batch_prompts, client, generation_config)
        # Get output
        if not meta_data_flag:
            meta_data_flag = True
            meta_data = {
                "model": args.base_model,
                "model_url": f"https://huggingface.co/{args.base_model}",
                "greedy_search_decoding": generation_config["temperature"] == 0,
                "num_output": 1,
                "temperature": generation_config["temperature"],
                "top_p": generation_config["top_p"],
            }
            output_data.write(meta_data)
        for idx, output in enumerate(batch_output):
            output = output.choices[0].message.content
            output = extract_code_from_output(output)
            if args.dataset == "debug":
                new_data = {
                    "problem_id": batch["idx"][idx].item(),
                    "completion_id": 0,
                    "language": batch["code_language"][idx],
                    "error_type": batch["type"][idx],
                    "difficulty": batch["difficulty"][idx],
                    "prompt": batch_prompts[idx],
                    "code": output,
                }
            elif args.dataset == "translate":
                new_data = {
                    "problem_id": batch["idx"][idx].item(),
                    "completion_id": 0,
                    "source_lang": batch["source_lang"][idx],
                    "target_lang": batch["target_lang"][idx],
                    "difficulty": batch["difficulty"][idx],
                    "prompt": batch_prompts[idx],
                    "code": output,
                }
            elif args.dataset == "polishment":
                new_data = {
                    "problem_id": batch["idx"][idx].item(),
                    "completion_id": 0,
                    "language": batch["source_lang"][idx],
                    "difficulty": batch["difficulty"][idx],
                    "prompt": batch_prompts[idx],
                    "code": output,
                }
            elif args.dataset == "switch":
                new_data = {
                    "problem_id": batch["idx"][idx].item(),
                    "completion_id": 0,
                    "language": batch["language"][idx],
                    "pair": batch["pair_id"][idx],
                    "prompt": batch_prompts[idx],
                    "code": output,
                }
            else:
                raise ValueError("Invalid dataset type.")
            output_data.write(new_data)

    end_time = time.time()
    print("Time used: ", end_time - start_time)
    if len(dataloader) == 0:
        print("No data in the dataset.")
    else:
        print("Each batch time: ", (end_time - start_time) / len(dataloader))
    output_data.close()


if __name__ == "__main__":
    main()
