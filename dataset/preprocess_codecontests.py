import os
import argparse
from datasets import load_dataset
import ast


# sine/FusedCodeContests
def preprocess_codecontests(args):
    os.makedirs(os.path.expanduser(args.output_dir), exist_ok=True)
    dataset = load_dataset(args.input_dir, split="train")
    # filter examples without canonical_solution.python or empty test
    dataset = dataset.filter(
        lambda x: x["canonical_solution"]["python"]
        and len(x["canonical_solution"]["python"])
        and len(x["test"])
    )

    def transform_example(example):
        return {
            "code": example["canonical_solution"]["python"],
            "requirements": example.get("content", ""),
            "language": "python",
        }

    transformed_dataset = dataset.map(transform_example)
    transformed_dataset = transformed_dataset.remove_columns(
        ["content", "labels", "canonical_solution"]
    )
    transformed_dataset.to_parquet(os.path.join(args.output_dir, "train.parquet"))


def show_sample(args):
    from datasets import load_dataset

    for split in ["train", "test"]:
        dataset_path = os.path.join(args.output_dir, f"{split}.parquet")
        if os.path.exists(dataset_path):
            ds = load_dataset("parquet", data_files=dataset_path, split="train")
            print(f"Sample from {split} dataset:")
            print(ds[0].keys())
        else:
            print(f"Dataset file {dataset_path} not found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default="./CodeContests",
        help="Input dataset directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./preprocess-CodeContests",
        help="Output directory",
    )
    args = parser.parse_args()
    preprocess_codecontests(args)
    show_sample(args)
