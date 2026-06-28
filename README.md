# DeCoMo

## A Perturbation-Driven Reinforcement Learning Framework for Automatic Program Repair

DeCoMo is a perturbation-driven reinforcement learning framework for automatic program repair (APR). It constructs verifiable repair tasks by injecting syntax-, structure-, and semantics-level defects into correct programs, then trains code language models with execution-based final rewards and edit-level intermediate rewards. The repository contains the complete workflow for dataset construction, reinforcement learning with `verl`, evaluation on program-repair and code-editing benchmarks, and post-hoc statistical analysis.

> Paper, model checkpoints, and processed datasets will be linked here when they are publicly available.

## Overview

```mermaid
flowchart LR
    A[Correct programs<br/>and test cases] --> B[Dataset preprocessing]
    B --> C[Syntax perturbation]
    B --> D[Structure perturbation]
    B --> E[Semantic perturbation]
    C --> F[Mixed VERL dataset]
    D --> F
    E --> F
    N[Pre-built datasets<br/>on Hugging Face] --> F
    F --> G[RL training with VERL]
    H[Execution and edit-level<br/>reward functions] --> G
    G --> I[Trained checkpoint]
    I --> J[vLLM OpenAI-compatible server]
    J --> K[COAST / DebugEval]
    J --> L[CodeEditorBench]
    K --> M[Statistical analysis]
    L --> M
```

The pipeline has five stages:

1. Download our pre-built datasets from Hugging Face, or reproduce them from correct programs and tests with the scripts in `dataset/`.
2. Train the model with `verl` using the launchers in `train/` and reward functions in `reward/`.
3. Export or locate the trained checkpoint and serve it through an OpenAI-compatible vLLM endpoint.
4. Run inference and evaluation with COAST/DebugEval and CodeEditorBench under `eval/`.
5. Analyze repair accuracy, bug categories, and edit distance with `statistic/`.

## Repository structure

```text
.
├── dataset/                   # Dataset preprocessing and program perturbations
│   ├── preprocess_codecontests.py
│   ├── build_verl_datasets.py
│   ├── syntax_perturbation.py
│   ├── structure_perturbation.py
│   ├── semantic_perturbation.py
│   ├── sandboxfusion_util.py
│   └── openai_util.py
├── reward/                    # Execution-based and intermediate reward functions
│   ├── reward_w_intermediate_async.py
│   ├── reward_w_intermediate_async_linear.py
│   └── reward_wo_intermediate_async.py
├── train/                     # VERL/GRPO training and ablation launchers
│   ├── 0.decomo-wo-intermediate.sh
│   ├── 1.decomo-only-semantic.sh
│   ├── 2.decomo-only-structure.sh
│   ├── 3.decomo-only-syntax.sh
│   ├── 4.decomo.sh
│   ├── 4.decomo-dapo.sh
│   ├── 4.decomo-linear.sh
│   └── 5.decomo-7B-coder.sh
├── eval/
│   ├── COAST/                 # DebugEval inference and evaluation
│   └── CodeEditorBench/       # Code-editing inference and evaluation
└── statistic/                 # Accuracy, bug-type, and edit-distance analysis
```

## Environment

The experiments use Linux, NVIDIA GPUs, and CUDA. The core framework versions are:

| Package  | Version        |
| -------- | -------------- |
| `verl` | `0.8.0.dev0` |
| `vllm` | `0.11.0`     |

A minimal environment can be created as follows:

```bash
conda create -n decomo python=3.10 -y
conda activate decomo

pip install "verl==0.8.0.dev0" "vllm==0.11.0"
pip install datasets openai ruff requests jsonlines tqdm
```

The dataset builder, training rewards, and executable-code evaluation also require a running SandboxFusion service and its Python client. Follow the SandboxFusion installation instructions for the server/client pair used in your environment.

For semantic perturbation, configure an OpenAI-compatible model endpoint:

```bash
export OPENAI_BASE_URL=http://localhost:9012/v1
export OPENAI_API_KEY=none
export OPENAI_MODEL=your-generator-model
```

For execution-based validation and rewards, configure one or more comma-separated SandboxFusion endpoints:

```bash
export SANDBOX_FUSION_URLS=http://localhost:18038
```

The scripts support multiple SandboxFusion workers, for example:

```bash
export SANDBOX_FUSION_URLS=http://host-1:18038,http://host-2:18038
```

## 1. Dataset construction

### 1.1 Use our pre-built datasets

Dataset perturbation can be skipped by using the public processed [`randomcc/DeCoMo`](https://huggingface.co/datasets/randomcc/DeCoMo) dataset on Hugging Face. No authentication is required to load it.

The principal configurations are:

| Configuration                                                | Purpose                           | Train / validation examples |
| ------------------------------------------------------------ | --------------------------------- | --------------------------- |
| `preprocess-CodeContests-perturbation-mixed-task-42-2242`  | Full DeCoMo mixture (`2:2:4:2`) | 6,400 / 638                 |
| `preprocess-CodeContests-perturbation-mixed-task-42-00100` | Semantic-only ablation            | 6,400 / 640                 |
| `preprocess-CodeContests-perturbation-mixed-task-42-01000` | Structure-only ablation           | 6,400 / 640                 |
| `preprocess-CodeContests-perturbation-mixed-task-42-10000` | Syntax-only ablation              | 6,400 / 640                 |
| `preprocess-CodeContests-perturbation-none`                | Unperturbed examples              | 9,434 / 1,048               |

The training launchers expect one local `train.parquet` and `val.parquet` file. Export the full DeCoMo configuration in that layout with:

```bash
python - <<'PY'
from pathlib import Path
from datasets import load_dataset

config = "preprocess-CodeContests-perturbation-mixed-task-42-2242"
output_dir = Path("dataset/hf-perturbation-2242")
output_dir.mkdir(parents=True, exist_ok=True)

dataset = load_dataset("randomcc/DeCoMo", config)
dataset["train"].to_parquet(output_dir / "train.parquet")
dataset["validation"].to_parquet(output_dir / "val.parquet")
PY
```

This produces:

```text
<DATA_DIR>/
├── train.parquet
└── val.parquet
```

Then point the training launcher to that directory:

```bash
cd train
export DATA_DIR=../dataset/hf-perturbation-2242
bash 4.decomo.sh
```

This is the recommended path for reproducing training results. The following sections are only required when regenerating the perturbations from source data.

### 1.2 Preprocess CodeContests

The preprocessing script retains Python solutions with executable tests and writes a Parquet dataset:

```bash
python dataset/preprocess_codecontests.py \
    --input_dir sine/FusedCodeContests \
    --output_dir ./dataset/preprocess-CodeContests
```

`--input_dir` may be either a Hugging Face dataset identifier or a compatible local dataset directory.

### 1.3 Generate perturbations

`dataset/build_verl_datasets.py` supports four task types:

- `syntax`: injects syntax-level defects;
- `structure`: changes code structure while preserving the repair objective;
- `semantic`: generates semantics-level defects with an OpenAI-compatible model;
- `none`: retains unperturbed examples for mixing and calibration.

Example task-specific generation command:

```bash
python dataset/build_verl_datasets.py \
    --input_dir ./dataset/preprocess-CodeContests \
    --output_dir ./dataset/preprocess-CodeContests-perturbation \
    --task semantic \
    --batch_size 10 \
    --range_start 0 \
    --range_end 10000
```

The generated task directory contains `train.parquet` and `val.parquet`. Large jobs can be divided with `--range_start` and `--range_end`; partial progress and resume metadata are written when generation is interrupted.

The current script exposes `rl_perturbation`, `mix_perturbation`, `mix_task_datasets`, and `show_datasets` as separate workflow functions. Select the required operation in its `__main__` block when producing the four task-specific datasets and the final mixed dataset. The default DeCoMo mixture uses syntax, structure, semantic, and mixed perturbations in a `2:2:4:2` ratio, with a small set of unperturbed examples. The resulting mixed directory must contain:

```text
<DATA_DIR>/
├── train.parquet
└── val.parquet
```

## 2. Reinforcement learning

Training uses GRPO through `verl`. The main launcher is `train/4.decomo.sh`; its most important settings can be overridden with environment variables:

```bash
cd train

export DATA_DIR=../dataset/hf-perturbation-2242
export MODEL_PATH=../models/Qwen2.5-Coder-3B-Instruct
export MODEL_NAME=Qwen2.5-Coder-3B-Instruct
export CUSTOM_REWARD_PATH=../reward/reward_w_intermediate_async.py
export SANDBOX_FUSION_URLS=http://localhost:18038
export CUDA_VISIBLE_DEVICES=0,1
export TOTAL_TRAINING_STEPS=100

bash 4.decomo.sh
```

The launcher accepts additional Hydra overrides and forwards them to `verl.trainer.main_ppo`:

```bash
bash 4.decomo.sh \
    trainer.save_freq=10 \
    actor_rollout_ref.actor.optim.lr=1e-5
```

### Reward variants

| Reward implementation                     | Description                                                | Associated launcher             |
| ----------------------------------------- | ---------------------------------------------------------- | ------------------------------- |
| `reward_w_intermediate_async.py`        | Final execution reward plus edit-level intermediate reward | `4.decomo.sh`                 |
| `reward_w_intermediate_async_linear.py` | Linear intermediate-reward variant                         | `4.decomo-linear.sh`          |
| `reward_wo_intermediate_async.py`       | Final execution reward without intermediate reward         | `0.decomo-wo-intermediate.sh` |

The other launchers reproduce perturbation ablations, DAPO/high-temperature variants, shuffled data, and the 7B model setting. Review the GPU count, batch sizes, model path, data path, and logging backend in each script before launching a full experiment.

## 3. Serve the trained model with vLLM

Evaluation expects an OpenAI-compatible model server. Start the trained checkpoint **before** running either evaluation suite:

```bash
export CUDA_VISIBLE_DEVICES=0,1

python -m vllm.entrypoints.openai.api_server \
    --model /path/to/decomo-checkpoint \
    --served-model-name decomo \
    --tensor-parallel-size 2 \
    --host 0.0.0.0 \
    --port 9012
```

Verify that the service is ready:

```bash
curl http://localhost:9012/v1/models
```

The served model name passed to evaluation must match `--served-model-name` (in this example, `decomo`).

## 4. Evaluation

Benchmark data is not stored at the repository root. Download and arrange each benchmark according to its README before inference:

- `eval/COAST/README.md` for COAST and DebugEval;
- `eval/CodeEditorBench/README.md` for CodeEditorBench.

The provided shell scripts contain example machine-specific paths. Update their dataset paths, model name, base URL, and output directory for your environment.

### 4.1 COAST / DebugEval

Configure the variables at the top of `eval/COAST/decomo_inference.sh`:

```bash
export MODEL_NAME=decomo
export BASE_URL=http://localhost:9012/v1
export DATA_PATH_124=/path/to/debugevalsuite_task124.jsonl
export DATA_PATH_3=/path/to/debugevalsuite_task3.jsonl
```

Then run inference:

```bash
cd eval/COAST
bash decomo_inference.sh
```

For metric calculation, configure `MODEL_NAME`, `DATA_PATH_124`, and `TEST_CASE_DIR` in `decomo_evaluation.sh`, ensure SandboxFusion is running, and execute:

```bash
bash decomo_evaluation.sh
```

The suite covers bug localization, bug identification, code repair, code recognition, and reverse code recognition.

### 4.2 CodeEditorBench

Configure `MODEL`, `BASE_URL`, dataset split, prompt type, and decoding parameters in `eval/CodeEditorBench/decomo_inference.sh`, then run:

```bash
cd eval/CodeEditorBench
bash decomo_inference.sh
```

Equivalent direct invocation:

```bash
python vllm_inference.py \
    --base_model decomo \
    --dataset debug \
    --input_data_dir ./data \
    --output_data_dir ./judge/solution_folder \
    --ds_type primary \
    --prompt_type zero \
    --base_url http://localhost:9012/v1 \
    --batch_size 1 \
    --start_idx 0 \
    --end_idx -1
```

## 5. Statistical analysis

The scripts in `statistic/` consume benchmark outputs and write JSON or text reports. Paths shown below are examples and should be replaced with the outputs produced in the previous stage.

### DebugEval edit-distance analysis

```bash
python statistic/diff_statistic_debugeval.py \
    --source-jsonl /path/to/debugevalsuite_task3.jsonl \
    --generated-json /path/to/answer_zero_shot.jsonl \
    --output-json ./diffstatistic_debugeval.json
```

### CodeEditorBench edit-distance analysis

```bash
python statistic/diff_statistic_codeeditorbench.py \
    --source-jsonl /path/to/code_debug_primary.jsonl \
    --target-jsonl /path/to/model_predictions.jsonl \
    --output-json ./diffstatistic_codeeditorbench.json
```

### Bug-type analysis

```bash
python statistic/bug_type_statistic.py \
    --files /path/to/result_1.jsonl /path/to/result_2.jsonl \
    --output-json ./major_error_type_statistic.json
```

Additional accepted-repair inspection is available through `statistic/correct_statistic_debugeval.py`.

## Reproducibility notes

- Record the exact base model revision, CUDA/PyTorch stack, GPU topology, and decoding configuration for every run.
- Keep `verl==0.8.0.dev0` and `vllm==0.11.0` fixed when reproducing the reported experiments.
- Dataset generation and reward computation execute untrusted programs. Run SandboxFusion in an isolated environment and do not replace it with unsandboxed local execution.
- Training scripts default to two GPUs and use relative paths from the `train/` directory.
- Evaluation scripts include example absolute paths from the original experimental environment; replace them before use.

## Acknowledgements

This repository builds on VERL and vLLM for reinforcement learning and model serving. Evaluation integrates COAST/DebugEval and CodeEditorBench. We thank the maintainers of these projects and datasets.

## Citation

If you find this work useful, please cite:

```bibtex
@article{decomo,
  title   = {A Perturbation-Driven Reinforcement Learning Framework for Automatic Program Repair},
  author  = {ccran},
  journal = {arXiv preprint},
  year    = {2026}
}
```

Please replace the placeholder citation with the final author list and publication metadata when the paper is released.
