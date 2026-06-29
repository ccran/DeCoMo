# DeCoMo

## A Perturbation-Driven Reinforcement Learning Framework for Automatic Program Repair

DeCoMo is a perturbation-driven reinforcement learning framework for automatic program repair (APR). It constructs verifiable repair tasks by injecting syntax-, structure-, and semantics-level defects into correct programs, then trains code language models with execution-based final rewards and edit-level intermediate rewards. The repository contains the complete workflow for dataset construction, reinforcement learning with `verl`, evaluation on program-repair and code-editing benchmarks, and post-hoc statistical analysis.
![DeCoMo framework](assets/framework.png)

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
    G --> I[Trained LoRA adapter]
    I --> J[vLLM OpenAI-compatible server]
    J --> K[COAST / DebugEval]
    J --> L[CodeEditorBench]
    K --> M[Statistical analysis]
    L --> M
```

The pipeline has five stages:

1. Download our pre-built datasets from Hugging Face, or reproduce them from correct programs and tests with the scripts in `dataset/`.
2. Train the model with `verl` using the launchers in `train/` and reward functions in `reward/`.
3. Locate the trained LoRA adapter and serve it with the base model through an OpenAI-compatible vLLM endpoint.
4. Run inference and evaluation with COAST/DebugEval and CodeEditorBench under `eval/`.
5. Analyze repair accuracy, bug categories, and edit distance with `statistic/`.

## Environment

The experiments use `verl==0.8.0.dev0` and `vllm==0.11.0`. Install the training environment by following the official [`VERL`](https://github.com/verl-project/verl) installation instructions. DeCoMo also requires [`SandboxFusion`](https://github.com/bytedance/SandboxFusion) for sandboxed code execution; install and start its server and Python client according to the upstream documentation.

## 1. Dataset construction

Choose either the pre-built dataset or build it from source.

### 1.1 Option A: Use our pre-built datasets

The processed datasets are available from [`randomcc/DeCoMo`](https://huggingface.co/datasets/randomcc/DeCoMo) on Hugging Face. Refer to the dataset page for the available configurations and usage instructions.

### 1.2 Option B: Build the datasets from source

#### 1.2.1 Preprocess CodeContests

The preprocessing script uses the processed [`sine/FusedCodeContests`](https://huggingface.co/datasets/sine/FusedCodeContests) dataset, retains Python solutions with executable tests, and writes a Parquet dataset:

```bash
python dataset/preprocess_codecontests.py \
    --input_dir sine/FusedCodeContests \
    --output_dir ./dataset/preprocess-CodeContests
```

`--input_dir` may be either a Hugging Face dataset identifier or a compatible local dataset directory.

#### 1.2.2 Generate perturbations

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

Training produces a LoRA adapter. Before running either evaluation suite, serve the base model with the adapter through vLLM's OpenAI-compatible API:

```bash
export CUDA_VISIBLE_DEVICES="..."
export BASE_MODEL_PATH="..."
export BASE_MODEL_NAME="..."
export LORA_ADAPTER_PATH="..."
export LORA_MODEL_NAME="..."
export PORT="..."

vllm serve "$BASE_MODEL_PATH" \
    --served-model-name "$BASE_MODEL_NAME" \
    --port "$PORT" \
    --gpu-memory-utilization 0.8 \
    --max-model-len 8192 \
    --enable-lora \
    --lora-modules "$LORA_MODEL_NAME=$LORA_ADAPTER_PATH" \
    --max-lora-rank 64
```

Verify that the service is ready:

```bash
curl "http://localhost:${PORT}/v1/models"
```

Set the model name used by the evaluation scripts to the value of `LORA_MODEL_NAME`, and set their base URL to `http://localhost:${PORT}/v1`.

## 4. Evaluation

Benchmark data and evaluation assets are not included in this repository. Before running inference or evaluation, follow the upstream benchmark repositories to download the required datasets, test cases, and evaluation files:

- [`COAST`](https://github.com/NEUIR/COAST) for COAST and DebugEval (see `eval/COAST/README.md` for the local setup);
- [`CodeEditorBench`](https://github.com/CodeEditorBench/CodeEditorBench) for CodeEditorBench (see `eval/CodeEditorBench/README.md` for the local setup).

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

To run the evaluation, configure `MODEL_NAME`, `DATA_PATH_124`, and `TEST_CASE_DIR` in `decomo_evaluation.sh`, ensure SandboxFusion is running, and execute:

```bash
bash decomo_evaluation.sh
```

The evaluation reports scores for four tasks: Bug Localization, Bug Identification, Code Repair, and Code Recognition.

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

## Related projects, benchmarks, and datasets

- VERL: [https://github.com/verl-project/verl](https://github.com/verl-project/verl)
- SandboxFusion: [https://github.com/bytedance/SandboxFusion](https://github.com/bytedance/SandboxFusion)
- COAST / DebugEval: [https://github.com/NEUIR/COAST](https://github.com/NEUIR/COAST)
- CodeEditorBench: [https://github.com/CodeEditorBench/CodeEditorBench](https://github.com/CodeEditorBench/CodeEditorBench)
- CodeContests: [https://github.com/google-deepmind/code_contests](https://github.com/google-deepmind/code_contests)
- FusedCodeContests: [https://huggingface.co/datasets/sine/FusedCodeContests](https://huggingface.co/datasets/sine/FusedCodeContests)

## Acknowledgements

This repository builds on VERL and vLLM for reinforcement learning and model serving, and uses [`SandboxFusion`](https://github.com/bytedance/SandboxFusion) for sandboxed code execution. Evaluation integrates [`COAST/DebugEval`](https://github.com/NEUIR/COAST) and [`CodeEditorBench`](https://github.com/CodeEditorBench/CodeEditorBench). We thank the maintainers of these projects and datasets.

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
