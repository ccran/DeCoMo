# export MODEL_NAME="Qwen2.5-7B-Instruct-decomo"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-shuffle"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-100"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-greedy"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-low-temp"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-high-temp"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-dapo"
# export MODEL_NAME="Qwen2.5-3B-Instruct-decomo"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-high-temp"
# export MODEL_NAME="Qwen2.5-Coder-7B-Instruct-decomo"
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo-linear"


# CoDebug
export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-CoDebug"
# export PROMPT_TYPE="cot"
export PROMPT_TYPE="zero_shot"
export DATA_PATH_124="/home/ccran/de-co-mo/benchmark/COAST/Data/DebugEval/eval/debugevalsuite_task124.jsonl"
export TEST_CASE_DIR="/home/ccran/de-co-mo/benchmark/COAST/Data/DebugEval/test_cases"
echo "MODEL_NAME=$MODEL_NAME, PROMPT_TYPE=$PROMPT_TYPE"
# Evaluation
# BUG Localization Task
python bug_loc_calculate_acc.py --data_path $DATA_PATH_124 --output_dir "${MODEL_NAME}-Output" --prompt_type $PROMPT_TYPE
# BUG Identification Task
python bug_iden_calculate_acc.py --data_path $DATA_PATH_124 --output_dir "${MODEL_NAME}-Output" --prompt_type $PROMPT_TYPE
# Code Recognition Task
python code_rev_calculate_acc.py --data_path $DATA_PATH_124 --output_dir "${MODEL_NAME}-Output" --prompt_type $PROMPT_TYPE
# Code Repair Task
python evaluation_coast_code_repair.py --test_case_dir $TEST_CASE_DIR --output_dir "${MODEL_NAME}-Output" --prompt_type $PROMPT_TYPE