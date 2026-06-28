

# infer dataset path
export DATA_PATH_124="/home/ccran/de-co-mo/benchmark/COAST/Data/DebugEval/eval/debugevalsuite_task124.jsonl"
export DATA_PATH_3="/home/ccran/de-co-mo/benchmark/COAST/Data/DebugEval/eval/debugevalsuite_task3.jsonl"

# prompt type
# export PROMPT_TYPE="cot"
export PROMPT_TYPE="zero_shot"

# vllm settings
# export MODEL_NAME="Qwen2.5-Coder-3B-Instruct-decomo"
export MODEL_NAME="qwen3.5-9b"
export BASE_URL="http://localhost:9012/v1"
# low temperature configuration
export MAX_TOKENS=4096
export TEMPERATURE=0.2
export TOP_P=0.95

# greedy configuration
# export TEMPERATURE=0
# export TOP_P=1.0
# export MAX_TOKENS=4096

# high temperature configuration
# export TEMPERATURE=0.8
# export TOP_P=0.95
# export MAX_TOKENS=4096

# BUG Localization Task
python src/inference/main.py \
    --model $MODEL_NAME \
    --base_url $BASE_URL \
    --data_path $DATA_PATH_124 \
    --prompt_dir "src/prompts" \
    --output_dir "${MODEL_NAME}-Output" \
    --task "error_code_localization" \
    --prompt_type $PROMPT_TYPE \
    --platform "all" \
    --n 1 \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_tokens $MAX_TOKENS &

# BUG Identification Task
python src/inference/main.py \
    --model $MODEL_NAME \
    --base_url $BASE_URL \
    --data_path $DATA_PATH_124 \
    --prompt_dir "src/prompts" \
    --output_dir "${MODEL_NAME}-Output" \
    --task "error_type_identification" \
    --prompt_type $PROMPT_TYPE \
    --platform "all" \
    --n 1 \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_tokens $MAX_TOKENS &

# Code Repair Task
python src/inference/main.py \
    --model $MODEL_NAME \
    --base_url $BASE_URL \
    --data_path $DATA_PATH_3 \
    --prompt_dir "src/prompts" \
    --output_dir "${MODEL_NAME}-Output" \
    --task "code_repair" \
    --prompt_type $PROMPT_TYPE \
    --platform "all" \
    --n 1 \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_tokens $MAX_TOKENS &

# Code Recognition Task
python src/inference/main.py \
    --model $MODEL_NAME \
    --base_url $BASE_URL \
    --data_path $DATA_PATH_124 \
    --prompt_dir "src/prompts" \
    --output_dir "${MODEL_NAME}-Output" \
    --task "code_review" \
    --prompt_type $PROMPT_TYPE \
    --platform "all" \
    --n 1 \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_tokens $MAX_TOKENS &

python src/inference/main.py \
    --model $MODEL_NAME \
    --base_url $BASE_URL \
    --data_path $DATA_PATH_124 \
    --prompt_dir "src/prompts" \
    --output_dir "${MODEL_NAME}-Output" \
    --task "code_review_reverse" \
    --prompt_type $PROMPT_TYPE \
    --platform "all" \
    --n 1 \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_tokens $MAX_TOKENS &

wait