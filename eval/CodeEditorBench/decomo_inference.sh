# !/bin/bash
# model name
export MODEL="qwen3.5-9b"
export BASE_URL="http://10.111.0.1:9012/v1/"

# DS Type
export DS_TYPE=primary
# export DS_TYPE=plus

# Prompt Type
# export PROMPT_TYPE=zero
export PROMPT_TYPE=cot

# 默认greedy
export TEMPERATURE=0
export TOP_P=1.0
export MAX_TOKENS=4090

# 低温
# export MAX_TOKENS=4096
# export TEMPERATURE=0.2
# export TOP_P=0.95

# 高温
# export TEMPERATURE=0.8
# export TOP_P=0.95
# export MAX_TOKENS=4096

echo "MODEL=$MODEL, PROMPT_TYPE=$PROMPT_TYPE, DS_TYPE=$DS_TYPE"
python vllm_inference.py \
    --base_model $MODEL \
    --dataset "debug" \
    --input_data_dir "./data/" \
    --output_data_dir "./judge/solution_folder/" \
    --batch_size 1 \
	--ds_type $DS_TYPE \
    --prompt_type $PROMPT_TYPE \
    --start_idx 0 \
    --base_url $BASE_URL \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_tokens $MAX_TOKENS \
    --end_idx -1
