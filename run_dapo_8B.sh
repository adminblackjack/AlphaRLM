#!/usr/bin/env bash
set -euo pipefail
model_size=8B
max_prompt_length=6000
max_response_length=8192
overlong_buffer_len=1024
max_num_gen_batches=16
gen_prompt_bsz=8
train_prompt_mini_bsz=4
sp_size=2
gen_tp=1
actor_ppo_max_token_len=$((max_prompt_length + max_response_length))
infer_ppo_max_token_len=$actor_ppo_max_token_len

model_args=(
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length))
    trainer.save_freq=50
    trainer.total_epochs=3
)
source "$(dirname "${BASH_SOURCE[0]}")/launch.sh"
