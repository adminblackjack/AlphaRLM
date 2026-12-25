#!/usr/bin/env bash
# Sourced by run_dapo_8B.sh.
set -euo pipefail
example_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
: "${RUN_DIR:?Set RUN_DIR to an absolute directory outside the example}"
if [[ ${DRY_RUN:-0} == 1 ]]; then
    MODEL_PATH=${MODEL_PATH:-/models/Qwen3-$model_size}
fi
: "${MODEL_PATH:?Set MODEL_PATH to a local model directory}"
[[ $RUN_DIR == /* && $MODEL_PATH == /* ]] || { echo "Use absolute paths" >&2; exit 2; }
RUN_DIR=$(cd "$RUN_DIR" && pwd -P)
if [[ "$RUN_DIR/" == "$example_dir/"* ]]; then
    echo "Choose a run directory outside the example repository." >&2
    exit 2
fi
provider=${QLIB_PROVIDER:-$RUN_DIR/demo_market}
[[ $provider == /* ]] || { echo "Use an absolute QLIB_PROVIDER path" >&2; exit 2; }
for file in "$RUN_DIR/train.parquet" "$RUN_DIR/valid.parquet" "$example_dir/reward.py" \
    "$provider/calendars/day.txt" "$provider/instruments/all.txt"; do
    [[ -f $file ]] || { echo "Missing $file" >&2; exit 2; }
done

if [[ ${1:-} == --smoke ]]; then
    shift
    set -- trainer.total_training_steps=1 trainer.save_freq=-1 trainer.test_freq=-1 \
        trainer.resume_mode=disable actor_rollout_ref.actor.optim.lr_warmup_steps=0 "$@"
fi

args=(
    "data.train_files='$RUN_DIR/train.parquet'"
    "data.val_files='$RUN_DIR/valid.parquet'"
    "actor_rollout_ref.model.path='$MODEL_PATH'"
    "reward.custom_reward_function.path='$example_dir/reward.py'"
    "+reward.custom_reward_function.reward_kwargs.provider_uri='$provider'"
    "trainer.default_local_dir='$RUN_DIR/checkpoints/$model_size'"
    "hydra.run.dir='$RUN_DIR/logs/$model_size'"
    "trainer.logger=[console]"
    trainer.project_name=AlphaRLM
    "trainer.experiment_name=Qwen3-$model_size"
    data.prompt_key=prompt
    data.truncation=left
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.gen_batch_size=${gen_prompt_bsz}
    data.train_batch_size=4
    trainer.n_gpus_per_node=4
    actor_rollout_ref.rollout.n=16
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=0.0
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.28
    actor_rollout_ref.actor.clip_ratio_c=10.0
    algorithm.filter_groups.enable=True
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches}
    algorithm.filter_groups.metric=score
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.max_num_seqs=32
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len}
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_warmup_steps=10
    actor_rollout_ref.actor.optim.weight_decay=0.1
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz}
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.grad_clip=1.0
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.name=sglang
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size}
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1
    reward.reward_manager.name=dapo
    reward.reward_kwargs.overlong_buffer_cfg.enable=True
    reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len}
    reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0
    reward.reward_kwargs.overlong_buffer_cfg.log=False
    reward.reward_kwargs.max_resp_len=${max_response_length}
    trainer.nnodes=1
    trainer.val_before_train=False
    trainer.test_freq=25
    reward.custom_reward_function.name=compute_score
    "${model_args[@]}"
    "$@"
)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' python3 -m recipe.dapo.main_dapo "${args[@]}"
    printf '\n'
    exit 0
fi
: "${VERL_ROOT:?Set VERL_ROOT to a verl source checkout containing recipe/dapo}"
[[ -d $MODEL_PATH ]] || { echo "Missing model directory" >&2; exit 2; }
cd "$VERL_ROOT"
[[ -f recipe/dapo/main_dapo.py ]] || { echo "Missing verl DAPO recipe" >&2; exit 2; }
exec python3 -m recipe.dapo.main_dapo "${args[@]}"
