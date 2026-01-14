set -e

export WANDB_MODE=offline
export WANDB_API_KEY=95ece83da601a197e8a3
export HF_HUB_CACHE=/mnt/shared-storage-user/yuanfei/huangzixian/math/.cache/hub
export HF_DATASETS_CACHE=/mnt/shared-storage-user/yuanfei/huangzixian/math/.cache/datasets

experiment_name=qwen2.5_3b_ins_gsm8k_de_tapo_chrf++

python3 -m verl.trainer.main_ppo \
    data.train_files=data/gsm8k/train_de_systranstest.parquet \
    data.val_files=data/gsm8k/test_en_systranstest.parquet \
    data.train_batch_size=256 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    actor_rollout_ref.model.path=/mnt/shared-storage-user/yuanfei/hf_hub/Qwen2.5-3B-Instruct \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.entropy_checkpointing=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=64 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=64 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    comet_model.enable=False \
    comet_model.ckpt_path=./.cache/hub/Unbabel-XCOMET-XL/checkpoints/model.ckpt \
    comet_model.forward_micro_batch_size_per_gpu=32 \
    custom_reward_function.path=verl/verl/utils/reward_score/tapo_reward.py \
    custom_reward_function.name=compute_score \
    reward_model.launch_reward_fn_async=True \
    reward_model.reward_manager=tapo \
    reward_model.tapo_config.reward_type=chrf++ \
    reward_model.tapo_config.aggregate_method=add \
    reward_model.tapo_config.lambd=1.0 \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.adv_estimator=grpo \
    trainer.logger=["console","wandb"] \
    trainer.project_name='post_align' \
    trainer.experiment_name=${experiment_name} \
    trainer.val_before_train=False \
    trainer.validation_data_dir='validation/${trainer.project_name}/${trainer.experiment_name}' \
    trainer.rollout_data_dir='rollout/${trainer.project_name}/${trainer.experiment_name}' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=300 \
    trainer.test_freq=10 \
    trainer.total_epochs=10 2>&1 | tee logs/${experiment_name}.log

ckpt_dir=checkpoints/post_align/${experiment_name}
for checkpoint in $(ls -d $ckpt_dir/* | grep global_step | sort -V); do
    python -m verl.model_merger merge --backend fsdp --local_dir $checkpoint/actor --target_dir $checkpoint/actor/huggingface
    rm $checkpoint/actor/*.pt
done
