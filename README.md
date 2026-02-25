# 🚀 Custom `verl` Framework (URMS & Code-Audit Edition)

> **⚠️ 官方出处声明 (Official Source Acknowledgment)**
> 本项目是基于 Volcengine (字节跳动) 开源的 **[`verl` (Volcano Engine Reinforcement Learning)](https://www.google.com/search?q=%5Bhttps://github.com/volcengine/verl%5D(https://github.com/volcengine/verl))** 框架的深度定制分支。
> `verl` 的底层分布式架构、PPO/GRPO 算法的张量并行（Megatron/FSDP）实现均归原作者所有。
> 本分支的核心修改在于**重构了 Reward 计算链路与 PPO Trainer 逻辑**，使其完美适配我们自研的 **Universal Reward Model Service (URMS)**，专门用于解决长文本代码审计、推理任务中的奖励稀疏和优势坍塌问题。

---

## 1. 为什么需要这个魔改版？

官方的 `verl` 默认偏向于使用同机部署的本地 Reward Model (RM) 进行同步打分，且通常针对二分类（好/坏）的简单奖励信号。

但在我们的**高级代码逻辑审计任务**中，我们需要：

1. **外挂式/异步混合打分**：结合了严格的代码规则检查（Rule-based）与大模型裁判（LLM-as-a-Judge）。
2. **细粒度多档打分（5分制）**：打破非黑即白的二分类，提供 `[0.0, 0.25, 0.5, 0.75, 1.0]` 的稠密奖励（Dense Reward），防止组内 Advantage 坍塌。
3. **极端异常防护**：对大模型经常出现的“长文本截断（Truncation）”和“幻觉（Hallucination）”进行强制分数熔断。

---

## 2. 核心源码修改说明 (Key Modifications)

我们在框架层做了大量侵入式修改，主要集中在 `verl/trainer/ppo/naive_trainer.py` (及相关 rollout/reward 脚本) 中。

### 🛠️ 2.1 重构 `naive_trainer_ppo`

官方的 `naive_trainer_ppo` 在 rollout 后会直接在本地显存中拉起 RM 进行前向传播。我们对其进行了以下魔改：

* **剥离本地 RM，接入异步 API (URMS)**：
在 `_compute_reward` 阶段，我们将 Actor 生成的 `prompts` 和 `responses` 批量打包，通过并发异步 HTTP 请求发送给 URMS。这使得 GPU 显存可以 100% 留给 Actor 和 Critic 模型，同时大幅提升了打分吞吐量。
* **Advantage (优势) 计算的防坍塌处理**：
由于引入了 5 分制，我们在组内计算 Advantage 时，加入了更平滑的归一化处理（Label Smoothing）。当检测到整组回包分差极小（例如全是0分）时，修正了除零风险和梯度爆炸问题。
* **截断惩罚机制 (Truncation Penalty)**：
在 Rollout 阶段提取生成的 `finish_reason`，如果因为达到 `max_tokens` 导致截断，Trainer 会直接在底层拦截，并强制将该样本的 Reward 设为 `0.0`，完全不经过 API 打分，直接阻断模型“水字数”的作弊路径。

### 📊 2.2 强化学习超参逻辑的定制

为了让模型在复杂的逻辑推理中“敢于探索”，我们修改了 Loss 的计算权重通道：

* **Max-Entropy 探索支持**：在 Actor Loss 中，放开了对 Entropy Coefficient 的硬编码限制，现在可以安全地传入更高的熵系数（如 `0.005`），鼓励模型跳出常规句式，探索新的代码审计路径。
* **自适应 KL 散度 (Adaptive KL)**：改进了 KL 惩罚项。由于代码审计任务需要模型大幅偏离原始的 SFT 基座，我们允许设置极低的 `kl_coef`（如 `0.005`），甚至允许在训练早期动态松绑 KL 约束，以避免模型“僵死”。

### 🔌 2.3 数据处理流水线 (Data Processing)

* **自定义字段透传**：支持在 Dataset 中携带 `ground_truth` 和 `extra_info`，并在 Rollout 时将其透传给 URMS 裁判系统，这是官方框架默认不支持的。

---

## 3. 安装与环境

由于我们修改了底层的分布式通信与处理逻辑，请在您的独立虚拟环境中重新安装此定制版：

```bash
git clone <your-custom-verl-repo-url>
cd custom-verl
pip install -e .

```

*依赖提示*：我们依赖了更稳定的 `vllm` V0 架构（通过 `VLLM_USE_V1=0` 禁用），以避免在 Kubernetes 环境下的多进程共享内存崩溃。

---

## 4. 训练启动指南 (Usage)

在启动 PPO/GRPO 训练时，您需要通过环境变量或 Config 传入 URMS 服务的相关配置。

### 4.1 配置文件变更 (Config Updates)

在您的 `train.yaml` 或启动脚本中，新增了以下控制参数：

```yaml
reward_model:
  # 切换为我们定制的 api_reward 模式
  rm_type: "api_reward" 
  # URMS 服务的内网地址
  api_url: "http://127.0.0.1:6009/compute_score" 
  # 超时与并发控制
  max_concurrent_requests: 128

algorithm:
  adv_estimator: "grpo"
  # 推荐搭配的魔改版超参
  kl_ctrl:
    kl_coef: 0.005 # 松开刹车
  entropy_coef: 0.005 # 踩下油门，最大熵探索

```

### 4.2 启动脚本示例

```bash
#!/bin/bash

# 禁用 V1 引擎以保证 K8s 下的稳定性
export VLLM_USE_V1=0

python3 -m verl.trainer.main_ppo \
    --config-path ./configs/code_judge_ppo.yaml \
    --actor.model.path /path/to/SFT-Model \
    --reward_model.api_url http://10.x.x.x:6009/compute_score \
    --trainer.total_epochs 15 \
    --trainer.rollout_batch_size 512

```

---

## 5. 故障排查 (Troubleshooting in Custom Verl)

1. **Rollout 阶段卡死 / Timeout**
* **原因**：发送给 URMS 的并发请求过多，或者打分服务所在的 GPU 节点 OOM。
* **解决**：检查打分 API 端的日志。调低 `max_concurrent_requests`，或检查网络连通性。


2. **Actor 突然报 Loss=NaN 或 Advantage 全部为 0**
* **原因**：5 分制打分下，如果模型输出格式全错，API 返回全 0。定制版 `naive_trainer` 会将全同分数的 Advantage 归零。
* **解决**：检查模型是否忘记了输出格式（Format Collapse）。可以适当调高 `kl_coef` 将其拉回基座分布，或者检查 API 的正则解析逻辑。


3. **内存/显存泄漏警告 (`leaked shared_memory objects`)**
* **原因**：底层 vLLM 引擎异常退出导致 IPC 内存未回收。
* **解决**：这是我们切换框架带来的已知特性。请严格确保启动前执行了 `export VLLM_USE_V1=0`，并手动清理 `/dev/shm`。