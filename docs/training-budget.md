# SFT、GRPO 文献预算与单卡 80 GB 配置

## 统一计数

SFT 的优化器更新按全局有效 batch 计数。GRPO 的一个 rollout 批次先对 B 条 query 各采样 K 个候选，再把这些候选分成每组 M 条 query 所对应的 mini-batch。完整消费一批且每批做 E 次 inner epoch 时，每轮生成 B×K 个候选、计划更新 (B/M)×E 次。外层数据 epoch 表示预制输入数据的遍历次数。本文分别标注论文直接给出的数字、根据配置计算的计划数量和未公开的值。过滤、重采样或跳过更新的运行，以实测流水账为准。

## SFT 公开实验

| 论文与设置 | 训练规模或 batch | 数据 epoch | 优化器更新 | 在线 rollout |
|---|---|---:|---:|---:|
| LIMA 65B | 1,000 条，batch 32 | 15，最终从第 5–10 个 epoch 选 checkpoint | 约 470，按样本数换算 | 0 |
| InstructGPT 1.3B／6B 的 SFT 基线 | 12,725 条，batch 32 | 16 | 约 6,363，按样本数换算 | 0 |
| DeepSeekMath-Instruct 7B | batch 256，训练样本拼到 4K | 未报告可比的数据遍历次数 | 500，论文直接报告 | 0 |
| Tülu 3 8B | 939,344 条混合数据，batch 128 | 2 | 约 14,677，按样本数换算 | 0 |
| DeepSeek-R1 的学生蒸馏 | 约 800,000 条教师生成样本，batch 64 | 2–3 | 名义约 25,000–37,500 | SFT 阶段 0 |

论文来源 [LIMA §3](https://arxiv.org/html/2305.11206#S3) · [InstructGPT 附录 B/C](https://arxiv.org/html/2203.02155#A3.SS1) · [DeepSeekMath §3.2](https://arxiv.org/html/2402.03300#S3.SS2) · [Tülu 3 数据与 SFT](https://arxiv.org/html/2411.15124#S4) · [DeepSeek-R1 附录 B.4](https://arxiv.org/html/2501.12948#A2.SS4)

换算值按数据量×epoch÷全局 batch，尾批、拼接和筛选可影响真实步数。LIMA 与 InstructGPT 的较多 epoch 也伴随独立验证。广覆盖 SFT 中有 2–3 个 epoch 的配方，不能只由论文中的 epoch 数推导本项目应更新多少次。

## GRPO 及其变体

| 论文或官方配方 | 每轮 query 与 K | 每轮候选 | 每轮优化器更新 | 公布的总预算与 epoch |
|---|---|---:|---:|---|
| DeepSeekMath-RL 7B | K=64，论文给训练 batch 1,024 | 论文未单列 rollout 批次的 query 数 | 每轮探索后一次策略更新 | 总 rollout 与数据 epoch 未报告 |
| DeepSeek-R1-Zero-Qwen-32B | 512 query × 16，按附录拆分反推 | 8,192 | 16 | 每批 1 个 inner epoch；附录未给可确认的全程候选总数 |
| DAPO Qwen2.5-32B | 512 query × 16 | 8,192 个进入训练的候选 | 16 | 官方脚本设外层 1 epoch；动态过滤会增加实际采样，全文未列精确全程候选数 |
| Dr. GRPO | K=8 | 依实际 query batch | 依实际 mini-batch | 1 个 inner epoch，论文附录未给全程候选总数 |
| JustRL-DeepSeek 1.5B | 256 query × 8 | 2,048 | 4，按公开脚本 B=256、M=64 和 1 个 inner epoch 换算 | 4,380 轮，约 897 万候选、17,520 次更新 |
| JustRL-Nemotron 1.5B | 256 query × 8 | 2,048 | 4，按同一配方换算 | 3,440 轮，约 705 万候选、13,760 次更新 |

论文与配置 [DeepSeekMath §4.2](https://arxiv.org/html/2402.03300#S4.SS2) · [DeepSeek-R1 附录 B.4](https://arxiv.org/html/2501.12948#A2.SS4) · [DAPO §4.1](https://arxiv.org/html/2503.14476#S4.SS1) · [DAPO 官方脚本](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh) · [Dr. GRPO 附录 G](https://arxiv.org/html/2503.20783#A7) · [JustRL 表 2、4、6](https://arxiv.org/html/2512.16649) · [JustRL 训练脚本](https://github.com/thunlp/JustRL/blob/main/train/examples/justrl/run_scaling_ssh_distill.sh) · [JustRL 默认 PPO 配置](https://github.com/thunlp/JustRL/blob/main/train/verl/trainer/config/ppo_trainer.yaml)

这些 GRPO 配方主要研究长链推理，生成预算与本项目的 16-token 数值回答差别很大。表格语义、特征分布和上下文对预测也有直接影响。主流论文提供计数和对照设计参考，当前任务的轮数需结合每张表覆盖率、解析有效率和同源验证 MAE。 [TabGemma 表格预测实验](https://arxiv.org/html/2511.03570)

## 本项目当前预算

| 计划前缀 | query 次数 | SFT 更新 | GRPO 更新 | K=4 候选 | K=8 候选 | K=16 候选 |
|---|---:|---:|---:|---:|---:|---:|
| 资源短跑，1 轮，每轮 4 条 | 4 | 1 | 1 | 16 | 32 | 64 |
| 25 轮，每轮 16 条 | 400 | 25 | 50 | 1,600 | 3,200 | 6,400 |
| 主实验，50 轮，每轮 16 条 | 800 | 50 | 100 | 3,200 | 6,400 | 12,800 |
| 100 轮，每轮 16 条 | 1,600 | 100 | 200 | 6,400 | 12,800 | 25,600 |

每套输入是随轮次变化的上下文和 query 组成的有序计划。50 轮主实验保留原划分、前 25 轮的上下文和 query 顺序，再按相同种子追加 25 轮。两条训练路径各遍历 50 轮导出一次，在相同轮次保存 checkpoint。

| 数据集 | 适配池大小 | 25 轮覆盖的不同 query | 50 轮覆盖的不同 query |
|---|---:|---:|---:|
| Concrete | 280 | 280 | 280 |
| Boston Housing | 90 | 90 | 90 |
| 电影片长 | 544 | 400 | 544 |
| DrugLib | 593 | 400 | 593 |
| 翼型噪声 | 408 | 400 | 408 |
| 红葡萄酒质量 | 435 | 400 | 435 |

50 轮覆盖六套数据各自的全部适配 query。Boston 的 90 条不同 query 平均各出现约 8.9 次，使用随轮次变化的上下文。用验证 MAE 判断已保存 checkpoint 的泛化表现，100 轮保留为可选延长预算。

## 单张 80 GB NVIDIA CUDA 卡

从 BF16 LoRA 开始，两种方法使用同一模式。Qwen3-8B 约 82 亿参数，BF16 底座权重约 16.4 GB。全参 AdamW 常见 FP32 两阶状态约需 65.6 GB，另需梯度、激活和训练引擎的显存。本项目固定 veRL 全参配置默认使用 FP32 参数存储和关闭卸载，单卡资源首跑优先用 LoRA。 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) · [固定 veRL FSDP 配置](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/config/engine/fsdp.yaml) · [AdamW 显存拆分](https://huggingface.co/docs/transformers/v4.57.1/en/model_memory_anatomy)

K 表示每条 query 最终采样几个候选。vLLM 并发上限控制同时处理的序列，是单独的资源参数。用 BF16、36 层和 8 个 KV heads（每 head 128 维）估算，普通 KV cache 每 token 是 144 KiB。如果每条序列约 16k tokens，4 条并发的 KV cache 原始上界约 8.8 GiB，16 条约 35 GiB，实际还受 block、前缀复用、调度以及显存配置影响。资源首跑用 `--max-num-seqs 4 --rollout-memory 0.5`，记录 rollout、旧策略前向、反向与更新峰值。先用 Boston 的 `--context-seed 6 --rounds 1 --queries-per-round 4` 验证 150 条上下文。GRPO 可加 `--rollouts-per-query 16` 测试主实验的每条 query 候选数。 [Qwen3-8B 模型配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) · [vLLM 调优文档](https://docs.vllm.ai/en/latest/configuration/optimization/)

## 调参和留出评估

1. 主配置使用 B=16、GRPO K=16、M=8 和 1 个 PPO inner epoch。每轮采样 256 个候选，组成两个各 128 个候选的 PPO 小批次。保留 16-token 生成上限和数值规则，温度从 0.7 起步，LoRA 学习率以两边各自的 `1e-5` 起点验证。用各自的验证 MAE 选择学习率和 checkpoint，比较时使用相同轮次。
2. 用固定验证 query 检查合法输出率、对教师误差和组内零方差比例。通过 `diagnose --max-rows 32 --samples 16` 生成每条 query 的 16 个候选，再按前 4 个、前 8 个和全部 16 个比较。诊断使用同一模型、软件环境与种子。
3. 使用 `--profile main --rollouts-per-query 4` 或 `--profile main --rollouts-per-query 8` 做固定查询计划的对照。原有 `k8` 配置每轮使用 8 条 query，搭配对应的独立训练计划。
4. 用两边同一个训练命令加 `--print-budget` 核对计划消耗的输入、适配池覆盖率、候选、更新和预制计划遍历比例。实际训练会同时保存 `budget.json`；rollout 审计与运行日志记录实测活动。用验证集选择轮次和配置后，才对两边相同的留出 query 和上下文计算最终 MAE。

上述为单卡起始配方和计划预算。实际 CUDA 权重加载、峰值、Qwen 生成、optimizer 更新和学生 MAE 需在训练机实测。
