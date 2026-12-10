# 项目进度与验收

当前主流程使用 100 条示例的逐轮计划。用原始 UCI 工作簿核对了实际划分，训练候选 300、适配查询 280、验证查询 100、测试候选 200、测试查询 150。同特征的行都在同一份。使用替代教师和 tokenizer 验证了 25 轮计划的 Parquet 写入、读取与逐行配对。下表和实测数字均来自旧版 128／64 固定上下文预检。新计划的真实 TabPFN、Qwen tokenizer 和 CUDA 训练仍需重新验收。

## 历史固定上下文预检

| 阶段 | 代码交付 | 已验证 | 未验证 |
|---|---|---|---|
| A 数据与教师 | 分组划分、两档共享上下文、教师缓存、模板、长度预扫和 Parquet | UCI 原始工作簿划分、两档真实 TabPFN V2 教师缓存、Qwen3-8B tokenizer 和四份 Parquet 的读写 | 完整 Qwen 权重指纹与训练机数据加载 |
| B 截停与奖励 | vLLM 累积输出消费、数值协议、教师 reward、限次重试和优化前审计 | 模拟 token 流和样本标准差统计。两个 hook 在固定的 veRL checkout 应用并通过检查 | 实际 vLLM 请求、CUDA 上的采样与 actor 概率对拍 |
| C 训练和复跑 | GRPO 及 SFT 的 FSDP2 配置、保存与续跑入口 | 四种 GRPO 配置和 SFT 配置在固定 veRL 上通过 Hydra 解析 | CUDA 完整 optimizer step、分段峰值显存、实际权重变化、checkpoint 复跑 |
| D 评估 | checkpoint 导出、五种方法的逐行评估、同分母配对指标和候选诊断 | Concrete 验证集 E0／E1 的 128 行配对，以及无效回答计入正式分母 | 正式 checkpoint 重载、Qwen 验证 MAE 与最终 E0–E4 测试结果 |

## Concrete 长度实测

原始 UCI 工作簿 SHA-256 为 `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4`。划分及上下文种子为 42 和 43，实际行数为 128、512、128、262。Tokenizer 使用 Qwen3-8B 修订 `b968826d9c46dd6066d109eabc6255188de91218`。长度包含 chat template 和 assistant 生成前缀，测试集只读取查询特征。 [UCI 数据集](https://archive.ics.uci.edu/dataset/165/concrete%2Bcompressive%2Bstrength) · [Qwen3-8B 修订](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

| 上下文 | 划分 | p50 | p95 | 最大值 |
|---|---|---:|---:|---:|
| 128 条 | Adapt | 9,869 | 9,875 | 9,878 |
| 128 条 | Val | 9,869 | 9,874 | 9,877 |
| 128 条 | Test | 9,869 | 9,875 | 9,877 |
| 64 条 | Adapt | 5,007 | 5,013 | 5,016 |
| 64 条 | Val | 5,007 | 5,012 | 5,015 |
| 64 条 | Test | 5,007 | 5,013 | 5,015 |

## Concrete 教师验证集实测

TabPFN 10.3.0 的 V2 默认回归权重使用 CPU、种子 45。权重 SHA-256 为 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736`。每档生成 902 条教师缓存，以下误差来自相同的 128 条验证行。两档均检查了 GRPO 和 SFT 的 Parquet 行数、输入上限及目标两位小数的序列化。检查使用真实 tokenizer 和教师缓存，完整 Qwen 权重指纹步骤留给训练机。

| 上下文 | 中位数 MAE（MPa） | TabPFN V2 MAE（MPa） | 训练数据中最长 SFT 输入（含回答和 EOS） |
|---|---:|---:|---:|
| 128 条 | 12.7042 | 4.5002 | 9,884 |
| 64 条 | 12.8314 | 5.4743 | 5,022 |

全池档的教师验证 MAE 比 64 条档低 0.9742 MPa。上下文选择仍需结合原始 Qwen3-8B 的验证结果和完整训练步资源预检。

## 实机验收记录

1. 在查看验证 MAE 前登记本轮的显卡、驱动、CUDA、允许的学生 MAE 增量和单轮运行预算。
2. 用同一更新模式分别跑两个档位。记录 rollout、旧概率前向、反向和 optimizer 的耗时与峰值显存。逐样本检查 audit 中的截停 token、生成 mask 和 old log-prob 差异。完成 checkpoint 重载和恢复训练短跑。
3. 比较两档 TabPFN 与原始 Qwen3-8B 在同一验证行的 MAE、有效率和耗时。依据预登记条件锁定主档并记录原因。
4. 对统一划分和教师缓存运行 E0–E4，通过验证 MAE 选择已保存的 checkpoint。测试时维持相同分母。真实结果按种子记录，并对照已见适配行、optimizer 步数、训练 token、生成 token 和 GPU 时间。

本机为 macOS arm64。CUDA 上游集成固定至 veRL 提交 `769b3e600203af5257caad7b7cdb4588b75e4e2e`，训练入口限定单节点。当前暂未锁定正式上下文档。 [veRL v0.10.0 提交](https://github.com/verl-project/verl/commit/769b3e600203af5257caad7b7cdb4588b75e4e2e)

## 新增公开数据集验收

波士顿房价、电影片长和 DrugLib 评论满意度均通过原始文件到训练配置的链路检查。使用默认划分和 100 条上下文，检查了 25 轮的样本顺序、重复特征组跨划分隔离、教师预测缓存、两条训练路径的同序 Parquet 以及评估单位。DrugLib 的测试上下文和查询来自发布者的测试分区。 [源文件、哈希与命令](datasets.md)

验证使用 TabPFN V2 回归权重、TabPFN 10.3.0、scikit-learn 1.9.1（CPU）及 Qwen3-8B tokenizer 修订 `b968826d9c46dd6066d109eabc6255188de91218`。TabPFN 10.3.0 在这次测试环境中与 scikit-learn 1.10 的导入不兼容，`teacher` 安装项已限制兼容版本。

| 数据集 | 划分总行数 | 教师缓存条目 | 最长 prompt | 验证分母 | 中位数 MAE | TabPFN V2 MAE |
|---|---:|---:|---:|---:|---:|---:|
| 波士顿房价（千美元） | 506 | 526 | 10,857 | 48 | 4.958 | 2.486 |
| 电影片长（分钟） | 1,030 | 650 | 4,762 | 100 | 22.740 | 17.656 |
| DrugLib 满意度（分） | 1,030 | 650 | 2,932 | 100 | 2.320 | 0.928 |

三个数据集的 `smoke` 和 `main` 分别生成 SFT 与 GRPO 配置，12 组均通过固定 veRL 版本的 Hydra 解析。Concrete 原始工作簿的准备产物与此次变更前逐字节一致，19 项本地测试通过。

本次以真实教师缓存和 tokenizer 验证了 Parquet 数据，完整 Qwen 权重指纹与加载、CUDA 优化步和学生模型评估留待训练机验收。
