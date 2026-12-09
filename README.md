# OPD–TabPFN

OPD–TabPFN 回归实验方案 v0.5 的代码。冻结的 TabPFN V2 与 Qwen3-8B 共用一组按固定顺序排列的带标签样本。学生在无标签适配行上学习预测，最终比较原始模型、同伪标签 SFT 和 GRPO。

## 数据阶段

Python 3.10+。先在本地运行合成链路。

```bash
python -m pip install -e .
opd prepare --synthetic --out data/synthetic
opd cache --prepared data/synthetic --tier 64 --out runs/synthetic-teacher
python -m unittest discover -s tests -v
```

Concrete 使用 [UCI 数据集 165](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) 中的原始 `Concrete_Data.xls`，或者原列序的 CSV。正式教师使用本地 [TabPFN V2 回归权重](https://huggingface.co/Prior-Labs/TabPFN-v2-reg)；按权重仓库的要求获取访问权限。

```bash
python -m pip install -e '.[concrete,teacher]'
opd prepare --concrete data/Concrete_Data.xls --out data/concrete
opd cache --prepared data/concrete --tier full \
  --checkpoint checkpoints/tabpfn-v2-regressor.ckpt --out runs/concrete-full-teacher
opd cache --prepared data/concrete --tier 64 \
  --checkpoint checkpoints/tabpfn-v2-regressor.ckpt --out runs/concrete-64-teacher
```

划分保留实际行数。按数值相等归组，同特征的多行不会跨划分。整池和 64 条档位共享前 64 条样本及顺序。适配、验证和测试查询文件只包含行 ID 与特征，验证和测试标签独立保存。教师缓存目录按上下文生成，每份包含源数据、权重、预测文件的哈希。合成教师为本地线性拟合，用于链路验证。

进展与验收条件见 [项目进度](docs/progress.md)。

## 长度预扫与数据导出

`--model` 指向本地 Qwen3-8B Hugging Face 快照。长度预扫只需 tokenizer 和配置，导出时还会校验模型权重文件并记录哈希。

```bash
python -m pip install -e '.[export]'
opd lengths --prepared data/concrete --model checkpoints/Qwen3-8B --out runs/concrete-lengths

TIER=full
MODEL="$PWD/checkpoints/Qwen3-8B"
CACHE="$PWD/runs/concrete-$TIER-teacher"
EXPORT="$PWD/runs/concrete-$TIER-export"
opd export --prepared data/concrete --tier "$TIER" --cache "$CACHE" --model "$MODEL" --out "$EXPORT"
```

导出分别写入四份 Parquet，覆盖 GRPO 与 SFT 的适配和验证行。测试集只参与长度预扫。GRPO 用行 ID 从教师缓存读取监督，SFT 用同一教师值 half-up 到两位小数。SFT 保留与 GRPO 完全相同的前缀 token，loss mask 只覆盖回答和 EOS。

## 训练与续跑

Linux 单节点、NVIDIA CUDA。先使用同一更新模式，对 `full` 和 `64` 各跑一次完整的 smoke 更新。全参和 LoRA 用成对配置运行。先登记允许的学生验证 MAE 变化和 GPU 成本，再查看验证结果和实机峰值以锁定上下文。

```bash
git clone --branch v0.10.0 --depth 1 https://github.com/verl-project/verl.git upstream/verl
VERL="$PWD/upstream/verl"
(cd "$VERL" && uv sync --frozen --all-packages --extra vllm --extra fsdp)
uv pip install --python "$VERL/.venv/bin/python" -e .
PY="$VERL/.venv/bin/python"
"$PY" integrations/install_verl_hook.py "$VERL"
"$PY" -m opd_tfm train --method grpo --profile smoke --mode lora \
  --data "$EXPORT" --cache "$CACHE" --model "$MODEL" --verl "$VERL" \
  --gpus 1 --steps 1 --save-every 1 --out "runs/grpo-$TIER-smoke"
```

安装脚本校验固定 veRL 提交和上游源码，在 vLLM replica 加载数值截停模块，在优化前增加采样审计。审计文件保存实际生成 token、有效 mask、rollout 与 actor 的 log probability、终止原因和原始 reward。组内诊断指标进入训练日志。单请求异常限次重试。整组缺少候选时训练失败并保留日志。

| GRPO 配置 | B | K | M | 每轮候选 | 每轮 optimizer 更新 |
|---|---:|---:|---:|---:|---:|
| `smoke` | 4 | 4 | 4 | 16 | 1 |
| `main` | 16 | 4 | 8 | 64 | 2 |
| `no-std` | 16 | 4 | 8 | 64 | 2 |
| `k8` | 8 | 8 | 4 | 64 | 2 |

`--steps` 对 GRPO 表示 rollout 轮次，对 SFT 表示 optimizer 步数。以下命令给出 LoRA 配对的短程启动方式。SFT 学习率需要由验证集单独选定，示例值只用于起跑。正式三种子复跑用 `--seed`，跨方法共享数据、教师缓存及更新模式。

```bash
"$PY" -m opd_tfm train --method sft --profile main --mode lora --lr 1e-5 \
  --data "$EXPORT" --model "$MODEL" --verl "$VERL" --gpus 1 --steps 50 --out "runs/sft-$TIER"
"$PY" -m opd_tfm train --method grpo --profile main --mode lora \
  --data "$EXPORT" --cache "$CACHE" --model "$MODEL" --verl "$VERL" \
  --gpus 1 --steps 25 --out "runs/grpo-$TIER"
```

可先在命令末尾加 `--print-command` 检查参数。续跑时使用原命令和 `--resume`。入口会核对 run 配置、数据及权重哈希和运行环境，从 veRL 最新完整 checkpoint 继续。目录内有 `run.json`、Hydra 解析后的配置、`trainer.log`、`state.json`、GRPO 的 `rollout-audit/`，以及含模型、优化器和数据加载器状态的 `checkpoints/`。

## 验证和配对评估

`evaluate` 支持 `median`、`teacher`、`base`、`sft`、`grpo`。所有学生正式评估都用 Transformers 单次 greedy、相同的 Qwen tokenizer、16 token 预算和数值协议。无效输出按方案使用本档标签中位数，为全部评估行计算正式 MAE。另报有效率、有效子集 MAE、RMSE、教师 MAE 和教师两位小数量化基准。

```bash
"$PY" -m opd_tfm evaluate --prepared data/concrete --tier "$TIER" --cache "$CACHE" \
  --model "$MODEL" --method base --split val --out "runs/e2-$TIER-val"
"$PY" -m opd_tfm checkpoint --run "runs/grpo-$TIER" --step 25 --verl "$VERL" \
  --out "runs/grpo-$TIER-step25"
"$PY" -m opd_tfm evaluate --prepared data/concrete --tier "$TIER" --cache "$CACHE" \
  --model "$MODEL" --checkpoint "runs/grpo-$TIER-step25" --method grpo --split val \
  --out "runs/e4-$TIER-val-step25"
"$PY" -m opd_tfm compare --reference "runs/e2-$TIER-val" \
  --candidate "runs/e4-$TIER-val-step25" --out "runs/e4-vs-e2-$TIER-val"
```

先在 `val` 配对比较两档和选择保存的 checkpoint，再冻结配置并用 `test` 统一运行 E0–E4。测试真值只由评估入口读取。比较结果中，误差差值采用候选方法减参照方法。两档对比时教师一致性距离各自使用该档的教师。

需要预检候选分布时，在相同验证行和同一模型上用 `opd diagnose --help` 查看入口。以 0.5、0.7、0.9 分别运行，记录不同预测数、零奖励方差组占比、对教师的误差和生成 token。温度诊断使用 Transformers，实机 vLLM 的实际采样分布以 GRPO audit 为准。
