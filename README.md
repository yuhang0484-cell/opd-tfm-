# OPD–TabPFN

冻结的 TabPFN V2 与 Qwen3-8B 每轮共用一组带标签示例。SFT 和 GRPO 使用同一份预先生成的上下文和查询计划，并在独立的测试上下文与查询上比较预测。

## 数据阶段

Python 3.10+。先在本地运行合成链路。

```bash
python -m pip install -e .
opd prepare --synthetic --out data/synthetic
opd cache --prepared data/synthetic --out runs/synthetic-teacher
python -m unittest discover -s tests -v
```

Concrete 使用 [UCI 数据集 165](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) 中的原始 `Concrete_Data.xls`，或者原列序的 CSV。正式教师使用本地 [TabPFN V2 回归权重](https://huggingface.co/Prior-Labs/TabPFN-v2-reg)；按权重仓库的要求获取访问权限。

```bash
python -m pip install -e '.[concrete,teacher]'
opd prepare --concrete data/Concrete_Data.xls --rounds 25 --out data/concrete-random-context
opd cache --prepared data/concrete-random-context \
  --checkpoint checkpoints/tabpfn-v2-regressor.ckpt --out runs/concrete-random-context-teacher
```

Concrete 的目标划分为 300 条训练示例候选、280 条适配查询、100 条验证查询、200 条测试示例候选和 150 条测试查询。同特征的多行按组分配，生成的 manifest 保存实际行数。查询文件仅含行 ID 与特征，验证及测试真值独立保存。

`schedule.json` 为每个数据集保存可复现的上下文计划。每轮从 50–150（含端点）均匀抽取一个整数，再从训练示例池无放回抽取相应数量的有序示例。适配查询以种子 `47` 打乱一次后循环取用，默认每轮 16 条。SFT、GRPO 和教师共用这份计划。验证与测试各固定 100 条上下文，分别来自训练示例池和独立测试示例池。教师为每个上下文重新拟合，按 `context_id` 和 `row_id` 缓存预测。

使用新的目录重新执行 `prepare`、`cache` 和 `export` 即可启用随机大小。显式指定 `--context-size 100` 可生成训练和评估均为 100 条的对照计划。链路短跑用 `--rounds 1 --queries-per-round 4` 另建计划，`k8` 用 `--queries-per-round 8`。历史 `grouped-v2` 使用原有固定计划，`grouped-v1` 可按 `--tier full` 或 `--tier 64` 读取。

同一训练入口也支持波士顿房价、电影片长、DrugLib 评论满意度和翼型噪声。数据下载、划分规则和逐数据集试跑命令见 [公开回归数据集](docs/datasets.md)。进展与验收条件见 [项目进度](docs/progress.md)。

## 长度预扫与数据导出

`--model` 指向本地 Qwen3-8B Hugging Face 快照。长度预扫只需 tokenizer 和配置，导出时还会校验模型权重文件并记录哈希。

```bash
python -m pip install -e '.[export]'
opd lengths --prepared data/concrete-random-context --model checkpoints/Qwen3-8B --out runs/concrete-random-context-lengths

MODEL="$PWD/checkpoints/Qwen3-8B"
CACHE="$PWD/runs/concrete-random-context-teacher"
EXPORT="$PWD/runs/concrete-random-context-export"
opd export --prepared data/concrete-random-context --cache "$CACHE" --model "$MODEL" --out "$EXPORT"
```

导出分别写入四份 Parquet，覆盖 GRPO 与 SFT 的适配和验证行。测试集只参与长度预扫。GRPO 用行 ID 从教师缓存读取监督，SFT 用同一教师值生成最接近的合法两位小数答案，区间内按 half-up 舍入。SFT 保留与 GRPO 完全相同的前缀 token，loss mask 只覆盖回答和 EOS。

`regression-v2` 提示词要求回答首字符直接开始数值，保留两位小数，生成预算仍为 16 token。使用新版提示词时，在新目录重新运行 `export`。同一数据计划可以复用现有教师缓存。 [Concrete 配对复测](docs/progress.md#concrete-数字开头提示词配对复测)

## 训练与续跑

Linux 单节点、NVIDIA CUDA。先用单轮随机上下文跑一次完整的 smoke 更新。正式 SFT 和 GRPO 从同一份导出读取相同顺序的轮次。

```bash
git clone --branch v0.10.0 --depth 1 https://github.com/verl-project/verl.git upstream/verl
VERL="$PWD/upstream/verl"
(cd "$VERL" && uv sync --frozen --all-packages --extra vllm --extra fsdp)
uv pip install --python "$VERL/.venv/bin/python" -e .
PY="$VERL/.venv/bin/python"
"$PY" integrations/install_verl_hook.py "$VERL"
SMOKE_PREP="$PWD/data/concrete-random-context-smoke"
SMOKE_CACHE="$PWD/runs/concrete-random-context-smoke-teacher"
SMOKE_EXPORT="$PWD/runs/concrete-random-context-smoke-export"
opd prepare --concrete data/Concrete_Data.xls --rounds 1 --queries-per-round 4 --out "$SMOKE_PREP"
opd cache --prepared "$SMOKE_PREP" \
  --checkpoint checkpoints/tabpfn-v2-regressor.ckpt --out "$SMOKE_CACHE"
opd export --prepared "$SMOKE_PREP" --cache "$SMOKE_CACHE" --model "$MODEL" --out "$SMOKE_EXPORT"
"$PY" -m opd_tfm train --method grpo --profile smoke --mode lora \
  --data "$SMOKE_EXPORT" --cache "$SMOKE_CACHE" --model "$MODEL" --verl "$VERL" \
  --gpus 1 --steps 1 --save-every 1 --out runs/grpo-smoke
```

安装脚本校验固定 veRL 提交和上游源码，为 SFT 接入顺序采样，为 GRPO 接入数值截停和优化前审计。审计文件保存轮次、实际生成 token、有效 mask、rollout 与 actor 的 log probability、终止原因和原始 reward。

| GRPO 配置 | B | K | M | 每轮候选 | 每轮 optimizer 更新 |
|---|---:|---:|---:|---:|---:|
| `smoke` | 4 | 4 | 4 | 16 | 1 |
| `main` | 16 | 4 | 8 | 64 | 2 |
| `no-std` | 16 | 4 | 8 | 64 | 2 |
| `k8` | 8 | 8 | 4 | 64 | 2 |

新计划的 `--steps` 表示双方各自消费的轮数。每轮 SFT 更新一次，`main` GRPO 更新两次。成对比较时使用相同轮数。以下 LoRA 命令共享训练计划，有效的 SFT 学习率需由验证集选择。

```bash
"$PY" -m opd_tfm train --method sft --profile main --mode lora --lr 1e-5 \
  --data "$EXPORT" --model "$MODEL" --verl "$VERL" --gpus 1 --steps 25 --out runs/sft
"$PY" -m opd_tfm train --method grpo --profile main --mode lora \
  --data "$EXPORT" --cache "$CACHE" --model "$MODEL" --verl "$VERL" \
  --gpus 1 --steps 25 --out runs/grpo
```

可先在命令末尾加 `--print-command` 检查参数。续跑时使用原命令和 `--resume`。入口会核对 run 配置、数据及权重哈希和运行环境，从 veRL 最新完整 checkpoint 继续。目录内有 `run.json`、Hydra 解析后的配置、`trainer.log`、`state.json`、GRPO 的 `rollout-audit/`，以及含模型、优化器和数据加载器状态的 `checkpoints/`。

## 验证和配对评估

`evaluate` 支持 `median`、`teacher`、`base`、`sft`、`grpo`。所有学生正式评估都用 Transformers 单次 greedy、相同的 Qwen tokenizer、16 token 预算和数值协议。无效输出按方案使用本档标签中位数，为全部评估行计算正式 MAE。另报有效率、有效子集 MAE、RMSE、教师 MAE 和教师两位小数量化基准。

```bash
"$PY" -m opd_tfm evaluate --prepared data/concrete-random-context --cache "$CACHE" \
  --model "$MODEL" --method base --split val --out runs/e2-val
"$PY" -m opd_tfm checkpoint --run runs/grpo --step 25 --verl "$VERL" \
  --out runs/grpo-step25
"$PY" -m opd_tfm evaluate --prepared data/concrete-random-context --cache "$CACHE" \
  --model "$MODEL" --checkpoint runs/grpo-step25 --method grpo --split val \
  --out runs/e4-val-step25
"$PY" -m opd_tfm compare --reference runs/e2-val \
  --candidate runs/e4-val-step25 --out runs/e4-vs-e2-val
```

上下文大小预检可用 `compare` 在独立计划间配对同一种验证基线。原始数据、验证查询特征和真值均通过哈希核对。先在 `val` 上确定用于对照的轮数和超参，再冻结配置并用 `test` 统一运行 E0–E4。`test` 自动使用登记在计划中的独立测试上下文和该数据集的测试查询，Concrete 使用 150 条。SFT 与 GRPO 的配对比较校验训练计划、已完成轮数、评估上下文和教师缓存。误差差值采用候选方法减参照方法。

需要预检候选分布时，在相同验证行和同一模型上用 `opd diagnose --help` 查看入口。以 0.5、0.7、0.9 分别运行，记录不同预测数、零奖励方差组占比、对教师的误差和生成 token。温度诊断使用 Transformers，实机 vLLM 的实际采样分布以 GRPO audit 为准。
