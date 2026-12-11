# OPD–Kumo Tabular

使用冻结的 NVIDIA Kumo Tabular 为 Qwen3-8B 生成教师监督。SFT 和 GRPO 训练同一组混合任务，使用完全相同的上下文、查询顺序和教师缓存。

## 六数据集联合训练

数据准备、缓存和导出使用 Python 3.11 或更高版本。教师可在 CPU 上运行，缓存预先生成后可复制到训练机。

```bash
python -m pip install -e '.[concrete,teacher,export]'
```

依 [六个公开回归数据集](docs/datasets.md) 下载原始文件并划分五组。生成联合计划和教师缓存：

```bash
OPD_MODEL="$PWD/checkpoints/Qwen3-8B"
OPD_PREP="$PWD/data/mixed-six"
OPD_CACHE="$PWD/runs/mixed-six-kumo"
OPD_EXPORT="$PWD/runs/mixed-six-export"

opd prepare-mixed --prepared data/full-six/{uci-concrete-165,boston-housing,movie-runtime,druglib-satisfaction,airfoil-noise,red-wine-quality} \
  --rounds 25 --queries-per-dataset 16 --out "$OPD_PREP"
opd cache --prepared "$OPD_PREP" --device cpu --out "$OPD_CACHE"
opd lengths --prepared "$OPD_PREP" --model "$OPD_MODEL" --out runs/mixed-six-lengths
opd export --prepared "$OPD_PREP" --cache "$OPD_CACHE" --model "$OPD_MODEL" --out "$OPD_EXPORT"
```

每轮从 50–150 均匀抽取总示例数，近似均分到六张表，余数随机分配。从每套训练上下文池无放回取样。六套训练查询各自固定种子打乱，按顺序取用，遍历后循环。抽样计划及六套划分一并保存在 `prepare-mixed` 输出里，复制整目录即可复现。

每轮的 96 条查询共用同一个混合上下文。Qwen prompt 按数据集标记分段，包含所有示例和一条待预测 query。Kumo Tabular 是单表模型，只读取混合上下文里与 query 同源的约 8–25 条示例，并一次预测该表的查询批次。教师用官方的 Small 回归权重、8 个估计器和 `q500` 中位数。缓存写入模型版本、权重 SHA-256 和每条预测。 [NVIDIA 回归示例](https://docs.nvidia.com/sdgm/structured-data-models/quickstart#try-a-regression-task)

SFT 和 GRPO 使用同一份上下文及教师值。SFT 只对转换成合法两位小数的教师答案及 EOS 计算损失。GRPO 用缓存的原始教师值计算负绝对误差。生成预算为 16 tokens。验证和测试各数据集沿用独立的同源 100 条上下文，分别从本数据集训练示例池和测试示例池抽取。

| 配置 | 六表中每表每轮 query | 每个混合轮的 query | GRPO 候选 | SFT 更新 | GRPO 更新 |
|---|---:|---:|---:|---:|---:|
| `smoke` | 4 | 24 | 96 | 6 | 6 |
| `main` | 16 | 96 | 384 | 6 | 12 |

主配置每个物理训练批次仍是 16 条查询，六个批次共享同一个上下文。25 个混合轮合计 2,400 条训练输入，以及 9,600 个 GRPO 候选。大池数据每轮只取计划内的查询。验证和测试保留完整分区，正式 MAE 按数据集各自的原始单位报告。

## 训练与短跑

训练入口使用 Linux、NVIDIA CUDA 和固定的 veRL 源码版本。设置 Python 环境并安装数值截停、审计和有序加载 hook：

```bash
git clone --branch v0.10.0 --depth 1 https://github.com/verl-project/verl.git upstream/verl
OPD_VERL="$PWD/upstream/verl"
(cd "$OPD_VERL" && uv sync --frozen --all-packages --extra vllm --extra fsdp)
OPD_PY="$OPD_VERL/.venv/bin/python"
uv pip install --python "$OPD_PY" -e .
"$OPD_PY" integrations/install_verl_hook.py "$OPD_VERL"
```

两条训练命令共用导出和模型目录。先用独立计划 `--rounds 1 --queries-per-dataset 4` 生成缓存与导出，两边使用 `--profile smoke --steps 1 --save-every 1`。主实验使用上文的 25 轮导出：

```bash
"$OPD_PY" -m opd_tfm train --method sft --profile main --mode lora --lr 1e-5 \
  --data "$OPD_EXPORT" --model "$OPD_MODEL" --verl "$OPD_VERL" \
  --gpus 1 --steps 25 --out runs/mixed-six-sft
"$OPD_PY" -m opd_tfm train --method grpo --profile main --mode lora \
  --data "$OPD_EXPORT" --cache "$OPD_CACHE" --model "$OPD_MODEL" --verl "$OPD_VERL" \
  --gpus 1 --steps 25 --out runs/mixed-six-grpo
```

命令中的 `--steps` 和 `--save-every` 按混合上下文轮计数，底层 checkpoint 批次数为轮数的六倍。可加 `--print-command` 核对配置。SFT 的正式学习率用验证集选择。保存的运行数据包含配置、教师和数据哈希、训练日志、续跑状态、checkpoint 和 GRPO 逐样本审计。续跑使用原命令及 `--resume`。

## 验证和配对测试

先在六套验证数据上检查结果、选择共同的保存轮次并冻结配置，再跑测试。以下示例导出第 25 轮的 checkpoint，比较其中一套数据。使用对应的 `--dataset` 可重复六套任务。

```bash
for method in sft grpo; do
  "$OPD_PY" -m opd_tfm checkpoint --run "runs/mixed-six-$method" --step 25 --verl "$OPD_VERL" \
    --out "runs/mixed-six-$method-step25"
done

OPD_DATASET=uci-concrete-165
for method in sft grpo; do
  "$OPD_PY" -m opd_tfm evaluate --prepared "$OPD_PREP" --cache "$OPD_CACHE" \
    --model "$OPD_MODEL" --method "$method" --checkpoint "runs/mixed-six-$method-step25" \
    --dataset "$OPD_DATASET" --split test --out "runs/$OPD_DATASET-$method-test"
done
"$OPD_PY" -m opd_tfm compare --reference "runs/$OPD_DATASET-sft-test" \
  --candidate "runs/$OPD_DATASET-grpo-test" --out "runs/$OPD_DATASET-grpo-vs-sft-test"
```

中位数、Kumo 和原始 Qwen 基线使用同一 `evaluate` 命令，方法分别是 `median`、`teacher` 和 `base`，仅原始 Qwen 需要传 `--model`。每套记录逐行预测、全分母 MAE、RMSE、解析有效率及对教师的误差。配对报告校验相同测试上下文、查询、教师缓存和混合训练轮次，并记录 `GRPO MAE − SFT MAE`。温度候选诊断用 `opd diagnose --help` 查看入口。

单数据集仍可直接从 `prepare` 输出运行缓存、导出、训练和评估。历史验证记录见 [项目进度](docs/progress.md)。
