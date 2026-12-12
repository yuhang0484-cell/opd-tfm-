# OPD–TabPFN V2

对每个数据集单独训练与评估。以预训练的 Qwen3-8B 为起点分别运行 SFT 和 GRPO，在本数据集的留出测试查询上衡量同源泛化。两种方法共用同一份划分、上下文计划、查询顺序和 TabPFN V2 教师预测均值。

## 数据、教师与导出

数据准备、缓存和导出使用 Python 3.11 或更高版本。TabPFN V2 可在 CPU 上生成预测，缓存能复制到训练机。将官方原版回归权重保存为 `checkpoints/tabpfn-v2-regressor.ckpt`，缓存入口会检查其 SHA-256。 [Prior Labs 原版回归权重](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/4972a65a1b30806315c6f92499959ffbfc69a673/tabpfn-v2-regressor.ckpt)

```bash
python -m pip install -e '.[concrete,teacher,export]'
```

依 [六个公开回归数据集](docs/datasets.md) 下载原始文件。超过 2,000 条的表先以固定种子无放回抽取 2,000 条，再划分训练上下文池、适配查询、验证查询、测试上下文池和测试查询。同一特征组只进入一个分区。以下以 Concrete 为例，将 `OPD_DATASET` 换成其他数据集即可重复训练流程。

```bash
OPD_DATASET=uci-concrete-165
OPD_MODEL="$PWD/checkpoints/Qwen3-8B"
OPD_TEACHER="$PWD/checkpoints/tabpfn-v2-regressor.ckpt"
OPD_RUN="$PWD/runs/single-dataset-tabpfn-v2-50/$OPD_DATASET"
OPD_PREP="$OPD_RUN/prepared"
OPD_CACHE="$OPD_RUN/teacher"
OPD_EXPORT="$OPD_RUN/export"

opd cache --prepared "$OPD_PREP" --checkpoint "$OPD_TEACHER" --device cpu --out "$OPD_CACHE"
opd lengths --prepared "$OPD_PREP" --model "$OPD_MODEL" --out "$OPD_RUN/lengths"
opd export --prepared "$OPD_PREP" --cache "$OPD_CACHE" --model "$OPD_MODEL" --out "$OPD_EXPORT"
```

训练每轮在当前数据集内均匀抽取 50–150 的上下文大小，从该表的训练上下文池无放回选取带标签示例。适配查询从该表的查询集按固定种子打乱后取用，遍历后循环。验证使用训练上下文池中固定的 100 条示例，测试使用独立测试上下文池中固定的 100 条示例。适配、验证、测试的 query 与各自用于提示的示例互不重叠。

TabPFN V2 使用与两条学生路径相同的有序示例和 query，通过 `predict(output_type="mean")` 计算预测均值。缓存记录数据、计划和权重指纹。SFT 将均值转换为合法的两位小数，只对答案与 EOS 算损失。GRPO 使用同一个均值的原精度计算奖励。生成上限为 16 tokens。测试查询参与长度检查和教师预测，测试真值留给测试评估。

六套数据使用各自的 `regression-v3` 单表模板，采用 Concrete 的任务说明、同源示例、目标 query 和两位小数回答结构。Concrete 的提示词正文沿用已验证版本。

## SFT 和 GRPO 训练

训练入口使用 Linux、NVIDIA CUDA 和固定的 veRL 源码版本。用下面的命令安装 vLLM 数值截停、审计和 SFT 有序加载 hook。

```bash
git clone --branch v0.10.0 --depth 1 https://github.com/verl-project/verl.git upstream/verl
OPD_VERL="$PWD/upstream/verl"
(cd "$OPD_VERL" && uv sync --frozen --all-packages --extra vllm --extra fsdp)
OPD_PY="$OPD_VERL/.venv/bin/python"
uv pip install --python "$OPD_PY" -e .
"$OPD_PY" integrations/install_verl_hook.py "$OPD_VERL"
```

主实验为每个数据集准备 50 个上下文轮次，每轮 16 条 query。GRPO 对每条 query 在同一个 prompt 下采样 16 个候选，每批 rollout 执行 1 个 PPO inner epoch。两种方法各遍历这份训练计划一次。短跑时用同一数据源执行 `prepare --rounds 1 --queries-per-round 4`，在新目录重建教师缓存和导出，两种方法都使用 `--profile smoke --steps 1 --save-every 1`。

| 每个数据集 | 每轮 query | 50 轮优化器更新 | 50 轮生成候选 |
|---|---:|---:|---:|
| SFT | 16 | 50 | — |
| GRPO | 16 | 100 | 12,800 |

```bash
"$OPD_PY" -m opd_tfm train --method sft --profile main --mode lora --lr 1e-5 \
  --data "$OPD_EXPORT" --model "$OPD_MODEL" --verl "$OPD_VERL" \
  --gpus 1 --steps 50 --out "$OPD_RUN/sft"
"$OPD_PY" -m opd_tfm train --method grpo --profile main --mode lora \
  --data "$OPD_EXPORT" --cache "$OPD_CACHE" --model "$OPD_MODEL" --verl "$OPD_VERL" \
  --gpus 1 --steps 50 --max-num-seqs 4 --rollout-memory 0.5 --out "$OPD_RUN/grpo"
```

SFT 的示例学习率用验证集确认。使用 `--print-command` 可先核对训练参数，用 `--print-budget` 读出计划更新次数、候选数、epoch 和 query 覆盖率。续跑使用相同的训练参数及 `--resume`，旧的 K=4 GRPO 主实验可显式传入 `--rollouts-per-query 4`。运行目录保存配置、数据与教师哈希、预算、状态、训练日志、checkpoint 以及 GRPO 逐样本审计。单卡 80 GB 的长 prompt 短跑和 K=4／8／16 对照见 [训练预算与文献对照](docs/training-budget.md)。

## 同源验证与留出测试

先在本数据集的验证集上选择共同轮次和超参，冻结配置后用其留出测试集评估。SFT、GRPO 和原始 Qwen 使用相同的同源测试上下文与查询，按相同的生成和数值解析规则出预测。下面以第 50 轮 checkpoint 为例生成配对测试报告。

```bash
OPD_STEP=50
OPD_SPLIT=test
for method in sft grpo; do
  "$OPD_PY" -m opd_tfm checkpoint --run "$OPD_RUN/$method" --step "$OPD_STEP" --verl "$OPD_VERL" \
    --out "$OPD_RUN/$method-step$OPD_STEP"
  "$OPD_PY" -m opd_tfm evaluate --prepared "$OPD_PREP" --cache "$OPD_CACHE" \
    --model "$OPD_MODEL" --method "$method" --checkpoint "$OPD_RUN/$method-step$OPD_STEP" \
    --split "$OPD_SPLIT" --out "$OPD_RUN/$method-step$OPD_STEP-$OPD_SPLIT"
done
"$OPD_PY" -m opd_tfm compare --reference "$OPD_RUN/sft-step$OPD_STEP-$OPD_SPLIT" \
  --candidate "$OPD_RUN/grpo-step$OPD_STEP-$OPD_SPLIT" --out "$OPD_RUN/paired-step$OPD_STEP-$OPD_SPLIT"
```

用 `--split val` 运行验证。相同评估入口也支持 `median`、`teacher` 和 `base` 基线，原始 Qwen 基线需要 `--model`。每套数据单独输出逐行预测、全分母 MAE、RMSE、解析有效率和到教师的误差。配对报告核对相同数据集、测试行、上下文、教师缓存和已完成训练轮数，并记录 `GRPO MAE − SFT MAE`。项目状态见 [项目进度](docs/progress.md)。
