# 公开回归数据集

波士顿房价、电影片长和评论满意度按实验截图里的任务含义选取。老师使用的具体版本、特征和划分尚未核实。翼型噪声是新增的连续值回归任务。每份数据独立生成教师缓存和训练产物。

| `--dataset` | 原始文件 | 预测目标 | 训练示例池 / 适配查询 / 验证查询 / 测试示例池 / 测试查询 |
|---|---|---|---|
| `boston-housing` | `boston.txt` | 历史自住房屋价格中位数，千美元 | 150 / 90 / 48 / 140 / 78 |
| `movie-runtime` | `movies.csv` | 电影片长，分钟 | 300 / 280 / 100 / 200 / 150 |
| `druglib-satisfaction` | `druglib.zip` | 评论者总体满意度，1–10 分 | 300 / 280 / 100 / 200 / 150 |
| `airfoil-noise` | `airfoil_self_noise.dat` | 翼型缩放声压级，dB | 300 / 280 / 100 / 200 / 150 |

- **Boston Housing** 使用 StatLib 的 506 条原始记录，保留 12 个数值特征，去掉由种族占比构造的 `B` 字段。目标采用历史数据原始单位和 50 的上限。这一配置用于历史回归基准。 [StatLib 原始数据](https://lib.stat.cmu.edu/datasets/boston) · [scikit-learn 对该字段的说明](https://scikit-learn.org/1.0/modules/generated/sklearn.datasets.load_boston.html)
- **电影片长** 使用固定修订的 ggplot2movies CSV。输入为年份、历史观众评分、投票数及六个类型标记。片名和年份用于识别重复条目，模型输入省去片名与 `Short` 标记。按划分种子从去重后记录抽 1,030 条，允许输出 1–6,000 分钟。 [ggplot2movies 原始 CSV](https://github.com/hadley/ggplot2movies/blob/1cc9c5e31c3f479b9caa00ab11e3375c3aa0cdd1/data-raw/movies.csv) · [字段字典](https://cran.r-project.org/web/packages/ggplot2movies/ggplot2movies.pdf)
- **评论满意度** 使用 UCI DrugLib。输入为疗效、严重程度的有序编码，以及疗效和副作用评论的词数。按四个结构化特征检查官方训练和测试分区的重叠，重叠特征组只在官方测试侧有资格入选。再从官方训练侧抽 680 条，从官方测试侧抽 350 条。原始文本保留在本地下载包里。 [UCI DrugLib](https://archive.ics.uci.edu/dataset/461/drug%2Breview%2Bdataset%2Bdruglib)
- **翼型噪声** 使用 UCI Airfoil Self-Noise 的 NASA 风洞实验数据，共 1,503 条，输入为频率、攻角、弦长、来流速度和吸力面位移厚度。按划分种子无放回抽取 1,030 条，再按完整特征分组划分。数值协议使用 0–200 dB。 [UCI Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)

## 下载并准备

```bash
mkdir -p data/raw
curl -fL 'https://lib.stat.cmu.edu/datasets/boston' -o data/raw/boston.txt
curl -fL 'https://raw.githubusercontent.com/hadley/ggplot2movies/1cc9c5e31c3f479b9caa00ab11e3375c3aa0cdd1/data-raw/movies.csv' \
  -o data/raw/movies.csv
curl -fL 'https://archive.ics.uci.edu/static/public/461/drug+review+dataset+druglib+com.zip' \
  -o data/raw/druglib.zip
curl -fL 'https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip' \
  -o data/raw/airfoil.zip
unzip -n data/raw/airfoil.zip -d data/raw
```

运行 `shasum -a 256 data/raw/{boston.txt,movies.csv,druglib.zip,airfoil_self_noise.dat}` 可核对本次验证用的源文件。准备后的 manifest 也记录实际源文件哈希。原始数据、教师缓存和模型权重保存在本地目录。

| 文件 | SHA-256 |
|---|---|
| `boston.txt` | `1df1f5ccfcd1cb9e8f9eaa2c871bb3355eafdde755267bcd593f817b21b92a7b` |
| `movies.csv` | `7f7ff09191b4db5c8d93088b74ba9403b3b5b3f54955e11ea5a6233e3e3e9a74` |
| `druglib.zip` | `3500936fb8473414b731c89d8c4395ab2dd65e2a99e9d79ee998328408a7ddcc` |
| `airfoil_self_noise.dat` | `74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3` |

```bash
python -m pip install -e '.[teacher,export]'

OPD_DATASET=boston-housing
OPD_RAW=data/raw/boston.txt
# 电影用 movie-runtime 和 data/raw/movies.csv
# 满意度用 druglib-satisfaction 和 data/raw/druglib.zip
# 翼型噪声用 airfoil-noise 和 data/raw/airfoil_self_noise.dat

OPD_PREP="$PWD/data/$OPD_DATASET-random-context"
OPD_CACHE="$PWD/runs/$OPD_DATASET-random-context-teacher"
OPD_EXPORT="$PWD/runs/$OPD_DATASET-random-context-export"
OPD_MODEL="$PWD/checkpoints/Qwen3-8B"

opd prepare --dataset "$OPD_DATASET" --input "$OPD_RAW" --out "$OPD_PREP"
opd cache --prepared "$OPD_PREP" --out "$OPD_CACHE" \
  --checkpoint checkpoints/tabpfn-v2-regressor.ckpt
opd lengths --prepared "$OPD_PREP" --model "$OPD_MODEL" --out "runs/$OPD_DATASET-lengths"
opd export --prepared "$OPD_PREP" --cache "$OPD_CACHE" --model "$OPD_MODEL" --out "$OPD_EXPORT"
```

默认计划是 25 轮。对每个数据集，每轮先从 50–150 均匀抽取示例数，再从训练示例池无放回抽样，并配对 16 条适配查询。验证与测试各使用固定的 100 条上下文，真值单独保存。SFT 与 GRPO 共用相同示例、查询顺序和 TabPFN 均值缓存。SFT 将教师预测转换成最接近的合法两位小数答案。比如 Boston 教师预测 52.10 时，SFT 的目标为 50.00，GRPO 用缓存中的原始全精度均值计算奖励。

## 试跑与正式对照

按 [主 README 的训练环境](../README.md#训练与续跑) 安装固定 veRL 版本及 hook。以下命令使用该环境的 Python，并假设上面的本地模型、教师权重和路径变量已就绪。

```bash
OPD_VERL="$PWD/upstream/verl"
OPD_PY="$OPD_VERL/.venv/bin/python"
OPD_SMOKE_PREP="$PWD/data/$OPD_DATASET-random-context-smoke"
OPD_SMOKE_CACHE="$PWD/runs/$OPD_DATASET-random-context-smoke-teacher"
OPD_SMOKE_EXPORT="$PWD/runs/$OPD_DATASET-random-context-smoke-export"

opd prepare --dataset "$OPD_DATASET" --input "$OPD_RAW" \
  --rounds 1 --queries-per-round 4 --out "$OPD_SMOKE_PREP"
opd cache --prepared "$OPD_SMOKE_PREP" --out "$OPD_SMOKE_CACHE" \
  --checkpoint checkpoints/tabpfn-v2-regressor.ckpt
opd export --prepared "$OPD_SMOKE_PREP" --cache "$OPD_SMOKE_CACHE" \
  --model "$OPD_MODEL" --out "$OPD_SMOKE_EXPORT"

"$OPD_PY" -m opd_tfm train --method sft --profile smoke --mode lora --lr 1e-5 \
  --data "$OPD_SMOKE_EXPORT" --model "$OPD_MODEL" --verl "$OPD_VERL" \
  --gpus 1 --steps 1 --save-every 1 --out "runs/$OPD_DATASET-sft-smoke"
"$OPD_PY" -m opd_tfm train --method grpo --profile smoke --mode lora \
  --data "$OPD_SMOKE_EXPORT" --cache "$OPD_SMOKE_CACHE" --model "$OPD_MODEL" --verl "$OPD_VERL" \
  --gpus 1 --steps 1 --save-every 1 --out "runs/$OPD_DATASET-grpo-smoke"
```

正式训练使用 `--profile main --steps 25` 和 `$OPD_EXPORT`。GRPO 对应 `$OPD_CACHE`。SFT 的示例学习率用于试跑，正式值由验证集选定。GPU 张数按实机容量决定。

先用验证集选轮次并冻结配置。再依 [主 README 的评估命令](../README.md#验证和配对评估) 导出两个 checkpoint，使用本数据集相同的独立测试上下文和查询运行 `evaluate --split test`，然后以 SFT 为参照运行 `compare`，得到逐行误差差值和 `GRPO MAE − SFT MAE`。各数据集的误差按自己的目标单位报告。
