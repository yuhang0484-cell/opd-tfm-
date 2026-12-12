# 六个公开回归数据集

默认用种子 42 抽样和划分。源数据超过 2,000 条时，先对合格记录一次性均匀无放回抽取 2,000 条，再划分。同一套表内，特征相同的记录始终分在同一组。上下文示例含真实标签，适配、验证和测试查询只含特征。验证和测试真值独立保存。

| 数据集 | 目标 | 总数 | 训练上下文池 | 适配查询 | 验证查询 | 测试上下文池 | 测试查询 |
|---|---|---:|---:|---:|---:|---:|---:|
| `uci-concrete-165` | 混凝土抗压强度，MPa | 1,030 | 300 | 280 | 100 | 200 | 150 |
| `boston-housing` | 历史自住房价中位数，千美元 | 506 | 150 | 90 | 48 | 140 | 78 |
| `movie-runtime` | 电影片长，分钟 | 2,000 | 583 | 544 | 194 | 388 | 291 |
| `druglib-satisfaction` | 评论者满意度，1–10 分 | 2,000 | 635 | 593 | 212 | 320 | 240 |
| `airfoil-noise` | 翼型噪声缩放声压级，dB | 1,503 | 438 | 408 | 146 | 292 | 219 |
| `red-wine-quality` | 红葡萄酒感官质量，0–10 分 | 1,599 | 466 | 435 | 155 | 310 | 233 |

- Concrete、Boston 沿用原分组目标。Boston 保留 12 个数值特征，去掉由种族占比构造的 `B` 字段，数值目标上限沿用发布数据的 50。 [UCI Concrete](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) · [StatLib Boston](https://lib.stat.cmu.edu/datasets/boston)
- 电影保留每个片名和年份组合的第一条记录，从 58,788 条合格记录中抽样。输入是年份、观众评分、投票数和六个类型标记。 [固定版本 CSV](https://github.com/hadley/ggplot2movies/blob/1cc9c5e31c3f479b9caa00ab11e3375c3aa0cdd1/data-raw/movies.csv)
- DrugLib 从合并后的 4,143 条源记录中抽样。输入为疗效、严重程度编码，以及两类评论的词数。抽中的官方测试行及与官方测试特征完全一致的采样行保留在测试侧。 [UCI DrugLib](https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib)
- 翼型噪声使用 NASA 风洞数据的频率、攻角、弦长、来流速度和吸力面位移厚度。 [UCI Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)
- 红葡萄酒保留全部红酒记录与 11 个理化特征，把有序的质量评分作为数值回归。 [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)

电影、翼型噪声和红酒的五组目标比例沿用 Concrete 的比例，按各自总数折算。DrugLib 分别在开发侧和测试侧按相应比例划分。分组边界由重复特征组决定，实际数量以表格和 manifest 为准。抽样后的 manifest 记录源记录数、入选数、种子和入选行 ID 的哈希。

## 下载和划分

```bash
mkdir -p data/raw
curl -fL 'https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip' -o data/raw/concrete.zip
unzip -n data/raw/concrete.zip Concrete_Data.xls -d data/raw
curl -fL 'https://lib.stat.cmu.edu/datasets/boston' -o data/raw/boston.txt
curl -fL 'https://raw.githubusercontent.com/hadley/ggplot2movies/1cc9c5e31c3f479b9caa00ab11e3375c3aa0cdd1/data-raw/movies.csv' -o data/raw/movies.csv
curl -fL 'https://archive.ics.uci.edu/static/public/461/drug+review+dataset+druglib+com.zip' -o data/raw/druglib.zip
curl -fL 'https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip' -o data/raw/airfoil.zip
unzip -n data/raw/airfoil.zip airfoil_self_noise.dat -d data/raw
curl -fL 'https://archive.ics.uci.edu/static/public/186/wine+quality.zip' -o data/raw/wine.zip
unzip -n data/raw/wine.zip winequality-red.csv -d data/raw

OPD_RUNS="$PWD/runs/single-dataset-tabpfn-v2-50"
opd prepare --concrete data/raw/Concrete_Data.xls --out "$OPD_RUNS/uci-concrete-165/prepared"
opd prepare --dataset boston-housing --input data/raw/boston.txt --out "$OPD_RUNS/boston-housing/prepared"
opd prepare --dataset movie-runtime --input data/raw/movies.csv --out "$OPD_RUNS/movie-runtime/prepared"
opd prepare --dataset druglib-satisfaction --input data/raw/druglib.zip --out "$OPD_RUNS/druglib-satisfaction/prepared"
opd prepare --dataset airfoil-noise --input data/raw/airfoil_self_noise.dat --out "$OPD_RUNS/airfoil-noise/prepared"
opd prepare --dataset red-wine-quality --input data/raw/winequality-red.csv --out "$OPD_RUNS/red-wine-quality/prepared"
```

| 原始文件 | SHA-256 |
|---|---|
| `Concrete_Data.xls` | `710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4` |
| `boston.txt` | `1df1f5ccfcd1cb9e8f9eaa2c871bb3355eafdde755267bcd593f817b21b92a7b` |
| `movies.csv` | `7f7ff09191b4db5c8d93088b74ba9403b3b5b3f54955e11ea5a6233e3e3e9a74` |
| `druglib.zip` | `3500936fb8473414b731c89d8c4395ab2dd65e2a99e9d79ee998328408a7ddcc` |
| `airfoil_self_noise.dat` | `74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3` |
| `winequality-red.csv` | `4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e` |

以上命令会为每个数据集生成独立的 `grouped-v4` 划分和 50 轮训练计划。每套数据分别生成 TabPFN V2 预测均值缓存和 SFT／GRPO 导出，训练与留出评估均使用该数据集自己的目录。 [README](../README.md)
