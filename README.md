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
