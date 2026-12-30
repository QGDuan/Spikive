# Spikive · V0.3

在 W/B 联合学习和残差 MLP 上加入局部双向注意力。 **换角 IoU 为 59.02% / 38.96%**，依次使用 W14 Mask 初始化和无 Mask 建图。28 个重建，465 个已登记的历史单击。所有接收器只使用定版步数。

[版本定义](versions/models.json) · [四版流程、分数与限制](docs/w14-budget.md) · [分支训练](train.py) · [分支解码](model.cjs) · [共享工作台与训练源码](outputs/spikive-w14-budget/README.md) · [FHGS](fhgs/README.md)

## 无数据检查

在仓库根目录使用 Python 3 和 Node.js 22。检查版本定义、公式、浏览器脚本、三维点选的历史回放摘要和同条件逐景统计。

```bash
python3 -B tools/check.py
node model.cjs
```

## 使用已有本机数据

分支入口固定为 V0.3。同一份工作台保留四个选择，默认打开 V0.0。SPIKIVE_ROOT 指向带有 outputs 的完整工作站目录，SPIKIVE_DATA 指向独立的数据盘根目录。点云、权重、原始相机、SAM2、历史回放和网站二进制包单独管理。

```bash
node model.cjs scan97 168596 w14
node model.cjs scan97 168596 clean
node --expose-gc tools/replay.cjs
```

第一个点为正点。后续点可按 `种子,+补选点,-排除点` 提交。参数均为三维点号。全量验证逐个检查 930 个单击及 56 个多点结果。使用训练数据时，按[准备说明](outputs/spikive-w14-budget/README.md)还原样本并安装 NumPy、SciPy 和 PyTorch。在隔离工作区运行 `python3 train.py scan97`，省略场景名训练全部 28 景。该分支入口只训练 V0.3，共用的研究脚本可核对四版。

[原版 V0.0](https://github.com/QGDuan/Spikive/tree/V0.0) · [V0.1](https://github.com/QGDuan/Spikive/tree/V0.1) · [V0.2](https://github.com/QGDuan/Spikive/tree/V0.2) · [V0.3](https://github.com/QGDuan/Spikive/tree/V0.3)
