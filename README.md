# Spikive

高斯基元上的单击三维实例分割。这里记录改名前的算法、可视化工作台和评测源代码。

| 本提交中的名字 | 模型含义 | 入口 |
| --- | --- | --- |
| V0.0 | W14 定版，用掩码形成地址与突触，再拟合接收参数 | [初始响应](outputs/gsn-v14/code/ensembles12.py) |
| V0.1 | 在无二维掩码的起点上联合训练 W 和 B | [无掩码建表](outputs/spikive-0/code/clean.py) |
| V0.1-M | 继承 W14 地址和突触，再加入掩码目标联合训练。后续改名为 V0.0-WB | [联合训练](outputs/spikive-0/code/joint.py) |

[工作台源码](outputs/gsn-v0-1-release/ray) · [FHGS 的修改及还原](fhgs/README.md) · [评测](outputs/spikive-0/judge)

历史源代码保留相对目录，原机绝对路径改由 `SPIKIVE_ROOT`、`SPIKIVE_DATA` 和 `SPIKIVE_PROJECT` 指定。运行 `python3 tools/export_history.py` 校验已审查的源码。原始数据、模型、第三方依赖和按场景生成的网页资源保存在仓库外。
