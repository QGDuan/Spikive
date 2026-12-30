# Spikive · V0.0

**W14 定版。** 训练相机的 SAM2 掩码和冻结特征构建地址与初始突触。接收参数和终端判定另行学习。

[四版对比](https://github.com/QGDuan/Spikive/tree/main) · [发布时的原理与公式](https://github.com/QGDuan/Spikive/blob/spikive-four-models/versions/README.md) · [该版配置](versions/models.json) · [解码入口](model.cjs) · [FHGS 源码还原](fhgs/README.md)

```mermaid
flowchart LR
    A["训练视角与冻结特征"] --> B["地址与初始突触"] --> C["独立接收参数"] --> D["单击脉冲"] --> E["终端判定"]
```

[ensembles12.py](outputs/gsn-v14/code/ensembles12.py) · [syn12.py](outputs/gsn-v12/code/syn12.py) · [time12.py](outputs/gsn-v14/code/time12.py) · [fit_terminal14.py](outputs/gsn-v14/code/fit_terminal14.py) · [final14.py](outputs/gsn-v34/origin14/code/final14.py)

## 固定点击的历史结果

| 换角 mIoU | 原八景 | 扩展二十景 | 大物召回 | 小物 IoU | 罐盖 IoU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 59.06% | 68.59% | 55.25% | 72.57% | 52.11% | 77.77% |

原八景和罐盖表现仍较好，保留为对照。 28 个重建来自 19 个物理来源。共 465 次历史点击和 781 个换角，重建等权。单击产生的三维成员固定，换视角后与同视角 SAM2 掩码对照。参考来自教师预测，罐盖仅覆盖一个物体。

[逐景结果](results/scenes_pct.csv) · [分组指标](results/scores_pct.csv) · [解码时间](results/latency_ms.csv) · [四版评估与限制](https://github.com/QGDuan/Spikive/blob/spikive-four-models/docs/evaluation.md)

## 检查和回放

无需场景数据即可查看模型和检查版本绑定。使用 Python 3.10 和 Node.js 22 验证。

```bash
git clone --branch V0.0 --single-branch https://github.com/QGDuan/Spikive.git Spikive-V0.0
cd Spikive-V0.0
node model.cjs
python3 tools/check.py
```

完整回放另需离线输入。`SPIKIVE_DATA/spikive-0/training/<scene>` 包含 `base.json`、`xyz.f32`、`f.f32`、`adj.u32`。`tools/replay.cjs` 还读取 `SPIKIVE_ROOT/outputs/spikive-01-direct/runtime/<scene>.json` 的封存结果，比较物理编号顺序、成员位图、脉冲事件和网络签名。`3352` 是三维高斯编号。

```bash
export SPIKIVE_ROOT=/path/to/release-root
export SPIKIVE_DATA=/path/to/Spikive-data
node model.cjs scan97 3352
node --expose-gc tools/replay.cjs
```

[模型入口](model.cjs) 固定加载 `v0.0`。`await require('./model.cjs').load(scene)` 返回的 `net.predict(seed).ids` 是实例成员。分支沿用 [发布版 Worker](outputs/gsn-v01-direct-release/ray/worker29.js) 和共享浏览器框架，SAM2 默认选择本版。完整交互仍需外部场景资源与渲染依赖。

## 训练源码

以下步骤使用独立实验副本。将 `SPIKIVE_ROOT` 设为该副本根目录，`SPIKIVE_PROJECT` 指向还原后的 FHGS，`SPIKIVE_DATA` 指向配套的外部实验数据副本。训练需要 CUDA、PyTorch 及原生依赖。源码仓库排除场景、掩码、模型权重、训练缓存及第三方依赖树。历史建图模块在导入时还会读取 `outputs/gsn-features/plan.json` 相机清单。完整数据布局见[基线复现说明](https://github.com/QGDuan/Spikive/blob/spikive-four-models/docs/reproduce.md)。

[原八景复现](outputs/gsn-v34/origin14/code/)中的 `env.sh` 设置历史依赖路径。`banks14.py` 按 `cues` 和 `links` 构建证据，`clock14.py` 估计接收及终端参数，`final14.py` 生成最终图。扩展重建参见 [synapses.py](outputs/gsn-v35/code/synapses.py)。各阶段依赖配套的相机、特征、地址表和运行清单。

本分支的命令行解码直接加载 `spikive-0/with-mask/<scene>` 下的 `meta.json`、`W.u8`、`codes.u16` 和物理行元数据中的接收参数。
