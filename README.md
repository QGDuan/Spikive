# Spikive · V0.1

**无掩码主流程。** 从连续特征构造地址和初始突触，用跨视角观测联合更新 W、B。保留原系列的接收和终端结构。

[四版对比](https://github.com/QGDuan/Spikive/tree/main) · [发布时的原理与公式](https://github.com/QGDuan/Spikive/blob/spikive-four-models/versions/README.md) · [该版配置](versions/models.json) · [解码入口](model.cjs) · [FHGS 源码还原](fhgs/README.md)

```mermaid
flowchart LR
    A["冻结特征"] --> B["连续特征建图"] --> C["U轨迹与跨视角观测"] --> D["联合优化WB"] --> E["单击脉冲与终端判定"]
```

[clean.py](outputs/spikive-0/code/clean.py) · [observe.py](outputs/spikive-0/code/observe.py) · [traces.cjs](outputs/spikive-0/code/traces.cjs) · [joint.py](outputs/spikive-0/code/joint.py)

## 固定点击的历史结果

| 换角 mIoU | 原八景 | 扩展二十景 | 大物召回 | 小物 IoU | 罐盖 IoU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40.41% | 42.86% | 39.44% | 49.50% | 39.84% | 27.84% |

换角精度与大物体召回均低于定版。无掩码指该阶段的建图和联合损失，输入元数据仍包含固定接收和终端参数。 28 个重建来自 19 个物理来源。共 465 次历史点击和 781 个换角，重建等权。单击产生的三维成员固定，换视角后与同视角 SAM2 掩码对照。参考来自教师预测，罐盖仅覆盖一个物体。

[逐景结果](results/scenes_pct.csv) · [分组指标](results/scores_pct.csv) · [解码时间](results/latency_ms.csv) · [四版评估与限制](https://github.com/QGDuan/Spikive/blob/spikive-four-models/docs/evaluation.md)

## 检查和回放

无需场景数据即可查看模型和检查版本绑定。使用 Python 3.10 和 Node.js 22 验证。

```bash
git clone --branch V0.1 --single-branch https://github.com/QGDuan/Spikive.git Spikive-V0.1
cd Spikive-V0.1
node model.cjs
python3 tools/check.py
```

完整回放另需离线输入。`SPIKIVE_DATA/spikive-0/training/<scene>` 包含 `base.json`、`xyz.f32`、`f.f32`、`adj.u32`。训练好的分支权重从 `SPIKIVE_ROOT/outputs/gsn-v01-direct-release/ray/joint01.js` 和 `joint01/` 读取。`tools/replay.cjs` 还读取 `SPIKIVE_ROOT/outputs/spikive-01-direct/runtime/<scene>.json` 的封存结果，比较物理编号顺序、成员位图、脉冲事件和网络签名。`3352` 是三维高斯编号。

```bash
export SPIKIVE_ROOT=/path/to/release-root
export SPIKIVE_DATA=/path/to/Spikive-data
node model.cjs scan97 3352
node --expose-gc tools/replay.cjs
```

[模型入口](model.cjs) 固定加载 `v0.1`。`await require('./model.cjs').load(scene)` 返回的 `net.predict(seed).ids` 是实例成员。分支沿用 [发布版 Worker](outputs/gsn-v01-direct-release/ray/worker29.js) 和共享浏览器框架，SAM2 默认选择本版。完整交互仍需外部场景资源与渲染依赖。

## 训练源码

以下步骤使用独立实验副本。将 `SPIKIVE_ROOT` 设为该副本根目录，`SPIKIVE_PROJECT` 指向还原后的 FHGS，`SPIKIVE_DATA` 指向配套的外部实验数据副本。训练需要 CUDA、PyTorch 及原生依赖。源码仓库排除场景、掩码、模型权重、训练缓存及第三方依赖树。历史建图模块在导入时还会读取 `outputs/gsn-features/plan.json` 相机清单。完整数据布局见[基线复现说明](https://github.com/QGDuan/Spikive/blob/spikive-four-models/docs/reproduce.md)。

先准备 `outputs/spikive-0/inputs/<scene>.json` 中的相机、锚点、行序与签名，以及光学射线和连续特征层。`clean.py` 读取训练相机的连续特征和光学观测，重新生成地址和突触。本分支限定训练模式 `U`，依次记录脉冲轨迹、读取跨角度证据、更新参数并打包。

```bash
code=outputs/spikive-0/code
python3 "$code/clean.py"
node --expose-gc "$code/traces.cjs" U
python3 "$code/observe.py" U
python3 "$code/joint.py" U
python3 "$code/pack.py"
```

打包使用独立暂存目录中的 `boot33.js` 核验几何，生成当前分支的 `joint01.js` 和分片。
