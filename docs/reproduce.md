# 从源码检查四个版本

[首页](../README.md) · [版本登记](../versions/models.json) · [训练和解码原理](../versions/README.md) · [结果](evaluation.md)

## 不依赖场景数据的检查

在 Git 仓库根目录运行。实际检查使用 Python 3.10、Node.js 22。`tools/check.py` 只依赖 Python 标准库，核对两份源代码清单、版本和文件入口、文档链接及按 28 景等权重算的结果。Node 测试核对零输入、跨拍、重复点击和版本隔离。PyTorch 测试在 CPU 验证有效连接零初始化、W 和 B 的梯度与电荷衰减。

```bash
python3 tools/check.py
node --test tests/worker.test.cjs
python3 tests/test_cell.py
```

`python3 tools/figures.py` 使用 [模型登记](../versions/models.json)与 [汇总数据](results/scores_pct.csv)重建首页框架图和指标图。图表均为 SVG，无需联网。只读检查不会启动服务、训练模型或修改权重。

## 数据与依赖

[历史基线](https://github.com/QGDuan/Spikive/tree/baseline-before-v01m)保存改名前的研究源码。[FHGS 说明](../fhgs/README.md)给出基底提交、原生渲染改动和 SHA-256 还原步骤。代码仓不提供下载场景的脚本或数据授权。只有取得对应的离线输入后才能做完整重放。

| 路径或变量 | 内容 |
| --- | --- |
| `SPIKIVE_ROOT` | 当前源码根目录，默认自动推导 |
| `SPIKIVE_DATA` | 外部数据目录，默认是仓库下被忽略的 data |
| `SPIKIVE_PROJECT` | 已还原的 GaussianNeurons 工程路径 |
| `SPIKIVE_DATA/spikive-0/training/<scene>` | 同一物理编号顺序的 f.f32、xyz.f32、adj.u32，分别为 N×32、N×3、N×12 |
| `SPIKIVE_DATA/spikive-0/with-mask/<scene>/target.npz` | 三维锚点 seeds、共视票数 den 和正票 yes。V0.1M 不读同目录的旧 W 或地址 |
| `outputs/spikive-v33m/labels/plan.json` | 带 allow 标记、图像尺寸和 RGB 签名的训练相机清单 |
| `SPIKIVE_DATA/gsn-v34/full14`、`SPIKIVE_DATA/gsn-v35/fit` | 原八景与扩展场景的 eval/rays、stim/sam2 |
| `outputs/spikive-0`、`SPIKIVE_DATA/spikive-0` | 历史对照组、训练签名、点选协议、参考图与评测缓存 |
| `outputs/gsn-v0-1-release/ray` | 改名前的完整本地场景包与运行时资源，供打包和验证使用 |
| `outputs/gsn-v01-direct-release/ray` | 四版工作台，需配套场景数据、校验清单、第三方渲染库与生成后的索引 |

PyTorch 训练需要 CUDA、NumPy。历史实验和光学评估还需要 SciPy、pandas、Pillow、已编译的高斯渲染扩展等。前端自动化使用 Playwright。实际运行配置在各子目录的 `env.sh` 中。路径已改为环境变量，部分历史脚本依赖相同目录结构、原始实验清单和中间文件。

## 复跑顺序

建议在独立实验目录运行。先核对预训练特征和行序，再封存训练产物，最后打开评测目标。不要在已封存的结果目录里重新写入模型。

1. **V0.0** 使用 [W14 复现脚本](../outputs/gsn-v34/origin14/code/)和[扩展重建脚本](../outputs/gsn-v35/code/)，对照原始完整权重签名。
2. **V0.1 和 V0.0-WB** 的训练入口分别是 [joint.py](../outputs/spikive-0/code/joint.py) 的 U 和 M。U 先用 [clean.py](../outputs/spikive-0/code/clean.py)重建无掩码图，M 使用 W14 图。两者各自在对应起点上记录轨迹和训练目标。历史 [pack.py](../outputs/spikive-0/code/pack.py) 中 M 沿用当时的名字。
3. **V0.1M** 直接读见上表的原始输入，训练时不用历史模型。下面的试跑与正式训练二选一。试跑缩短步数并跳过写权重，不得作为正式结果。

```bash
export SPIKIVE_ROOT="$PWD"
export SPIKIVE_DATA="/path/to/Spikive-data"
run=outputs/spikive-01-direct
python3 "$run/code/train.py" --trial --steps 15 --unroll 3 scan97
# 正式 28 景采用同一训练配置
python3 "$run/code/train.py"
```

4. 使用 [pack.py](../outputs/spikive-01-direct/code/pack.py)打包。这里才会打开旧索引以复用共用几何和历史模型。原 V0.1 和旧 M 的网络包保持原 SHA。新网络只包含 query、key、bias、w12 和 params。重新训练后需生成新的签名和清单，不能沿用旧包签名。
5. [预测脚本](../outputs/spikive-01-direct/code/predict.cjs)与浏览器执行相同的 worker。输入场景名列表，输出每次成员的位图与顺序校验值。[封存](../outputs/spikive-01-direct/code/lock.py)后再执行[光学评估](../outputs/spikive-01-direct/judge/score.sh)。[同权重干预](../outputs/spikive-01-direct/diagnostic/)单独统计。现场的原始校验清单只适用于相应的原始发布包。公开版去除了机器路径和内嵌场景统计，不能混用两种源码的字节签名。

## 本机工作台

[本机入口](http://127.0.0.1:8793/)沿用同一网页，默认 scan97、SAM2 和 V0.0。选择场景、模型和分割版本后点选一次，切换版本可在同一组相机与射线上比较。多点提示单独运行，每点产生有序发放，正负提示按最早到达合并。四版主分数均只用一个正点。

[服务](../local-gsn/serve.cjs)读取 `local-gsn/current` 指向的配套发布包。检查响应头 `X-GSN-Release` 应为 `gsn-v01-direct-release`。[发布程序](../outputs/spikive-01-direct/ops/release.py)仅用于原始整包，切换前检查旧文件、训练封存、页面回放和全部 HTTP 字节，失败时恢复旧指向。已部署整包的验收数量见 [audit.json](results/audit.json)。单独克隆源码不能直接提供这些模型和场景。

## Git 管理约定

- `main` 保存当前可审查的代码与结果。`baseline-before-v01m` 固定改名前源码，`spikive-four-models` 固定四版交付。后续更新使用新提交和新标签，避免用同名权重替换旧实验。
- [历史导出](../tools/export_history.py)与 [FHGS 导出](../tools/export_fhgs.py)保留基底及变更范围。[直连导出](../tools/export_direct.py)从原实验工作区读取受限源码目录，默认只列出文件。确认清单后才用 `--write` 写入新仓库。新增代码需要复查导出的文件、数据依赖和隐私边界。
- 修改版本要同步更新 [models.json](../versions/models.json)、页面路由、测试、评测汇总与 README。只保留一个解码实现，历史快照按提交或标签找回。对旧包做改名时同时校验场景、教师、权重 SHA 和输出成员。
- 用 `python3 tools/publish_metrics.py /path/to/outputs/spikive-01-direct` 提取汇总。只提交源代码、可复算的汇总数据和文档。真实照片、点击记录、标注、模型、浏览器缓存及本机控制文件保留在数据环境。
