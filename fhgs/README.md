# FHGS 输入和渲染代码

以 GaussianNeurons 的 Git 提交 `40b0de2ae1f4c42a25c3a5b89bf3b406fa9a5c76` 为基底。`fhgs.patch` 保存已有文件的修改，`core/` 和 `tests/` 保存新增的源文件。改动涉及特征提取、融合、增密、光学渲染、CUDA 光栅化、工作流、查看器和回归测试。安装依赖和原生扩展仍要使用基底工程的说明。此目录不包含第三方依赖树、检查点或数据。

## 在独立目录还原

从 Spikive 仓库根目录执行。`GAUSSIAN_NEURONS` 指向已有的原工程 Git 检出目录，`dest` 使用空目录。这样不会改动原工程。

```bash
set -euo pipefail
base=40b0de2ae1f4c42a25c3a5b89bf3b406fa9a5c76
root="$PWD"
dest="$(mktemp -d)"
git -C "$GAUSSIAN_NEURONS" archive "$base" | tar -x -C "$dest"
git -C "$dest" apply --whitespace=nowarn "$root/fhgs/fhgs.patch"
cp -R "$root/fhgs/core" "$root/fhgs/tests" "$dest/"
(cd "$dest" && sha256sum --check "$root/fhgs/changes.sha256")
```

校验清单覆盖 41 个文件。`git archive` 不会展开子模块。需要原生训练时，另外按基底版本提供 simple-knn、GLM、SAM 依赖与相应权重。不要把测评数据和生成模型放进 Git。
