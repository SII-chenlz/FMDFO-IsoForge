# FM-DFO V1：单层等值面 + PoissonNet 回归说明

这份文档解释当前仓库的 V1 baseline：它不是完整 ED2E 的复刻，而是从旧 ED2E 里抽出电子密度预处理能力，再接一个精简 PoissonNet 风格的单层等值面编码器，用来做单标量能量回归。

## 1. 核心思想

V1 的任务链路是：

```text
EDBench 电子密度
→ 选一个密度阈值 tau
→ 提取 rho = tau 的单层等值面 mesh
→ 每个顶点放 [xyz, normal, tau]
→ PoissonNet 在三角网格上编码
→ 按原子中心做 soft pooling
→ MLP 输出一个标量能量
```

也就是：

```text
electron density
→ single isosurface
→ PoissonNet encoder
→ atom-centered molecular embedding
→ scalar regression
```

V1 故意只做一层等值面、一个目标、一个 backbone。暂时不做多层融合、多任务、Transformer、体积分支或 PINN。

## 2. 为什么需要三角 mesh

PoissonNet 不是点云网络。它需要三角网格：

```text
verts: (V, 3)
faces: (F, 3)
```

其中：

- `verts[i]` 是第 `i` 个顶点的三维坐标。
- `faces[j] = [a, b, c]` 表示第 `j` 个三角形由顶点 `a, b, c` 组成。

PoissonNet 用 `faces` 才能构造：

- surface gradient operator `G`
- face area mass `M`
- vertex mass
- cotangent Laplacian solver

没有 `faces`，就无法在曲面上定义 Poisson 方程。

## 3. 预处理输出结构

预处理脚本会生成：

```text
data/processed_single_iso/
  manifest.jsonl
  split.json
  target_stats.json
  preprocess_stats.json
  meshes/
    <mol_id>.npz
```

每个 `meshes/<mol_id>.npz` 里包含：

```text
verts    (V, 3)  float32
faces    (F, 3)  int64
normals  (V, 3)  float32
x        (V, 7)  float32
atom_coords (N_atoms, 3) float32
atom_types  (N_atoms,)  int64
target   scalar  float32
tau      scalar  float32
```

其中 `x` 是顶点特征：

```text
x = [x, y, z, nx, ny, nz, tau]
```

注意：PoissonNet 会把每个 channel 当成定义在顶点上的标量函数。也就是说，`xyz` 的三个坐标通道、`normal` 的三个通道、`tau` 这个通道都会进入同一个顶点特征张量。

## 4. 多连通分量怎么处理

电子密度等值面可能不是一个连通整体。高阈值时尤其容易出现多个 disconnected components。

V1 的处理很简单：

```text
如果一个等值面有多个 connected components
→ 只保留顶点数最多的最大连通分量
→ 在 manifest 和 preprocess_stats 里记录
```

这是一个有信息损失的简化，但它让第一版模型更稳定，也避免 PoissonNet 在多个断开组件上“各算各的”带来的混乱。

后续多组件版本可以改成：

```text
每个 component 单独编码
→ component-level pooling / attention
→ molecule embedding
```

## 5. 原子中心从哪里来

原子中心不需要从等值面或密度坐标里反推。EDBench pkl 里已经有：

```python
entry["mol"]["coords"]  # (N_atoms, 3)
entry["mol"]["x"]       # (N_atoms,)
```

当前预处理会把它们写进每个 mesh cache：

```text
atom_coords
atom_types
```

这样水分子就天然有三个中心：一个 O 和两个 H。

## 6. PoissonNet 需要的张量

模型 forward 里实际使用：

```python
batch = {
    "x":     (1, V, 7),
    "verts": (1, V, 3),
    "faces": (1, F, 3),
    "atom_coords": (1, A, 3),
    "atom_types":  (1, A),
}
```

然后 `construct_mesh_operators(verts, faces)` 构造：

```text
G            (1, 2F, V)
M            (1, 2F)
vertex_mass  (1, V)
solvers      list
```

含义：

- `G`：把顶点上的标量函数变成每个三角面上的切向梯度。
- `M`：每个三角面的面积权重，按照 x/y 梯度分量交错重复。
- `vertex_mass`：顶点面积权重，用于 PoissonNet 归一化和原子中心加权池化。
- `solvers`：Poisson 方程里 cotangent Laplacian 的求解器。

Poisson block 内部做：

```text
x
→ G @ x                       # 顶点特征求曲面梯度
→ ComplexMLP                  # 在梯度域学习局部变化
→ G.T @ M @ grad              # divergence / rhs
→ solve L u = rhs             # Poisson solve
→ MLP([x, u])                 # 更新顶点特征
```

PoissonNet 编码完整曲面，不提前切 mesh。最后用原子中心做 soft assignment：

\[
w_{iA}=
\frac{\exp(-\alpha \|v_i-R_A\|)}
{\sum_B \exp(-\alpha \|v_i-R_B\|)}
\]

每个原子的 surface embedding 是：

\[
h_A =
\frac{\sum_i w_{iA} m_i h_i}
{\sum_i w_{iA} m_i}
\]

其中：

- \(v_i\)：等值面顶点坐标
- \(R_A\)：第 \(A\) 个原子中心
- \(m_i\)：顶点面积权重
- \(h_i\)：PoissonNet 输出的顶点 hidden feature

之后加原子类型 embedding，并对原子求和：

```text
vertex features
→ atom-centered soft pooling
→ atom embeddings + atom type embeddings
→ sum over atoms
→ molecule embedding
→ MLP
→ scalar prediction
```

## 7. 文件作用说明

### 根目录

```text
README.md
```

项目快速说明：怎么安装、怎么预处理、怎么训练、V1 假设和局限。

```text
requirements.txt
```

最小依赖列表。真实 PoissonNet 大规模训练建议安装 `torch_mesh_ops` 和 `cholespy`。当前代码带 dense fallback，但只适合小网格测试。

```text
pyproject.toml
```

Python package 基本元数据，方便后续安装和工具识别。

### configs/

```text
configs/data.yaml
```

预处理配置。主要字段：

- `pkl_path`：EDBench density pkl 路径。
- `csv_path`：EDBench label csv 路径。
- `processed_dir`：输出目录。
- `target_index`：单目标索引，默认 `5`。
- `target_name`：默认 `Total`。
- `tau`：单层等值面阈值。
- `smooth_sigma`：marching cubes 前的 Gaussian smoothing 强度。

```text
configs/model_single_iso_poisson.yaml
```

模型配置。主要字段：

- `input_dim: 7`：顶点特征维度。
- `hidden_dim`：PoissonNet hidden size。
- `num_blocks`：Poisson block 数量。
- `inner_prod_features`：是否加入梯度内积特征。
- `cmlp_modulate`：是否用 face scalar feature 调制梯度。
- `readout_hidden_dim`：最终 MLP 回归头隐层维度。

```text
configs/train.yaml
```

训练配置。V1 默认 `batch_size=1`，因为每个 molecule 的 mesh 大小不同，Poisson solve 也按 mesh 构造。

### scripts/

```text
scripts/preprocess_edbench.py
```

预处理入口。做这些事：

1. 读取 EDBench `.pkl`
2. 读取 CSV label 和 split
3. 对每个 molecule 提取 `rho = tau` 单层等值面
4. 只保留最大连通分量
5. 写出 `.npz` mesh cache
6. 写出 `manifest.jsonl`, `split.json`, `target_stats.json`, `preprocess_stats.json`

```text
scripts/train_single_iso.py
```

训练入口。做单目标回归训练：

```text
mesh cache
→ SingleIsoMeshDataset
→ SingleIsoPoissonRegressor
→ Huber/MSE loss
→ best.pt / last.pt / metrics.json
```

```text
scripts/eval_single_iso.py
```

评估入口。加载 checkpoint，在指定 split 上计算 MAE/RMSE/R2。

### src/data/

```text
src/data/isosurface.py
```

单层等值面提取核心。它是从旧 ED2E `ed2e/data/manifold.py` 精简来的。

保留的核心逻辑：

- 从 EDBench filtered density point cloud 恢复规则体素网格
- Gaussian smoothing
- marching cubes
- 法向方向校正
- connected component 分解
- 最大连通分量保留
- 构造 `[xyz, normal, tau]` 顶点特征

删除的旧逻辑：

- 多层 `ManifoldLevel`
- 曲率 `H/K`
- B-spline derivative
- FCLC chart 相关输出
- vector features

```text
src/data/manifest.py
```

处理 EDBench CSV：

- 解析 6 维 label 字符串
- 选择一个 target
- 读取 train/val/test split
- 计算训练集 target mean/std
- 保存/读取 manifest

默认 label 顺序：

```text
0 DF-RKS Final
1 Nuclear Repulsion
2 One-Electron
3 Two-Electron
4 DFT XC
5 Total
```

```text
src/data/edbench_dataset.py
```

训练时读取预处理后的 mesh cache。

输出：

```text
x
verts
faces
normals
atom_coords
atom_types
target
target_norm
```

`single_mesh_collate` 当前只支持 `batch_size=1`。

```text
src/data/mesh_ops.py
```

构造 PoissonNet 需要的 mesh operators：

```text
G, M, vertex_mass, solvers
```

优先使用官方 PoissonNet 的依赖：

- `torch_mesh_ops`
- `cholespy`

如果不可用，会退到 dense fallback。dense fallback 只用于 smoke test，不适合真实大 mesh。

### src/models/

```text
src/models/poissonnet/common.py
```

PoissonNet 公共模块：

- `PoissonSolver`
- MLP
- normalization
- residual/drop path
- vertex/face remapping
- area-weighted pooling

```text
src/models/poissonnet/blocks.py
```

Poisson block 核心：

- `ComplexLayer`
- `ComplexMLP`
- `ComplexRotationScale`
- `PoissonBlock`

一个 block 的结构：

```text
vertex scalar feature
→ surface gradient
→ complex/vector MLP
→ Poisson solve
→ vertex MLP update
```

```text
src/models/poissonnet/encoder.py
```

把多个 PoissonBlock 堆起来，输出：

```text
vertex_features
embedding
```

其中 `embedding` 仍保留一个整面 area-weighted mean 的 surface summary，最终回归默认使用 `single_iso_regressor.py` 里的 atom-centered molecular embedding。

```text
src/models/single_iso_regressor.py
```

最终任务模型：

```text
PoissonMeshEncoder
→ soft atom-centered pooling
→ atom type embedding
→ sum over atoms
→ MLP regression head
→ scalar prediction
```

它负责在 forward 里根据 `verts/faces` 构造 mesh operators，并根据 `atom_coords/atom_types` 构造分子级 embedding。

### src/train/

```text
src/train/losses.py
```

回归 loss：

- `huber`
- `mse`
- `mae`

```text
src/train/metrics.py
```

回归指标：

- MAE
- RMSE
- R2

```text
src/train/engine.py
```

训练和验证循环。保持单 GPU、单目标、简单流程。

### src/utils/

```text
src/utils/io.py
```

YAML/JSON/JSONL 读写。

```text
src/utils/seed.py
```

随机种子设置。

```text
src/utils/logging.py
```

简单 logger。

### tests/

```text
tests/test_isosurface_smoke.py
```

用 synthetic sphere density 检查 marching cubes 是否能提 mesh。

```text
tests/test_model_forward_smoke.py
```

用小四面体 mesh 检查模型 forward 是否能输出一个标量。

## 8. 和旧 ED2E 的关系

旧 ED2E 的 Stage1 是：

```text
scripts/preprocess_stage1.py
→ ed2e.data.manifold.extract_manifold_levels()
→ 多层等值面 + 多组件 + 复杂物理特征
```

FM-DFO V1 是：

```text
scripts/preprocess_edbench.py
→ src.data.isosurface.extract_single_isosurface()
→ 单层等值面 + 最大组件 + [xyz, normal, tau]
```

所以 FM-DFO 没有照搬 `preprocess_stage1.py`，而是保留了它真正有用的底层等值面逻辑，然后删掉多层和 FCLC 历史包袱。

## 9. 当前局限

1. 单层等值面不能完整表示三维电子密度。
2. 只保留最大连通分量会丢失小组件信息。
3. 默认 `tau=0.05` 是否最优需要实验验证。
4. `tau` 在单层内是常数，主要作为条件通道保留，方便以后扩展到多层。
5. dense mesh operator fallback 不能用于大规模训练。
6. 当前没有 atom graph、volume branch、多目标、多层融合。

## 10. 后续扩展方向

建议按这个顺序扩展：

1. 增加 `|grad rho|` 等顶点特征。
2. 多个 `tau` 的 multi-isosurface fusion。
3. 多组件分别编码，再 component-level pooling。
4. 加 atom-level global context。
5. 再考虑多目标或能量分量联合训练。
