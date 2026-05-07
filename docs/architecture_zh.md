# FM-DFO 当前仓库架构说明

本文档描述当前仓库的真实代码结构。当前仓库只有一个主线模型：`multi_iso_dynamics`。

## 1. 总体数据流

```text
EDBench electron density
→ 重建规则密度网格
→ 用 cumulative electron mass quantile 选择多组 tau
→ 对每个 tau 提取等值面
→ 对每层等值面切分 connected components
→ 每个 component 构造顶点特征
→ 每个 component 共享 PoissonNet 编码
→ component pooling 得到每层状态 h_k
→ 共享状态投影得到 s_k
→ 相邻层统计量构造 z_k
→ ControlEncoder 得到层间控制 c_k
→ SharedDynamicsBases 预测 s_{k+1} - s_k
→ component electron-mass / coarea-inspired 权重聚合
→ scalar regression
```

内部会先处理单个等值面/component，但这只是多层管线中的局部步骤，不是单独模型入口。

## 2. 根目录文件

```text
README.md
```

项目入口说明。描述 `multi_iso_dynamics` 主线、预处理命令、已实现内容和暂未实现内容。

```text
pyproject.toml
requirements.txt
```

Python 包元信息和运行依赖。

## 3. 配置文件

```text
configs/multi_iso_dynamics.yaml
```

统一配置文件，包含数据、预处理、模型、训练、评估和运行参数。

`data` 关键字段：

- `pkl_path`：EDBench density pkl 路径
- `csv_path`：EDBench label csv 路径
- `processed_dir`：多层缓存输出目录
- `split_col`：CSV 中的 split 列
- `target_index` / `target_name`：目标能量列

`preprocess` 关键字段：

- `tau_strategy: shell_mass_quantile`
- `num_levels: 7`
- `quantiles`：累计电子质量分位点
- `feature_version`：顶点特征版本，当前默认 `grad`
- `smooth_sigma`：密度网格平滑参数
- `min_component_vertices`：component 最小顶点数过滤阈值

`model` 关键字段：

- `input_dim`：顶点特征维度，`grad` 特征为 8
- `hidden_dim`：PoissonNet 和层状态维度
- `num_blocks`：Poisson block 数量
- `num_dynamics_bases`：共享动力学基底数量
- `control_hidden_dim`：控制编码器隐层维度
- `aggregation_dim`：状态/control 聚合投影维度
- `weight_mode`：聚合权重模式，当前默认 `electron_mass`
- `use_projected_layer_latent`：是否使用 residual shared projector 得到 `s_k`
- `use_component_layer_masses`：是否用 component electron mass 求和作为层聚合权重

`train` 关键字段：

- `run_dir`：checkpoint 和 metrics 输出目录
- `epochs`
- `lr`
- `lambda_dyn`：动力学一致性损失权重
- `lambda_dyn_warmup_epochs`：训练前期关闭 dynamics loss 的 epoch 数
- `lambda_dyn_ramp_epochs`：从 0 线性升到 `lambda_dyn` 的 epoch 数
- `lr_scheduler: plateau`
- `plateau_factor`
- `plateau_patience`
- `plateau_min_lr`

`eval` 关键字段：

- `checkpoint`：默认评估 checkpoint
- `split`：默认评估 split，当前为 `test`
- `device`
- `out`

`runtime` 关键字段：

- `mesh_ops_backend`

## 4. 数据模块

```text
src/data/isosurface.py
```

底层等值面工具。主要职责：

- 从点云坐标和密度值重建规则密度网格
- 对密度网格做 Gaussian smoothing
- marching cubes 提取 `rho = tau` 等值面
- 计算密度梯度 `grad_rho`
- 计算 `|grad rho|`
- 可选计算 `laplacian_rho`
- 构造顶点特征
- 按累计电子质量选择 tau

顶点特征版本：

```text
base     = [xyz, normal, tau]
grad     = [xyz, normal, tau, |grad rho|]
grad_lap = [xyz, normal, tau, |grad rho|, laplacian_rho]
```

累计电子质量分位数选择 tau 使用：

```text
M(tau) = sum_{rho_i >= tau} rho_i * dV
```

```text
src/data/multi_isosurface.py
```

多层等值面提取和缓存结构。主要职责：

- 根据 `shell_mass_quantile` 选择多层 tau
- 对每个 tau 提取等值面
- 对每层等值面切分所有 connected components
- 不丢弃小 component，除非小于 `min_component_vertices`
- 为每个 component 构造 `x`
- 计算 component/layer 级别的：
  - `surface_area`
  - `enclosed_volume`
  - `mean_abs_grad_rho`
- 写出一个分子一个 `.npz` 缓存
- 构造 manifest row

核心数据结构：

```text
MultiIsoComponent
MultiIsoLayer
MultiIsoSample
```

```text
src/data/multi_iso_dataset.py
```

训练/推理读取接口。读取预处理后的 `.npz` 和 `manifest.jsonl`，返回嵌套结构：

```text
sample["layers"][k]["components"][j]
```

当前 collate 只支持 `batch_size=1`，因为每个 molecule 的层数、component 数和 mesh 大小都是变长结构。

```text
src/data/mesh_ops.py
```

构造 PoissonNet 需要的 mesh operator：

- vertex mass
- face area mass
- surface gradient operator `G`
- cotangent Laplacian solver

优先使用 `torch_mesh_ops` / `cholespy`，不可用时使用 dense fallback。dense fallback 只适合 smoke test 和小网格。

```text
src/data/manifest.py
```

处理 EDBench CSV：

- 读取 target
- 读取 train/val/test split
- 写出 `manifest.jsonl`
- 写出 `split.json`
- 写出 `target_stats.json`

## 5. 预处理脚本

```text
scripts/run_multi_iso.py
```

当前唯一命令入口，通过 subcommand 区分预处理、训练和评估。

运行方式：

```bash
python scripts/run_multi_iso.py preprocess --config configs/multi_iso_dynamics.yaml
```

调试方式：

```bash
python scripts/run_multi_iso.py preprocess \
  --config configs/multi_iso_dynamics.yaml \
  --max-samples 20
```

输出目录结构：

```text
data/processed_multi_iso_dynamics/
  manifest.jsonl
  split.json
  target_stats.json
  preprocess_stats.json
  meshes/<mol_id>.npz
```

训练运行方式：

运行方式：

```bash
python scripts/run_multi_iso.py train --config configs/multi_iso_dynamics.yaml
```

训练行为：

- 总损失为 `L_reg + lambda_dyn_eff * L_dyn`
- `lambda_dyn_eff` 可先 warmup 为 0，再线性 ramp 到配置中的 `lambda_dyn`
- 每轮在 validation split 上评估 MAE/RMSE/R2
- 按验证集 MAE 最小保存 `best.pt`
- 每轮保存 `last.pt`
- 写出 `metrics.json`
- 默认使用 `ReduceLROnPlateau`，监控 `val_mae`

输出目录：

```text
runs/multi_iso_dynamics/
  best.pt
  last.pt
  metrics.json
```

评估运行方式：

运行方式：

```bash
python scripts/run_multi_iso.py eval --config configs/multi_iso_dynamics.yaml
```

## 6. PoissonNet 模块

```text
src/models/poissonnet/
```

每个 surface component 共享使用的编码器。它不关心多层逻辑，只负责在一张三角网格上做面内 local-global 编码。

主要文件：

```text
src/models/poissonnet/common.py
src/models/poissonnet/blocks.py
src/models/poissonnet/encoder.py
```

编码流程：

```text
vertex features
→ projection
→ PoissonBlock × N
→ area-weighted surface embedding
```

PoissonBlock 内部包含：

```text
surface gradient
→ complex/vector MLP
→ divergence rhs
→ Poisson solve
→ vertex feature update
```

## 7. multi_iso_dynamics 模型模块

核心实现已经收敛到一个模型文件：

```text
src/models/multi_iso_dynamics.py
```

其中包含 component-level coarea pooling、component attention pooling、层间控制、共享动力学基底和最终聚合。

component 内部池化：

```text
alpha_{k,j,v} = vertex_area_{k,j,v} / (abs_grad_rho_{k,j,v} + eps)
h_{k,j} = sum_v normalize(alpha_{k,j,v}) * phi_{k,j,v}
center_{k,j} = sum_v normalize(alpha_{k,j,v}) * r_{k,j,v}
coarea_mass_{k,j} = sum_v alpha_{k,j,v}
electron_mass_{k,j} = tau_k * DeltaTau_k * coarea_mass_{k,j}
```

同一 tau 层内的变长 component tokens 通过 learnable-query attention pooling 得到固定维度 layer token `h_k`。

随后模型使用共享 residual projector 把原始层表示投到共享状态空间：

```text
s_k = h_k + P_shared(h_k)
```

后续层间动力学、状态聚合和最终回归默认使用 `s_k`，`h_k` 保留在 debug 输出中用于检查。

同文件中的 `build_interlayer_features` 构造相邻层之间的几何统计量 `z_k`，当前包含 12 维：

```text
tau_k, tau_{k+1}, delta_tau
area_k, area_{k+1}, delta_area
volume_k, volume_{k+1}, delta_volume
mean_abs_grad_k, mean_abs_grad_{k+1}, delta_grad
```

同文件中还包含：

```text
ControlEncoder
```

它将 `z_k` 编码成低维控制向量 `c_k`。

实现共享动力学基底：

```text
SharedDynamicsBases
```

数学形式：

```text
s_{k+1} - s_k ≈ sum_r c_{k,r} * B_r s_k
```

实现 electron-mass / coarea-inspired 聚合。状态项默认优先使用 component 内部累计得到的 layer electron mass：

```text
layer_mass_k = sum_j electron_mass_{k,j}
```

如果未启用 `use_component_layer_masses`，则回退到 layer 级近似。

状态项回退近似的未归一化权重：

```text
m_k = tau_k * A_k * DeltaTau_k / mean_abs_grad_rho_k
```

层间控制项默认未归一化权重：

```text
m_k = tau_mid * A_mid * DeltaTau_k / grad_mid
```

如果 `weight_mode = coarea_volume`，则去掉 `tau` 因子：

```text
m_k = A * DeltaTau / |grad rho|
```

最终模型：

```text
MultiIsoDynamicsRegressor
```

forward 流程：

```text
for each layer:
  for each component:
    encode component with shared PoissonMeshEncoder
    coarea-weighted surface pooling -> component token
  component attention pooling -> h_k

h_k + shared_layer_projector(h_k) -> s_k
build z_k
ControlEncoder(z_k) -> c_k
SharedDynamicsBases(s_k, c_k) -> predicted delta s
CoareaAggregator({s_k}, {c_k}) -> H
head(H) -> pred
```

返回内容包括：

- `pred`
- `h_layers`：原始层表示
- `s_layers`：共享状态空间表示
- `controls`
- `z`
- `dynamics_pred`
- `dynamics_target`
- `state_weights`
- `control_weights`
- `state_masses`
- `control_masses`

## 8. 损失和训练工具

```text
src/training.py
```

当前包含：

- `regression_loss`
- `dynamics_consistency_loss`
- `regression_metrics`
- `train_one_epoch_multi_iso`
- `evaluate_multi_iso`

动力学一致性损失：

```text
MSE(dynamics_pred, s_{k+1} - s_k)
```

训练指标和 `multi_iso_dynamics` 训练/验证循环也在同一个文件中。

## 9. 测试

```text
tests/test_data_pipeline.py
```

验证等值面提取、梯度特征、`grad_lap` 特征、shell-mass quantile tau selection、multi-tau extraction、component 保留、cache 写入和 `MultiIsoDataset` 读取。

```text
tests/test_model_pipeline.py
```

验证底层 PoissonNet encoder、`MultiIsoDynamicsRegressor` forward、component attention pooling、dynamics loss 和聚合权重归一化。

```text
tests/test_train_eval.py
```

构造极小 multi-iso cache，跑 1 个 epoch，确认：

- `best.pt` 按验证集 MAE 保存
- `last.pt` 保存
- `metrics.json` 写出
- `run_multi_iso.py eval` 能加载 `best.pt` 并输出指标

运行：

```bash
pytest -q
```

当前通过：

```text
9 passed
```

## 10. 当前状态

已完成：

- 多层 tau 选择
- 多层等值面提取
- component 级缓存
- 多层 dataset
- 共享 PoissonNet component encoder
- component 到 layer 的 pooling
- inter-layer `z_k`
- control encoder
- shared dynamics bases
- dynamics consistency loss
- electron-mass/coarea-inspired aggregation
- final scalar regression forward
- 训练脚本
- 评估脚本
- 按验证集 MAE 保存 best checkpoint
- ReduceLROnPlateau 学习率调度

未完成：

- 大规模变长 batch 支持
- 真实数据上的训练稳定性实验
