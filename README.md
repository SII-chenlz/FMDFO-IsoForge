# FM-DFO

FM-DFO contains one main model: `multi_iso_dynamics`.

```text
electron density
→ extract isosurface components for shell-mass quantile tau levels
→ encode each surface component with the shared PoissonNet encoder
→ pool components into layer states h_k
→ project h_k into shared latent states s_k
→ build inter-layer controls c_k
→ apply shared dynamics bases
→ electron-mass/coarea-inspired weighted aggregation
→ scalar regression
```

The implementation is staged internally: first build reliable per-surface geometry and features, then assemble the multi-layer dynamics model. There is no separate single-surface model entry point.

## Main Modules

```text
src/data/isosurface.py              # low-level isosurface geometry/features
src/data/multi_isosurface.py        # multi-tau extraction and component cache
src/data/multi_iso_dataset.py       # nested multi-layer dataset
src/models/poissonnet/              # reusable per-surface encoder
src/models/multi_iso_dynamics.py     # final multi_iso_dynamics model
src/training.py                      # losses, metrics, train/eval loops
scripts/run_multi_iso.py             # preprocess/train/eval CLI
configs/multi_iso_dynamics.yaml
```

## Install

Install PyTorch first, then:

```bash
pip install -r requirements.txt
```

For scalable mesh operators, install `torch_mesh_ops` and `cholespy`. The code keeps a dense fallback for smoke tests and small CPU checks.

## Preprocess

Edit `configs/multi_iso_dynamics.yaml`, then run:

```bash
python scripts/run_multi_iso.py preprocess --config configs/multi_iso_dynamics.yaml
```

Useful debug run:

```bash
python scripts/run_multi_iso.py preprocess \
  --config configs/multi_iso_dynamics.yaml \
  --max-samples 20
```

Outputs:

```text
data/processed_multi_iso_dynamics/
  manifest.jsonl
  split.json
  target_stats.json
  preprocess_stats.json
  samples.sqlite
```

By default, samples are packed into `samples.sqlite` instead of one `.npz` file per molecule. Each packed sample stores a nested multi-layer, multi-component mesh structure and cached mesh operators for training. The manifest records per-layer and per-component:

```text
tau
surface_area
enclosed_volume
mean_abs_grad_rho
num_components
num_vertices
num_faces
```

## Train

```bash
python scripts/run_multi_iso.py train --config configs/multi_iso_dynamics.yaml
```

Training writes:

```text
runs/multi_iso_dynamics/
  best.pt
  last.pt
  metrics.json
```

`best.pt` is selected by validation MAE. The default scheduler is `ReduceLROnPlateau` on validation MAE.

## Evaluate

```bash
python scripts/run_multi_iso.py eval --config configs/multi_iso_dynamics.yaml
```

## Implemented

- shell-mass quantile tau selection
- multi-isosurface extraction
- all connected components retained per layer
- `MultiIsoDataset`
- inter-layer feature construction `z_k`
- shared layer latent projection `h_k -> s_k`
- `ControlEncoder`
- `SharedDynamicsBases`
- dynamics warmup/ramp support for `lambda_dyn`
- dynamics consistency loss
- component electron-mass weighted state aggregation
- `MultiIsoDynamicsRegressor`
- train/eval scripts with best checkpoint selected by validation MAE

## Current Limitations

- production-scale batching beyond `batch_size=1`

## Tests

```bash
pytest -q
```
