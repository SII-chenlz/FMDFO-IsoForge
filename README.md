# FM-DFO

Minimal V1 baseline for electron-density-to-energy regression:

```text
electron density -> one isosurface mesh -> PoissonNet encoder -> atom-centered pooling -> scalar regression
```

This repo is intentionally small. It keeps only the EDBench preprocessing path, single-isosurface mesh extraction, a PoissonNet-style mesh encoder, and one scalar regression training loop.

## V1 Assumptions

- One isosurface per molecule.
- One scalar target only.
- Default target is ED5-EC `Total` energy, i.e. target index `5` in `ed_energy_5w.csv`.
- Vertex features are `[x, y, z, nx, ny, nz, tau]`.
- Atom centers and atom types are read from EDBench and used for soft atom-centered pooling.
- If marching cubes returns multiple connected components, V1 keeps the largest component and logs the event.
- Training defaults to `batch_size=1` because meshes have variable sizes and Poisson solves are per mesh.

## Install

Install PyTorch first, then:

```bash
pip install -r requirements.txt
```

For real PoissonNet training, install `torch_mesh_ops` and `cholespy`. The code has a dense fallback for tiny CPU tests, but it is not meant for large meshes.

## Preprocess

Edit `configs/data.yaml`, then run:

```bash
python scripts/preprocess_edbench.py --config configs/data.yaml
```

Useful debug run:

```bash
python scripts/preprocess_edbench.py \
  --config configs/data.yaml \
  --max-samples 100
```

Outputs:

```text
data/processed_single_iso/
  manifest.jsonl
  split.json
  target_stats.json
  preprocess_stats.json
  meshes/<mol_id>.npz
```

Each mesh cache stores:

```text
verts   (V, 3)
faces   (F, 3)
normals (V, 3)
x       (V, 7)
atom_coords (N_atoms, 3)
atom_types  (N_atoms,)
target  scalar
tau     scalar
```

## Train

```bash
python scripts/train_single_iso.py \
  --train-config configs/train.yaml \
  --model-config configs/model_single_iso_poisson.yaml
```

Outputs:

```text
runs/single_iso_poisson/
  best.pt
  last.pt
  metrics.json
```

## Evaluate

```bash
python scripts/eval_single_iso.py \
  --processed-dir data/processed_single_iso \
  --checkpoint runs/single_iso_poisson/best.pt \
  --split test
```

## Known Limitations

- Single isosurface is a baseline, not a complete representation of the density field.
- Keeping only the largest connected component can discard meaningful density fragments.
- The dense mesh-operator fallback is for smoke tests only.
- No multitask learning, multi-isosurface fusion, atom graph branch, volume branch, DDP, or experiment framework is included in V1.
