# SUREGRN

An SKNSH implementation of three core modules for TF–target prediction:

- **State-conditioned cross-modal encoding:** paired RNA–ATAC statistics, gated fusion with fixed gene embeddings, and state-conditioned edge evidence.
- **TCR-MP:** task-oriented residual subspace selection and competitive channel allocation within a three-layer GAT.
- **Implicit relation inference:** a low-rank fourth-order relation kernel, training-positive anchors, and a strongly convex equilibrium solver.

## Run

Use Python 3.10 or 3.11. For GPU training, install a PyTorch build compatible with your CUDA device, then install the remaining dependencies.

```bash
pip install -r requirements.txt
python train.py --device cuda --output runs/SKNSH
```

For a short execution check on CPU:

```bash
python train.py --device cpu --epochs 1 --output runs/smoke
```

The SKNSH configuration is in `configs/sknsh.json`: 8 latent states, 3 GAT layers, a maximum of 8 residual channels per node, a global budget of 2N channels per layer, and relation-kernel rank 16. Each run starts from random initialization with seed 8888. Outputs include the selected checkpoint, training log, validation/test metrics, and per-TF metrics.

## Code

```text
suregrn/state_encoder.py   State-conditioned cross-modal encoding
suregrn/tcr.py             Competitive residual message passing
suregrn/implicit.py        Low-rank kernel and implicit differentiation
suregrn/model.py           Three-layer model and edge decoder
suregrn/data.py            Frozen SKNSH inputs and splits
suregrn/training.py        Training, checkpoint selection, and evaluation
```
