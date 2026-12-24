# RSF-Net: a from-scratch NumPy CNN with Re-parameterizable Scale Fusion

A small convolutional network written in NumPy only (no deep learning framework, no automatic
differentiation). Every layer, every backward pass and the optimizer are written by hand.

The network is built from depthwise-separable blocks. The **Re-parameterizable Scale Fusion (RSF)** block
trains three parallel depthwise paths (3x3, 5x5 and 3x3 with dilation 2) mixed by a learned per-channel
softmax. After training, the three paths merge exactly into one 5x5 depthwise kernel, so the deployed
network has the same size and inference cost as a plain 5x5 network.

Course: Artificial Neural Networks (ANN), NUST. Supervisor: Farrukh Qureshi.

## Results (Fashion-MNIST, half width, 10 epochs, one seed per model)

| Model | Deployed params | Test acc % (trained) | Test acc % (merged) | Max logit diff |
|---|---|---|---|---|
| Plain 5x5 | 10,522 | 91.81 | - | - |
| RSF | 10,522 (13,714 while training) | 92.09 | 92.09 | 4.8e-6 |

- Gradient checks: 19/19 pass (float64, central differences).
- The merge is exact: full-network logits agree to 8.9e-16 in float64.
- With one seed per model, the 0.28 point accuracy difference is not established.
- Pruning (magnitude, no fine-tuning): under a global threshold RSF loses accuracy earlier (13.91% against
  72.05% at 50% sparsity). With 50% pruned in every layer the gap shrinks to 3.5 points (46.75% plain,
  43.24% RSF). The merged RSF depthwise weights are smaller, so a shared threshold prunes them harder.

The full write-up is in `report/RSF-Net_Report.docx`.

## Files

| File | Purpose |
|---|---|
| `layers.py` | Layers, backward passes, SGD with momentum (im2col conv, depthwise conv, RSF block, batch norm, linear, softmax cross-entropy) |
| `model.py` | Network builder (`plain`, `fixed`, `rsf`), merge routine, parameter counts |
| `train.py` | Fashion-MNIST loader, training loop, checkpoints, evaluation, latency timing |
| `gradcheck.py` | Gradient checks and merge-equivalence tests |
| `results.py` | Results table and training curves |
| `prune_sensitivity.py` | Layer sensitivity and global magnitude pruning |
| `bench.py` | Timing benchmark |
| `RSF_Net_Colab.ipynb` | Notebook that runs everything on Google Colab with Drive checkpoints |
| `runs/` | Trained checkpoints and `result.json` for both networks |
| `results/` | Results table, curves, pruning outputs |

## Reproduce

Requires Python 3 with `numpy` and `matplotlib`. NumPy runs on the CPU, so a GPU gives no speed-up.
Training takes about 2.2 hours (plain) and 3.9 hours (RSF) on a Colab CPU.

```
python gradcheck.py
python train.py --kind plain --seed 0 --epochs 10 --width half --out runs --data data
python train.py --kind rsf   --seed 0 --epochs 10 --width half --out runs --data data
python results.py --runs runs
python prune_sensitivity.py --runs runs/plain_half_s0 runs/rsf_half_s0 --data data
```

Fashion-MNIST downloads automatically into `--data` on the first run.

## Authors
- Hafsa Parker
- Sadia Amin
