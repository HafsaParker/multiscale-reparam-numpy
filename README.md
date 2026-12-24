# RSF-Net: a from-scratch NumPy CNN with Re-parameterizable Scale Fusion

A small convolutional network written in NumPy only (no deep learning framework, no automatic
differentiation). Every layer, every backward pass and the optimizer are written by hand.

The network is built from depthwise-separable blocks. The **Re-parameterizable Scale Fusion (RSF)** block
trains three parallel depthwise paths (3x3, 5x5 and 3x3 with dilation 2) mixed by a learned per-channel
softmax. After training, the three paths merge exactly into one 5x5 depthwise kernel, so the deployed
network has the same size and inference cost as a plain 5x5 network.

Course: SE-801 Artificial Neural Networks, NUST PNEC. Supervisor: Dr. Muhammad Farrukh Qureshi.

## What the study shows

- The merge is exact: full-network logits agree to ~1e-15 in float64 (4.8e-6 in float32).
- At equal deployed size (10,522 params), RSF and the plain 5x5 network are close in accuracy.
  Multi-seed runs (`SEEDS="0 1 2"`) report mean +/- SD so the gap can actually be judged.
- Under a single **global** magnitude threshold (no fine-tuning) RSF degrades earlier, but this is a
  weight-scale artifact: the merged RSF depthwise kernels are smaller, so a shared threshold removes
  more of them. Pruning the **same fraction in every layer** closes most of the gap. `prune_sensitivity.py`
  reports layer, global and uniform pruning so the three can be compared directly.

## Files

| File | Purpose |
|---|---|
| `layers.py` | Layers, hand-derived backward passes, SGD (im2col conv, depthwise conv, RSF block, batch norm, linear, softmax cross-entropy) |
| `model.py` | Network builder (`plain`, `fixed`, `rsf`), exact merge routine, parameter counts |
| `train.py` | Fashion-MNIST loader, training loop, per-epoch checkpoints (resumable), evaluation |
| `gradcheck.py` | 19 finite-difference gradient checks + merge-equivalence tests (float64) |
| `data_check.py` | Asserts the 60k train / 10k test split is disjoint |
| `shapes.py` | Tensor-shape trace for one minibatch (plain + RSF, training and merged, branch shapes) |
| `results.py` | Accuracy table (mean +/- SD across seeds) and training curves |
| `prune_sensitivity.py` | Layer, global and uniform magnitude pruning, with bootstrap CIs and two-subset robustness |
| `finetune.py` | Post-pruning fine-tuning at 50% global sparsity |
| `compute_card.py` | Single-machine compute card: train s/epoch, batch-1 and batch-64 latency, model size, host info |
| `bench.py` | Quick timing probe (CIFAR-sized input) |
| `plotstyle.py` | Shared figure styling (fonts, line widths, colour-blind-safe palette) |
| `run_all.sh` | Runs the whole pipeline end to end |
| `RSF_Net_Colab.ipynb` | Notebook that runs everything on Google Colab with Drive checkpoints |

## Reproduce

Requires Python 3 with the packages in `requirements.txt` (`numpy`, `matplotlib`).
NumPy runs on the CPU, so a GPU gives no speed-up.

```bash
pip install -r requirements.txt
SEEDS="0 1 2" WIDTH=half EPOCHS=10 bash run_all.sh
```

`run_all.sh` runs, in order: gradient checks, the split-disjointness assertion, the tensor-shape trace,
training for `plain`, `fixed` and `rsf` at each seed, the results table and curves, the pruning suite,
post-pruning fine-tuning, and the compute card. Everything lands under `results/`. Training is resumable:
rerun the same command after a Colab disconnect and it continues from the last checkpoint.

Rough CPU cost per seed at half width, 10 epochs: ~0.9 h plain, ~1.5 h RSF, ~1.5 h fixed-mix. Three seeds
is therefore most of a day of CPU; start it early. Fashion-MNIST downloads automatically into `--data` on
the first run.

### Which script makes which table or figure

| Output | Script |
|---|---|
| Gradient-check table | `gradcheck.py` |
| Tensor-shape trace | `shapes.py` |
| Accuracy table (mean +/- SD) + training curves | `results.py` |
| Layer sensitivity figure, global pruning figure, uniform pruning | `prune_sensitivity.py` |
| Post-pruning fine-tuning numbers | `finetune.py` |
| Compute card (timing, size, host) | `compute_card.py` |

## Authors
- Sadia Amin
- Hafsa Parker
