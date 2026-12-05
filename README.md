# PUSL3123 Assessment 1: CIFAR-10 MLP, CNN, Regularisation and Width/Depth (v2)

## Files

| File | Purpose |
| --- | --- |
| `Exercise_1_MLP.ipynb` | Three-layer MLP, loss/accuracy plots, confusion matrix |
| `Exercise_2_CNN.ipynb` | Three-layer CNN compared with the MLP (parameters vs compute), filters and feature maps |
| `Exercise_3_Regularisation.ipynb` | Dropout and data augmentation tested independently, plus their combination, a dropout-rate sensitivity study and an augmentation ablation |
| `Exercise_4_Width_Depth.ipynb` | Three widths and three depths (six distinct CNNs) |
| `cifar_utils.py` | Shared code: data preparation, GPU augmentation, training/evaluation loop, statistics, plot helpers |
| `requirements.txt` | Dependencies |

Each notebook holds its own model classes, experiment design, tables, plots and analysis. Only the code that has to be identical across exercises (the data split, the training loop and the statistics) lives in `cifar_utils.py`.

## Running on Google Colab (recommended)

1. Upload this folder to Colab, or put it on Google Drive and mount it. Open a notebook and select **Runtime → Change runtime type → GPU**.
2. Choose **Run All**. CIFAR-10 downloads automatically into `./data`.
3. The notebooks are independent, so you can run them in any order. If Exercise 1 was run in the same folder, Exercise 2 reuses its cached MLP runs. Otherwise Exercise 2 trains the MLP itself.
4. Each notebook ends by writing `outputs/exN_summary.json` and a `results_exN.zip`. Download all four ZIPs, since they contain the results and figures.

If Colab disconnects, reopen the notebook and Run All again. Finished runs are cached in `outputs/runs/` and are skipped, but only if those files still exist. Keep the session folder, or work from Drive, so they survive a disconnect.

Approximate GPU time on a T4:

- Exercise 1: 5–10 min
- Exercise 2: 10–15 min
- Exercise 3: 40–60 min (35 runs)
- Exercise 4: 40–60 min (30 runs)

These are rough estimates. They were not measured on a GPU.

## Quick code test (about 5 minutes on CPU)

Set `CIFAR_SMOKE=1` before launching Jupyter. On Colab, run `import os; os.environ["CIFAR_SMOKE"]="1"` in the first cell, before the setup cell. Smoke mode uses tiny data subsets, 2 epochs and 2 seeds, and writes to `outputs_smoke/`. Its results are meaningless and must not go into the report.

## Experimental protocol

- The standard CIFAR-10 partitions are used. The 50,000 training images are split once (seed 42) into 45,000 train and 5,000 validation images. The 10,000 test images are only used to evaluate each run's already-selected checkpoint. Exercise 4 does not touch the test set at all.
- Preprocessing and training: normalisation with the CIFAR-10 channel mean and std, Kaiming initialisation, cross-entropy loss, Adam (learning rate 0.001), batch size 128, 25 epochs.
- The checkpoint kept for each run is the epoch with the lowest validation loss (early stopping).
- Main configurations use 5 training seeds (42–46). Results are reported as mean ± std, with 95% confidence intervals on paired differences. The supplementary studies use 3 seeds and report validation accuracy only, so nothing is tuned on the test set.
- Deterministic cuDNN/cuBLAS kernels are requested, but some GPU non-determinism remains. That is the reason for running several seeds.
- Augmentation (flip, ±4 px shift, ±10° rotation) is applied to training batches only. It runs on the GPU as a single affine warp.

## What has been verified

All four notebooks were executed end to end in smoke mode on synthetic data, on a CPU. The augmentation geometry was also unit-tested, and pure flips and shifts come out exact.

The code has **not** been run on the real CIFAR-10 data or on a GPU by the author of this package. When you run Exercise 1 for the first time, check that the outputs look sensible: MLP test accuracy should be around 50% and CNN test accuracy around 70%.

## References and AI use

See the last cell of each notebook and the report. The code was drafted with AI assistance. The group must edit this statement to describe their own use.