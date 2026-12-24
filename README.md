# PSLG-BNN: Evaluation Metrics & Verification Artifacts

This repository contains the raw per-seed evaluation logs and statistical verification scripts accompanying the IEEE Signal Processing Letters submission:

> **PSLG-BNN: A Hybrid Binary Coordinate-Based Pixel-Streaming GAN with Resolution-Invariant Activation Memory**

## Scope
Model architecture, training scripts, checkpoints, and ESP32-S3 firmware source code are intentionally **not** included in this repository due to ongoing work and intellectual property restrictions. Only metric logs, statistical reproduction scripts, and optional raw silicon capture artifacts are released.

## Contents
- `results/cifar10_metrics_cache_p9995.json`: Per-seed (`s0`, `s1`, `s2`) CIFAR-10 FID, KID ($\times10^3$), IS, and intra-class LPIPS ($N=10{,}000$).
- `results/celeba64/`: Per-seed (`seed1`–`seed3`) CelebA-64 EMA and static W8A8 PTQ metrics ($N=10{,}000$).
- `results/silicon_metrics_report.json`: Summary report for the ESP32-S3 captures (if included).
- `reproduce_stats.py`: Recomputes Table II and Table IV means, sample standard deviations, paired per-seed PTQ deltas, paired *t*-tests, and Holm-adjusted Welch tests.
- `eval_silicon_celeba64.py` *(optional)*: Regenerates the uncurated 4×4 grid and recomputes `torch-fidelity` / LPIPS metrics from `samples/silicon_samples.npz` against a user-supplied local CelebA test split (`CenterCrop(148)` resized to `64×64`).

## Usage
```bash
pip install -r requirements.txt
python reproduce_stats.py
python eval_silicon_celeba64.py --grid-mode random --seed 3 --real-dir samples/silicon_samples.npz