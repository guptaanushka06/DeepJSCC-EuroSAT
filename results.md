# DeepJSCC EuroSAT: Empirical Results

All numbers in this file are copied from `results/final/master_summary_v2.csv`, `results/efficiency.csv` and `results/final/cpu_benchmark.csv`. If you re-run an experiment, regenerate the tables rather than editing them by hand.

**Dataset**: EuroSAT RGB, 64×64×3, 10 classes, 27,000 images split 21,600 / 2,700 / 2,700 (train / val / test), split seed 42.
**Channel budget**: k = 4,096 real channel uses = 2,048 complex symbols per image (ρ_real = 4,096/12,288 = 1/3; ρ_complex = 2,048/12,288 = 1/6).
**Hardware**: NVIDIA RTX 4050 Laptop GPU (training and GPU latency) and a local CPU (CPU latency).

## 0. Protocol notes (read before the tables)

- **Channels.** The AWGN channel adds noise of variance 1/(2·SNR) per real component. The Rayleigh channel is *block fading*: one complex gain h ~ CN(0,1) per image, perfect CSI, MMSE equalisation (`channels.py`). All models are trained on AWGN only; Rayleigh results are zero-shot.
- **PSNR** is computed from the pooled MSE over the test set. The mean of per-image PSNR is higher than the pooled value, by Jensen's inequality (for example Model 4: 16.13 dB pooled vs 18.08 dB per-image mean at AWGN 10 dB), so values from papers that average per-image PSNR are not directly comparable.
- **Evaluators.** ResNet-18 (clean test accuracy 95.85%, seed 42) supplies the semantic-loss gradient for Model 3b, so its accuracy is a *seen-classifier* number. MobileNet-V2 (clean test accuracy 96.93%, seed 1337) is never used in training or checkpoint selection and is the fairer transfer measure. `train.py` logs its validation accuracy (`val_acc_clf2`) for monitoring only.
- **Checkpoint selection.** Model 3b selects on ResNet-18 validation accuracy with a validation-PSNR floor of 25 dB. All other models select on validation PSNR.
- **Hyper-parameter choice.** The three λ values were compared using test-set results, so naming λ = 0.0003 the operating point is a post-hoc choice. The test set is therefore not fully held out for that decision.
- **Seeds.** Only Model 3b λ = 0.0003 was run with three seeds (42, 43, 44). Every other row is a single run. The seed ± std is the sample standard deviation over the 3 seeds. The base model is shared across seeds.
- **Training length.** Model 3 (SwinIR) is configured for 15 epochs but its log ends at epoch 6. Model 3b λ = 0.001 has two runs (6 and 10 epochs); both are shown.
- **Missing control.** A CNN refiner trained with MSE only (`configs/model3_cnn.yaml`) has no results, so the benefit of the semantic loss cannot be separated from the change of refiner architecture. The comparison between Model 3 (SwinIR, MSE) and Model 3b (CNN, MSE + λ·CE) changes both things at once.

## 1. Main results at SNR = 10 dB (N = 2,700 test images)

### AWGN channel

| Model | Params (train / total) | PSNR (dB) | SSIM | ResNet-18 acc. | 95% Wilson CI | MobileNet-V2 acc. |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| Model 1 Fair (PlainDeepJSCC) | 777k / 777k | 31.07 | 0.8871 | 66.37% | [64.57, 68.13]% | 42.04% |
| Model 2d (ResNetJSCC_2d, 30 ep) | 3.67M / 4.35M | 25.44 | 0.6848 | 24.59% | [23.00, 26.25]% | 16.59% |
| Model 2d Long (60 ep) | 3.67M / 4.35M | 25.52 | 0.6879 | 24.70% | [23.11, 26.36]% | 16.37% |
| Model 3 (frozen 2d + SwinIR/FiLM refiner, MSE) | 671k / 5.02M | 25.46 | 0.6863 | 24.41% | [22.83, 26.07]% | 15.74% |
| Model 3b, λ=0.0003, seed 42 | 669k / 5.02M | 25.39 | 0.6703 | 74.11% | [72.42, 75.73]% | 47.11% |
| Model 3b, λ=0.0003, seed 43 | 669k / 5.02M | 25.40 | 0.6721 | 73.81% | [72.12, 75.43]% | 44.48% |
| Model 3b, λ=0.0003, seed 44 | 669k / 5.02M | 25.41 | 0.6719 | 72.63% | [70.92, 74.28]% | 44.96% |
| Model 3b, λ=0.001, seed 42 (6 ep) | 669k / 5.02M | 25.23 | 0.6532 | 72.33% | [70.61, 73.98]% | 41.33% |
| Model 3b, λ=0.001, seed 42 (10 ep) | 669k / 5.02M | 25.28 | 0.6579 | 74.48% | [72.80, 76.09]% | 50.15% |
| Model 3b, λ=0.003, seed 42 | 669k / 5.02M | 25.08 | 0.6357 | 75.96% | [74.31, 77.53]% | 39.96% |
| Model 4 (full SwinJSCC) | 2.66M / 2.66M | 16.13 | 0.5524 | 10.19% | [9.10, 11.39]% | 10.19% |
| Ablation C (SwinJSCC, no shift) | 2.66M / 2.66M | 27.06 | 0.7592 | 34.81% | [33.04, 36.63]% | 19.70% |
| Ablation A (ConvJSCC) | 2.59M / 2.59M | 27.66 | 0.7659 | 39.33% | [37.50, 41.19]% | 20.78% |
| **Model 3b, λ=0.0003, mean ± std (3 seeds)** | 669k / 5.02M | 25.40 ± 0.01 | 0.671 ± 0.001 | **73.52% ± 0.78%** | — | **45.52% ± 1.40%** |

### Rayleigh block-fading channel (zero-shot)

| Model | Params (train / total) | PSNR (dB) | SSIM | ResNet-18 acc. | 95% Wilson CI | MobileNet-V2 acc. |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| Model 1 Fair (PlainDeepJSCC) | 777k / 777k | 26.94 | 0.8506 | 59.37% | [57.51, 61.21]% | 36.96% |
| Model 2d (ResNetJSCC_2d, 30 ep) | 3.67M / 4.35M | 23.80 | 0.6712 | 23.04% | [21.49, 24.67]% | 15.48% |
| Model 2d Long (60 ep) | 3.67M / 4.35M | 23.81 | 0.6724 | 22.93% | [21.38, 24.55]% | 15.26% |
| Model 3 (frozen 2d + SwinIR/FiLM refiner, MSE) | 671k / 5.02M | 23.84 | 0.6729 | 22.89% | [21.34, 24.51]% | 14.67% |
| Model 3b, λ=0.0003, seed 42 | 669k / 5.02M | 23.76 | 0.6546 | 66.56% | [64.76, 68.31]% | 43.78% |
| Model 3b, λ=0.0003, seed 43 | 669k / 5.02M | 23.77 | 0.6562 | 66.07% | [64.26, 67.83]% | 40.93% |
| Model 3b, λ=0.0003, seed 44 | 669k / 5.02M | 23.77 | 0.6563 | 65.22% | [63.40, 66.99]% | 41.11% |
| Model 3b, λ=0.001, seed 42 (6 ep) | 669k / 5.02M | 23.68 | 0.6372 | 63.93% | [62.10, 65.72]% | 36.30% |
| Model 3b, λ=0.001, seed 42 (10 ep) | 669k / 5.02M | 23.68 | 0.6417 | 65.89% | [64.08, 67.65]% | 43.48% |
| Model 3b, λ=0.003, seed 42 | 669k / 5.02M | 23.54 | 0.6177 | 66.41% | [64.61, 68.17]% | 33.48% |
| Model 4 (full SwinJSCC) | 2.66M / 2.66M | 16.13 | 0.5523 | 10.19% | [9.10, 11.39]% | 10.19% |
| Ablation C (SwinJSCC, no shift) | 2.66M / 2.66M | 24.30 | 0.7373 | 31.04% | [29.32, 32.81]% | 18.78% |
| Ablation A (ConvJSCC) | 2.59M / 2.59M | 25.34 | 0.7461 | 37.00% | [35.20, 38.84]% | 18.85% |
| **Model 3b, λ=0.0003, mean ± std (3 seeds)** | 669k / 5.02M | 23.77 ± 0.01 | 0.656 ± 0.001 | **65.95% ± 0.68%** | — | **41.94% ± 1.60%** |

The Wilson interval is the 95% interval for a binomial proportion at N = 2,700. Intervals for the 3-seed mean are omitted because seed variation, not only test-set sampling, drives that spread.

**Reading the table.** Model 3b raises ResNet-18 accuracy from about 24% (Model 2d / 3) to 72–76% and MobileNet-V2 accuracy from about 16% to 40–50%, at a cost of 0.03 to 0.4 dB against the Model 2d base. Model 1 Fair (the plain CNN) has the best PSNR (31.07 dB) and SSIM, and ConvJSCC (27.66 dB) beats every Model 2d / 3 / 3b variant in PSNR. MobileNet-V2 accuracy for Model 3b is still far below the clean-image 96.93%.

## 2. Stage 4: Swin transformer JSCC and ablations

| Experiment | Attention | Params | AWGN 10 dB PSNR | SSIM | ResNet-18 | MobileNet-V2 | GPU latency (bs=1) |
| :-- | :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| B. Full SwinJSCC | Shifted windows | 2,657,008 | 16.13 dB | 0.5524 | 10.19% | 10.19% | 19.89 ms |
| C. SwinJSCC-NoShift | Regular windows | 2,657,008 | 27.06 dB | 0.7592 | 34.81% | 19.70% | 19.08 ms |
| A. ConvJSCC | Convolutions only | 2,585,092 | 27.66 dB | 0.7659 | 39.33% | 20.78% | 7.30 ms |

**Model 4 collapsed.** Both classifiers report exactly 10.19% because the 2,700 per-image predictions in `results/model4/per_image_awgn_10.csv` are all class 9 (SeaLake), and 275 / 2,700 = 10.185% of the test images are SeaLake. PSNR is also almost identical on AWGN and Rayleigh (16.1294 dB vs 16.1275 dB, `results/model4/test_metrics.csv`), and constant across SNR, which means the decoder output no longer depends on the channel. We describe this as a training failure of the from-scratch model; we did not run a diagnostic that identifies the cause.

**Shifted windows.** Removing the cyclic shift (Ablation C) restores training: +10.93 dB PSNR and 10.19% → 34.81% ResNet-18 accuracy. A plausible explanation is that shifted-window masking on the 8×8 and 4×4 token grids leaves very small attention windows; this was not tested directly. For Ablation C, validation PSNR at epoch 30 (AWGN 10 dB) is 27.12 dB and the test PSNR is 27.06 dB (`results/model4_noshift/test_metrics.csv`).

**Matched resources.** The parameter-matched ConvJSCC (2.59 M) beats both Swin variants in PSNR, accuracy and latency (7.30 ms vs 19.89 ms).

## 3. Efficiency (GPU)

From `results/efficiency.csv`. Rows for Model 3b seeds, λ = 0.001 and λ = 0.003 were not profiled separately; they share the λ = 0.0003 architecture and parameter count.

| Model | Trainable | Total | Checkpoint (MB) | GPU latency bs=1 | GPU throughput bs=64 | Peak GPU VRAM |
| :-- | :--: | :--: | :--: | :--: | :--: | :--: |
| Model 1 Fair | 777,287 | 777,287 | 8.94 | 2.78 ms | 22,473 img/s | 74.0 MB |
| Model 2d | 3,668,773 | 4,351,845 | 44.68 | 6.29 ms | 10,543 img/s | 129.1 MB |
| Model 2d Long | 3,668,773 | 4,351,845 | 44.68 | 8.38 ms | 9,778 img/s | 129.4 MB |
| Model 3 (SwinIR) | 670,891 | 5,022,736 | 27.10 | 40.26 ms | 94 img/s | 1,447.0 MB |
| Model 3b (CNN refiner) | 669,453 | 5,021,298 | 24.41 | 8.89 ms | 754 img/s | 315.8 MB |
| Model 4 (Full SwinJSCC) | 2,657,008 | 2,657,008 | 30.97 | 19.89 ms | 3,326 img/s | 106.8 MB |
| Ablation C (NoShift) | 2,657,008 | 2,657,008 | 30.84 | 19.08 ms | 2,769 img/s | 103.6 MB |
| Ablation A (ConvJSCC) | 2,585,092 | 2,585,092 | 29.72 | 7.30 ms | 9,926 img/s | 72.2 MB |

## 4. CPU latency (`results/final/cpu_benchmark.csv`)

Measured on one image (`AnnualCrop_1.jpg`), 5-run average. PSNR in this table is for that single image and is **not** the test-set PSNR.

| Model | CPU latency (bs=1) | Single-image PSNR | Peak traced RAM |
| :-- | :--: | :--: | :--: |
| Ablation A (ConvJSCC) | 42.91 ms | 35.29 dB | 99.95 MB |
| Model 2d | 45.51 ms | 33.12 dB | 96.84 MB |
| Model 1 Fair | 49.00 ms | 37.55 dB | 96.56 MB |
| Ablation C (SwinJSCC, no shift) | 54.28 ms | 32.92 dB | 99.67 MB |
| Model 2d Long | 55.51 ms | 33.34 dB | 97.03 MB |
| Model 4 Full SwinJSCC | 61.21 ms | 23.77 dB | 99.20 MB |
| Model 3b (λ = 0.001) | 66.04 ms | 32.32 dB | 98.73 MB |
| Model 3b (λ = 0.0003) | 75.17 ms | 32.80 dB | 98.39 MB |
| Model 3 (SwinIR) | 216.29 ms | 33.27 dB | 98.04 MB |

**Memory.** "Peak traced RAM" is the Python-heap figure from `tracemalloc` (about 100 MB). It excludes model weights held by PyTorch's allocator. With the 9 benchmarked models cached together, the process working set (RSS) was about 1.60 GB. Both fit within a 16 GB Hugging Face Space.

## 5. Findings and limits

1. **Semantic loss.** Model 3b (λ = 0.0003, seed 42) reaches 74.11% ResNet-18 and 47.11% MobileNet-V2 accuracy at 10 dB AWGN, against 24.70% / 16.37% for Model 2d Long and 66.37% / 42.04% for Model 1 Fair. Its PSNR is 25.39 dB, 0.13 dB below Model 2d Long but 5.7 dB below Model 1 Fair.
2. **Seed spread.** Over seeds 42/43/44 the AWGN 10 dB figures are PSNR 25.40 ± 0.01 dB, ResNet-18 73.52% ± 0.78% and MobileNet-V2 45.52% ± 1.40%. The three seeds share one base model, so this measures refiner-training variance only.
3. **Transfer.** The MobileNet-V2 gain (+23 to +34 pp over the base) is smaller than the ResNet-18 gain (+48 to +51 pp), consistent with part of the improvement being specific to the classifier that supplied the loss.
4. **Rayleigh.** The ranking is unchanged under zero-shot Rayleigh block fading, with a 2–10 pp drop in accuracy relative to AWGN.
5. **Limits.** One dataset, 64×64 patches, simulated channels with perfect CSI, no digital-codec baseline, single runs except for one configuration, and no CNN-MSE control.

## 6. Figures

Plots are in `results/final/plots/` and `results/final/semantic_analysis/` (PSNR, SSIM and accuracy against SNR on both channels, the Stage 4 ablation chart, confusion matrices and the Pareto curve). Check that each image was generated at 300 dpi before submitting it to a venue.
