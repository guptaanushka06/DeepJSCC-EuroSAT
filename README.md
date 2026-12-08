---
title: DeepJSCC EuroSAT Transmission Suite
emoji: 📡
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# Deep Joint Source-Channel Coding (DeepJSCC) on EuroSAT

PyTorch code, trained results and a Streamlit demo for sending 64×64 EuroSAT satellite patches over a noisy channel with a learned joint source-channel code, and for measuring both pixel quality (PSNR, SSIM) and downstream classification accuracy after the channel.

**Main finding.** Adding a classifier-guided receiver-side refiner (Model 3b, loss = MSE + λ·CE) to a ResNet-18 JSCC base raises ResNet-18 accuracy at 10 dB AWGN from about 25% to 72–76% and unseen MobileNet-V2 accuracy from about 16% to 40–50%, at a PSNR cost of 0.03–0.4 dB relative to the base. A plain CNN JSCC (Model 1) still has the best PSNR. The gain comes with the semantic loss; we did not run a CNN refiner trained with MSE only, so it cannot be separated from the change of refiner. Full numbers and caveats are in [`results.md`](results.md).

---

## 1. Setting

| Item | Value |
| :-- | :-- |
| Data | EuroSAT RGB, 64×64×3, 10 classes, 27,000 images, split 80/10/10 with seed 42 |
| Source size | N = 12,288 real values |
| Channel budget | k = 4,096 real uses = 2,048 complex symbols (ρ_real = 1/3, ρ_complex = 1/6) |
| Power | Average power per complex symbol = 1 (`power_normalize`: z / sqrt(2·mean(z²))) |
| AWGN | Noise variance 1/(2·SNR) per real component |
| Rayleigh | Block fading: one complex gain h ~ CN(0,1) per image, perfect CSI, MMSE equalisation |
| Training | AWGN only, SNR sampled uniformly from 0–20 dB per batch; Rayleigh is evaluated zero-shot |
| Evaluators | ResNet-18 (clean test 95.85%) and MobileNet-V2 (clean test 96.93%) |

## 2. Models

| Model | Sender / receiver | Refiner | Loss |
| :-- | :-- | :-- | :-- |
| 1 (`PlainDeepJSCC`) | convolutional encoder and decoder, 0.78 M params | none | MSE |
| 2d (`ResNetJSCC_2d`) | ResNet-18 up to layer 3 (256×4×4 = 4,096 values), Conv2d(256→256) + PReLU adapter, receiver Conv2d + Dropout + transposed-conv decoder; layer 3 unfrozen | none | MSE |
| 3 (`SwinRefineJSCC`) | frozen Model 2d | SwinIR with SNR FiLM, 671 k params | MSE |
| 3b (`SwinRefineJSCC`, CNN refiner) | frozen Model 2d | plain CNN residual refiner, 669 k params, ignores SNR | MSE + λ·CE (frozen ResNet-18), λ ∈ {0.0003, 0.001, 0.003} |
| 4 (`SwinJSCC`) | end-to-end Swin transformer JSCC, 2.66 M params | none | MSE |
| Ablations | `SwinJSCC` without shifted windows; parameter-matched `ConvJSCC` (2.59 M) | none | MSE |

Layer 3 is used instead of layer 4 because a 64×64 input reaches 512×2×2 = 2,048 values at layer 4, which would need a dense projection to fill 4,096 channel uses; layer 3 gives 4,096 values directly. Layer-4 variants (`configs/model2*.yaml`, `configs/model3_layer4_swinir.yaml`) are included for completeness; **they are not part of the final benchmark and have no results in this repository.**

Pipeline for the refiner models:

```
image → ResNet-18 (to layer 3) → Conv adapter → power normalise → channel → receiver conv + decoder
      → preliminary image → refiner (SwinIR + SNR FiLM, or CNN) → residual added, clamped to [0, 1]
```

## 3. Results at 10 dB (test set, N = 2,700)

| Model | PSNR (AWGN) | ResNet-18 acc. | MobileNet-V2 acc. |
| :-- | :--: | :--: | :--: |
| 1 Fair | 31.07 dB | 66.37% | 42.04% |
| 2d | 25.44 dB | 24.59% | 16.59% |
| 3 (SwinIR, MSE) | 25.46 dB | 24.41% | 15.74% |
| 3b, λ = 0.0003 (3-seed mean ± std) | 25.40 ± 0.01 dB | 73.52% ± 0.78% | 45.52% ± 1.40% |
| 4 (full SwinJSCC) | 16.13 dB | 10.19% (collapsed) | 10.19% (collapsed) |
| ConvJSCC | 27.66 dB | 39.33% | 20.78% |

See [`results.md`](results.md) for Rayleigh results, confidence intervals, ablations, efficiency and the evaluation protocol. Note that the λ values were compared on the test set, and that ResNet-18 supplies the training gradient for Model 3b, so MobileNet-V2 is the fairer transfer measure.

**Reproducibility note:** Reported results correspond to the experimental configurations and evaluation protocol documented in this repository. Model checkpoints are not included, and reproducing the reported metrics requires training the corresponding models and classifiers. The test-set use during hyperparameter comparison is disclosed above and should be considered when interpreting the reported results.

## 4. Running

```bash
pip install -r requirements.txt
python train.py --config configs/model3b_lam0.0003.yaml
python eval.py  --config configs/model3b_lam0.0003.yaml --checkpoint checkpoints/model3b_lam0.0003/best.pt --save_per_image
python stats.py            # Wilson intervals, paired bootstrap, McNemar
python tests/verify_pipeline.py
streamlit run app.py
```

The `checkpoints/` directory is **not included** in this repository. Pretrained model weights are not currently distributed with this GitHub repository. To reproduce the experiments, first download the EuroSAT dataset and train the classifiers using `python classifier.py --train` and `python classifier.py --train_second`, followed by the required JSCC models using `python train.py --config configs/<model>.yaml`.

The evaluation and Streamlit inference workflows require the corresponding trained checkpoints. The `run_all.py` script executes the main training stages in sequence. However, the three-seed replications (`model3b_lam0.0003_s43` and `model3b_lam0.0003_s44`) and the separate 10-epoch balanced run (`model3b_lam0.001_10ep`) must be launched individually using `train.py` and their respective configuration files.

## 5. Repository layout

| Path | Contents |
| :-- | :-- |
| `models/`, `channels.py`, `classifier.py`, `data.py` | model definitions, channels, evaluators, data split |
| `train.py`, `eval.py`, `stats.py`, `efficiency.py`, `semantic_analysis.py` | training, evaluation, statistics, profiling, analysis |
| `configs/` | one YAML per run |
| `results/` | per-run logs, test metrics and per-image CSVs; `results/final/` holds the summary tables and plots |
| `app.py`, `backend/` | Streamlit demo and inference engine |
| `results.md`, `training_recipes.csv` | result tables, evaluation protocol, training settings |
| `scripts/generate_final_plots.py` | 300 dpi publication-quality plots (writes to `results/final/plots/`) |

## 6. Web application

`streamlit run app.py` shows original, preliminary reconstruction, refined reconstruction and an error map, with channel selection (AWGN or Rayleigh block fading), an SNR slider from 0 to 20 dB, PSNR, SSIM, latency and ResNet-18 / MobileNet-V2 predictions.

## 7. Paper

The accompanying research manuscript is maintained separately from this code repository. Publication details and the final citation will be added here once available.
