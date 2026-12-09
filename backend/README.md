# DeepJSCC Inference Backend & Deployment Guide

This directory contains the self-contained, lightweight inference engine designed for interactive demonstrations on **Streamlit** and **Hugging Face Spaces**.

---

## 1. Architecture & Capabilities

The backend (`backend/inference.py`) is decoupled from all training pipelines:
- **Zero Training Dependencies**: Direct loading of saved `.pt` state dicts without retraining or data loaders.
- **Universal Preprocessing**: Ingests arbitrary RGB image inputs (PIL, NumPy, file paths), normalizes dynamically, and resizes to the EuroSAT standard ($64 \times 64 \times 3$).
- **Strict Bandwidth & Channel Constraints**: Enforces identical $k_{\text{real}} = 4,096$ real channel uses per image ($\rho_{\text{real}} = 1/3$, $\rho_{\text{complex}} = 1/6$) over simulated AWGN or Rayleigh fading channels.
- **Dual Semantic Evaluators**: Evaluates both primary seen (ResNet-18) and secondary independent unseen (MobileNet-V2) classifiers simultaneously.
- **In-Memory Checkpoint Caching**: Keeps loaded models in GPU/CPU memory to reduce repeated checkpoint-loading overhead. Actual inference latency varies by architecture and hardware (see Section 5).

---

## 2. Directory Structure

```
DeepJSCC-EuroSAT/
├── backend/
│   ├── inference.py
│   ├── test_backend.py
│   └── README.md
├── checkpoints/             # Not included; obtain trained weights separately
├── configs/                 # YAML architecture specifications
├── channels.py              # Power normalization and channel simulations
└── requirements.txt         # Project dependencies
```
**Checkpoint availability:** Model checkpoints and classifier weights are not distributed in this GitHub repository. The inference engine can initialize model architectures without checkpoints, but it will use randomly initialized weights. Such outputs are intended only for software pipeline testing, not research evaluation.

---

## 3. Quickstart Usage Example

```python
from backend.inference import DeepJSCCInferenceEngine
from PIL import Image

# Initialize engine (auto-selects CUDA if available, else CPU)
engine = DeepJSCCInferenceEngine()

# Perform inference
result = engine.transmit_and_reconstruct(
    img_input="sample_satellite_annualcrop.jpg",
    model_key="Model 3b: Semantic Refiner (λ=0.0003, Seed 42)",
    channel="awgn",
    snr_db=10.0
)

print(f"PSNR: {result['psnr_db']} dB | SSIM: {result['ssim']}")
print(f"ResNet-18 Semantic Prediction: {result['reconstructed_resnet18']['class_name']} ({result['reconstructed_resnet18']['confidence']*100:.1f}%)")
print(f"Inference Latency: {result['latency_ms']} ms")

# Display or save reconstructed image
result['reconstructed_image'].save("reconstructed_output.png")
```
**Note:** This example requires the corresponding trained Model 3b checkpoint and classifier weights. Without them, the engine may use randomly initialized JSCC weights and return unavailable semantic predictions. The resulting metrics must not be interpreted as trained-model performance.

---

## 4. Verification Suite

Run the automated backend test suite:
```bash
python backend/test_backend.py
```
The script iterates through the models registered in `AVAILABLE_MODELS` and exercises the end-to-end inference pipeline, including model initialization, image preprocessing, channel simulation, reconstruction, PSNR/SSIM calculation, and semantic prediction handling.

**Important:** This is a software pipeline smoke test, not a validation of trained-model performance. When checkpoints are unavailable, the backend initializes models with random weights and skips unavailable classifier predictions. A passing test therefore confirms execution without necessarily confirming trained checkpoint compatibility or reproducing the reported research metrics.

---

## 5. Hugging Face Spaces & CPU Deployment Benchmarks

Empirical CPU benchmarks measured with Python 3.12, PyTorch on CPU (`device="cpu"`, 5-run average, single-image latency profiling on `AnnualCrop_1.jpg`):

| Model Architecture | CPU Latency (bs=1) | GPU Latency (bs=1) | Checkpoint Size | Canonical Test PSNR (N=2,700) |
| :--- | :---: | :---: | :---: | :---: |
| **Ablation A (ConvJSCC)** | **`42.91 ms`** | $7.30\text{ ms}$ | $29.72\text{ MB}$ | **`27.66 dB`** |
| **Model 2d (ResNetJSCC Layer-3)** | **`45.51 ms`** | $6.29\text{ ms}$ | $44.68\text{ MB}$ | **`25.44 dB`** |
| **Model 1 Fair (PlainDeepJSCC)** | **`49.00 ms`** | $2.78\text{ ms}$ | $8.94\text{ MB}$ | **`31.07 dB`** |
| **Ablation C (SwinJSCC, no shift; W-MSA only)** | **`54.28 ms`** | $19.08\text{ ms}$ | $30.84\text{ MB}$ | **`27.06 dB`** |
| **Model 2d Long (60 Epochs)** | **`55.51 ms`** | $8.38\text{ ms}$ | $44.68\text{ MB}$ | **`25.52 dB`** |
| **Model 4 (Full SwinJSCC)** | **`61.21 ms`** | $19.89\text{ ms}$ | $30.97\text{ MB}$ | **`16.13 dB`** |
| **Model 3b Semantic Refiner ($\lambda=0.001$)** | **`66.04 ms`** | $8.89\text{ ms}$ | $24.41\text{ MB}$ | **`25.23 dB`** |
| **Model 3b Semantic Refiner ($\lambda=0.0003$)** | **`75.17 ms`** | $8.89\text{ ms}$ | $24.41\text{ MB}$ | **`25.39 dB`** |
| **Model 3 SwinIR Refiner** | **`216.29 ms`** | $40.26\text{ ms}$ | $27.10\text{ MB}$ | **`25.46 dB`** |

GPU latency and checkpoint size for the Model 3b λ = 0.001 row are those measured for the λ = 0.0003 architecture; the GPU benchmark was not run separately for that configuration (CPU latency and PSNR are separate measurements).

**Reproducibility note:** The benchmark measurements reported above were obtained using trained model checkpoints and the documented evaluation setup. These checkpoints are not included in this repository. Reproducing the reported measurements requires obtaining the corresponding trained weights and using the specified hardware and evaluation conditions. Running the inference backend without checkpoints only verifies software execution and does not reproduce the reported model performance.

### Deployment Key Takeaways:
1. **No CUDA Requirement**: The backend falls back to standard CPU execution when no GPU is available.
2. **Realistic Process Memory**: Total OS Working Set (RSS) with the **9 benchmarked models concurrently cached** was **`1.60 GB`** (with total model weights of $320\text{ MB}$ on disk). Pure Python heap allocations are $100.73\text{ MB}$ (`tracemalloc`). This consumes only ~10% of Hugging Face Spaces' 16 GB RAM allowance.
3. **Responsive Interactivity**: 8 of the 9 architectures run in under 80 ms per image on CPU (7 of 9 under 70 ms); only the SwinIR refiner (216 ms) is slower.
4. **Standalone Portability**: Deployment requires only `backend/`, `checkpoints/`, `configs/`, `channels.py`, and `requirements.txt`. No training scripts or raw datasets are needed.

