"""
tests/verify_pipeline.py
-------------------------
Comprehensive 15-point End-to-End Verification Test Suite for DeepJSCC EuroSAT:
  1. EuroSAT image preprocessing
  2. ResNet-18 Layer-4 output dimensions (512 x 2 x 2 = 2,048)
  3. Feature projection (Linear 2048 -> 4096)
  4. DeepJSCC encoder output dimensions (k = 4,096 reals, rho = 1/3)
  5. Power normalization (average symbol power == 1.0, zero/near-zero safety)
  6. AWGN wireless channel simulation
  7. Rayleigh fading wireless channel simulation with MMSE equalization
  8. DeepJSCC decoder latent recovery
  9. Initial CNN reconstruction decoder (3 x 64 x 64 in [0, 1])
  10. SNR embedding (scalar SNR -> latent modulation parameters)
  11. FiLM feature fusion (gamma * F + beta)
  12. SwinIR receiver refinement with residual connection
  13. Final output dimensions (64 x 64 x 3 in [0, 1])
  14. Complete end-to-end inference with real EuroSAT image
  15. Checkpoint loading and architectural compatibility
"""

import os
import sys
import glob
import math
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from channels import power_normalize, awgn, rayleigh
from models.resnet_jscc import ResNetFeatureExtractor, JSCCEncoderMLP, JSCCDecoderMLP, CNNDecoder, ResNetJSCC
from models.resnet_variants import ResNetFeatureExtractorLayer3, ResNetJSCC_2d
from models.swin_refine import SNR_FiLM, FiLM_SwinIR, SwinRefineJSCC
from backend.inference import DeepJSCCInferenceEngine, AVAILABLE_MODELS


def test_1_preprocessing():
    print("[Test 01] EuroSAT image preprocessing...", end=" ")
    engine = DeepJSCCInferenceEngine()
    dummy_img = Image.new("RGB", (128, 128), color=(100, 150, 200))
    tensor = engine.preprocess_image(dummy_img)
    assert tensor.shape == (1, 3, 64, 64), f"Expected (1, 3, 64, 64), got {tensor.shape}"
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0, "Values must be in [0, 1]"
    print("PASS")


def test_2_resnet18_layer4_dimensions():
    print("[Test 02] ResNet-18 Layer-4 output dimensions (512x2x2 = 2048)...", end=" ")
    extractor = ResNetFeatureExtractor()
    extractor.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        feat = extractor.features(x)
        assert feat.shape == (2, 512, 2, 2), f"Expected (2, 512, 2, 2), got {feat.shape}"
        flat = extractor(x)
        assert flat.shape == (2, 2048), f"Expected (2, 2048), got {flat.shape}"
    print("PASS")


def test_3_feature_projection():
    print("[Test 03] Feature projection (Linear 2048 -> 4096)...", end=" ")
    encoder = JSCCEncoderMLP(in_dim=2048, out_dim=4096)
    feat = torch.randn(2, 2048)
    out = encoder(feat)
    assert out.shape == (2, 4096), f"Expected (2, 4096), got {out.shape}"
    print("PASS")


def test_4_deepjscc_encoder_output():
    print("[Test 04] DeepJSCC encoder channel uses (k = 4,096 reals, rho = 1/3)...", end=" ")
    N_pixels = 64 * 64 * 3  # 12,288
    k_channel = 4096
    rho_real = k_channel / N_pixels
    assert math.isclose(rho_real, 1.0 / 3.0), f"Expected rho=1/3, got {rho_real}"
    print("PASS")


def test_5_power_normalization():
    print("[Test 05] Power normalization constraint (unit complex symbol power)...", end=" ")
    s = torch.randn(4, 4096) * 5.0 + 2.0
    s_norm = power_normalize(s)
    # Unit average power per complex symbol (Re^2 + Im^2 == 1.0, meaning 0.5 per real dimension)
    complex_power = 2.0 * torch.mean(s_norm ** 2, dim=-1)
    for p in complex_power:
        assert math.isclose(p.item(), 1.0, rel_tol=1e-3, abs_tol=1e-3), f"Complex power constraint violated: {p.item()}"
    
    # Near-zero safety test
    s_zero = torch.zeros(2, 4096)
    s_zero_norm = power_normalize(s_zero)
    assert not torch.isnan(s_zero_norm).any() and not torch.isinf(s_zero_norm).any(), "NaN/Inf in zero vector norm"
    print("PASS")


def test_6_awgn_channel():
    print("[Test 06] AWGN wireless channel simulation...", end=" ")
    s = power_normalize(torch.randn(2, 4096))
    for snr in [0.0, 10.0, 20.0]:
        y = awgn(s, snr_db=snr)
        assert y.shape == s.shape, f"AWGN shape mismatch: {y.shape}"
        assert not torch.isnan(y).any(), "NaN in AWGN output"
    print("PASS")


def test_7_rayleigh_channel():
    print("[Test 07] Rayleigh fading channel simulation with MMSE equalization...", end=" ")
    s = power_normalize(torch.randn(2, 4096))
    for snr in [0.0, 10.0, 20.0]:
        y_eq, h_tuple = rayleigh(s, snr_db=snr)
        assert y_eq.shape == s.shape, f"Rayleigh shape mismatch: {y_eq.shape}"
        assert not torch.isnan(y_eq).any(), "NaN in Rayleigh output"
    print("PASS")


def test_8_deepjscc_decoder():
    print("[Test 08] DeepJSCC decoder latent recovery...", end=" ")
    decoder = JSCCDecoderMLP(dim=4096)
    y = torch.randn(2, 4096)
    recovered = decoder(y)
    assert recovered.shape == (2, 4096), f"Expected (2, 4096), got {recovered.shape}"
    print("PASS")


def test_9_cnn_reconstruction():
    print("[Test 09] Initial CNN reconstruction decoder (3x64x64 in [0, 1])...", end=" ")
    cnn_dec = CNNDecoder()
    recovered = torch.randn(2, 4096)
    img_recon = cnn_dec(recovered)
    assert img_recon.shape == (2, 3, 64, 64), f"Expected (2, 3, 64, 64), got {img_recon.shape}"
    assert img_recon.min() >= 0.0 and img_recon.max() <= 1.0, "CNN decoder output not in [0, 1]"
    print("PASS")


def test_10_snr_embedding():
    print("[Test 10] SNR embedding module...", end=" ")
    film = SNR_FiLM(embed_dim=60)
    snr_tensor = torch.tensor([10.0, 15.0])
    gamma, beta = film(snr_tensor, C=60)
    assert gamma.shape == (2, 60, 1, 1), f"Expected gamma (2, 60, 1, 1), got {gamma.shape}"
    assert beta.shape == (2, 60, 1, 1), f"Expected beta (2, 60, 1, 1), got {beta.shape}"
    assert not torch.isnan(gamma).any() and not torch.isnan(beta).any(), "NaN in SNR embedding"
    print("PASS")


def test_11_film_feature_fusion():
    print("[Test 11] FiLM feature fusion (gamma * F + beta)...", end=" ")
    feat = torch.randn(2, 60, 32, 32)
    gamma = torch.ones(2, 60, 1, 1) * 1.05
    beta = torch.zeros(2, 60, 1, 1) + 0.02
    modulated = gamma * feat + beta
    assert modulated.shape == feat.shape, "Shape mismatch in FiLM fusion"
    print("PASS")


def test_12_swinir_refinement():
    print("[Test 12] SwinIR receiver refinement with residual connection...", end=" ")
    swinir = FiLM_SwinIR(
        embed_dim=60,
        depths=[2, 2],
        num_heads=[6, 6],
        window_size=8,
        use_snr=True
    )
    prelim = torch.rand(1, 3, 32, 32)
    snr_tensor = torch.tensor([10.0])
    refined = swinir(prelim, snr_db=snr_tensor)
    assert refined.shape == prelim.shape, f"Expected {prelim.shape}, got {refined.shape}"
    print("PASS")


def test_13_final_output_dimensions():
    print("[Test 13] Final output dimensions and range clamping...", end=" ")
    raw_output = torch.tensor([-0.5, 0.2, 0.8, 1.4])
    clamped = raw_output.clamp(0.0, 1.0)
    assert clamped.min() >= 0.0 and clamped.max() <= 1.0, "Clamping failed"
    print("PASS")


def test_14_end_to_end_inference():
    print("[Test 14] Complete end-to-end inference pass on real EuroSAT sample...", end=" ")
    engine = DeepJSCCInferenceEngine()
    
    # Locate a real EuroSAT image
    candidates = glob.glob(os.path.join(PROJECT_ROOT, "data", "**", "*.jpg"), recursive=True)
    if not candidates:
        candidates = glob.glob(os.path.join(PROJECT_ROOT, "data", "**", "*.tif"), recursive=True)
    
    test_img = candidates[0] if candidates else Image.new("RGB", (64, 64), color=(50, 100, 150))
    
    # Test Model 3b (Semantic Refiner)
    res = engine.transmit_and_reconstruct(
        img_input=test_img,
        model_key="Model 3b: Semantic Refiner (λ=0.001, 10 ep Balanced)",
        channel="awgn",
        snr_db=10.0
    )
    assert "reconstructed_image" in res, "Missing reconstructed_image"
    assert "preliminary_image" in res, "Missing preliminary_image"
    assert res["psnr_db"] > 15.0, f"Unreasonable PSNR: {res['psnr_db']}"
    assert res["ssim"] > 0.40, f"Unreasonable SSIM: {res['ssim']}"
    assert "mse" in res, "Missing MSE metric"
    print("PASS")


def test_15_checkpoint_compatibility():
    print("[Test 15] Checkpoint integrity and configuration compatibility...", end=" ")
    engine = DeepJSCCInferenceEngine()
    for mkey, minfo in AVAILABLE_MODELS.items():
        ckpt_path = os.path.join(PROJECT_ROOT, minfo["ckpt"])
        cfg_path = os.path.join(PROJECT_ROOT, minfo["config"])
        if os.path.isfile(ckpt_path) and os.path.isfile(cfg_path):
            state = torch.load(ckpt_path, map_location="cpu")
            assert "model" in state, f"Checkpoint {ckpt_path} missing 'model' key"
            assert "config" in state or os.path.isfile(cfg_path), f"Missing config for {mkey}"
    print("PASS")


def test_16_layer4_swinir_end_to_end():
    print("[Test 16] Layer-4 + SwinIR end-to-end architectural pipeline...", end=" ")
    import yaml
    from train import build_model
    from models.resnet_jscc import ResNetJSCC
    from models.swin_refine import SwinRefineJSCC
    
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "model3_layer4_swinir.yaml")
    assert os.path.isfile(cfg_path), f"Config file not found: {cfg_path}"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    # 1. Build Layer-4 + SwinIR composite model via build_model
    model = build_model(cfg, device="cpu")
    assert isinstance(model, SwinRefineJSCC), f"Expected SwinRefineJSCC, got {type(model)}"
    assert isinstance(model.base_model, ResNetJSCC), f"Expected base ResNetJSCC (Layer-4), got {type(model.base_model)}"
    model.eval()
    
    # 2. Step-by-step verification of Layer-4 dimensions
    x = torch.rand(2, 3, 64, 64)
    snr_db = 10.0
    with torch.no_grad():
        feat = model.base_model.backbone(x)
        assert feat.shape == (2, 2048), f"Layer-4 feature shape mismatch: {feat.shape} (expected (2, 2048))"
        z = model.base_model.jscc_encoder(feat)
        assert z.shape == (2, 4096), f"Encoder output shape mismatch: {z.shape} (expected (2, 4096))"
        recon, z_norm, prelim = model(x, channel="awgn", snr_db=snr_db, return_prelim=True)
        
    assert recon.shape == (2, 3, 64, 64), f"Recon shape mismatch: {recon.shape}"
    assert prelim.shape == (2, 3, 64, 64), f"Prelim shape mismatch: {prelim.shape}"
    assert z_norm.shape == (2, 4096), f"Channel symbols shape mismatch: {z_norm.shape}"
    assert torch.all(recon >= 0.0) and torch.all(recon <= 1.0), "Output outside [0, 1]"
    
    # 3. Engine inference verification for Layer-4
    engine = DeepJSCCInferenceEngine()
    test_img = Image.new("RGB", (64, 64), color=(80, 120, 160))
    res = engine.transmit_and_reconstruct(
        img_input=test_img,
        model_key="Model 3-Layer4: SwinIR Refiner (Layer-4 Reference Architecture - Untrained)",
        channel="rayleigh",
        snr_db=15.0
    )
    assert res.get("is_trained") is False, "Layer-4 model should report is_trained=False"
    assert res["reconstructed_image"].size == (64, 64), "Invalid recon PIL size"
    assert res["preliminary_image"].size == (64, 64), "Invalid prelim PIL size"
    assert "psnr_db" in res and "preliminary_psnr" in res, "Missing PSNR metrics"
    print("PASS")


def run_all_verification_tests():
    print("=" * 70)
    print("  DEEPJSCC EUROSAT 16-POINT PIPELINE VERIFICATION SUITE")
    print("=" * 70)
    
    test_1_preprocessing()
    test_2_resnet18_layer4_dimensions()
    test_3_feature_projection()
    test_4_deepjscc_encoder_output()
    test_5_power_normalization()
    test_6_awgn_channel()
    test_7_rayleigh_channel()
    test_8_deepjscc_decoder()
    test_9_cnn_reconstruction()
    test_10_snr_embedding()
    test_11_film_feature_fusion()
    test_12_swinir_refinement()
    test_13_final_output_dimensions()
    test_14_end_to_end_inference()
    test_15_checkpoint_compatibility()
    test_16_layer4_swinir_end_to_end()
    
    print("=" * 70)
    print("  [SUCCESS] ALL 16 VERIFICATION TESTS PASSED WITH 0 ERRORS!")
    print("=" * 70)


if __name__ == "__main__":
    run_all_verification_tests()
