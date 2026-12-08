"""
app.py
------
Interactive Streamlit Web Application for DeepJSCC EuroSAT Remote Sensing Transmission.

Features:
  1. Live Image Transmission & Reconstruction across 9 model architectures.
  2. Wireless channel simulation: AWGN & Rayleigh Block Fading (0 - 20 dB SNR).
  3. Dual semantic evaluation: ResNet-18 (Seen) & MobileNet-V2 (Secondary Independent Evaluator).
  4. Error heatmap and visual fidelity inspection (PSNR, SSIM, Latency).
  5. Master Research Benchmarks, SNR sweeps, and Stage 4 Ablation insights.
"""

import os
import sys
import glob
import time
import math
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import streamlit as st

# Configure project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.inference import DeepJSCCInferenceEngine, AVAILABLE_MODELS, EUROSAT_CLASSES

# Set page config
st.set_page_config(
    page_title="DeepJSCC EuroSAT Transmission Suite",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize engine
@st.cache_resource
def get_engine():
    """Initializes and caches the DeepJSCC inference engine."""
    return DeepJSCCInferenceEngine()

engine = get_engine()

# --- SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/satellite-sending-signal.png", width=64)
    st.markdown("### 🎨 **Visual Theme**")
    theme_mode = st.radio(
        "Interface Mode:",
        ["🌙 Dark Mode", "☀️ Light Mode"],
        index=0,
        horizontal=True,
        help="Switch between Dark Mode and Light Mode."
    )
    is_dark = "Dark" in theme_mode

    st.markdown("---")
    st.markdown("### **Transmission Parameters**")
    
    # 1. Model Selector
    model_options = list(AVAILABLE_MODELS.keys())
    default_idx = 4 # Model 3b Pareto (lam=0.0003)
    
    def format_model_choice(k):
        if "lam=0.0003" in k:
            return "Model 3b: Semantic Refiner (λ=0.0003) ⭐ [Pareto]"
        elif "10 ep Balanced" in k:
            return "Model 3b: Semantic Refiner (λ=0.001, 10 ep)"
        elif "lam=0.001" in k:
            return "Model 3b: Semantic Refiner (λ=0.001, 6 ep)"
        elif "Model 4:" in k:
            return "Model 4: Full SwinJSCC [Collapsed]"
        elif "Model 4-NoShift" in k:
            return "Model 4-NoShift: SwinJSCC (NoShift)"
        elif "Model 4-Conv" in k:
            return "Model 4-Conv: ConvJSCC Baseline"
        elif "Layer-4" in k:
            return "Model 3-Layer4: ResNet Layer-4 Demo"
        return k

    selected_model_key = st.selectbox(
        "🧠 JSCC Architecture",
        model_options,
        index=default_idx,
        format_func=format_model_choice,
        help="Select among the benchmarked deep joint source-channel coding architectures."
    )
    
    # Model description
    info = AVAILABLE_MODELS[selected_model_key]
    st.caption(f"ℹ️ *{info['description']}*")
    
    st.markdown("---")

# Dynamic CSS injection based on selected theme
if is_dark:
    st.markdown("""
    <style>
        .stApp {
            background-color: #0E131F !important;
            color: #E2E8F0 !important;
        }
        [data-testid="stSidebar"] {
            min-width: 380px !important;
            background-color: #171E2E !important;
            border-right: 1px solid #2D3748 !important;
        }
        .main-title {
            font-size: 2.2rem;
            font-weight: 800;
            color: #60A5FA !important;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 1.05rem;
            color: #94A3B8 !important;
            margin-bottom: 1.5rem;
        }
        .metric-card {
            background-color: #1E293B !important;
            border-radius: 8px;
            padding: 12px;
            border-left: 4px solid #3B82F6 !important;
            box-shadow: 0 2px 4px rgba(0,0,0,0.3) !important;
            color: #F8FAFC !important;
        }
        .badge-match {
            background-color: #064E3B !important;
            color: #A7F3D0 !important;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85rem;
            border: 1px solid #059669;
        }
        .badge-fail {
            background-color: #7F1D1D !important;
            color: #FECACA !important;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85rem;
            border: 1px solid #DC2626;
        }
        .stMarkdown, p, span, label {
            color: #E2E8F0;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #F8FAFC !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #334155;
            border-radius: 8px;
        }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
        .stApp {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }
        [data-testid="stSidebar"] {
            min-width: 380px !important;
            background-color: #F1F5F9 !important;
            border-right: 1px solid #CBD5E1 !important;
        }
        .main-title {
            font-size: 2.2rem;
            font-weight: 800;
            color: #1E3A8A !important;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 1.05rem;
            color: #475569 !important;
            margin-bottom: 1.5rem;
        }
        .metric-card {
            background-color: #FFFFFF !important;
            border-radius: 8px;
            padding: 12px;
            border-left: 4px solid #2563EB !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08) !important;
            color: #0F172A !important;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
        }
        .badge-match {
            background-color: #DEF7EC !important;
            color: #03543F !important;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85rem;
            border: 1px solid #A7F3D0;
        }
        .badge-fail {
            background-color: #FDE8E8 !important;
            color: #9B1C1C !important;
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85rem;
            border: 1px solid #FCA5A5;
        }
        .stMarkdown, p, span, label {
            color: #0F172A;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #0F172A !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 8px;
        }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data
def get_curated_samples():
    """Locates high-quality sample EuroSAT images across all 10 classes."""
    samples = {}
    base_dir = os.path.join(PROJECT_ROOT, "data", "eurosat", "2750")
    if not os.path.isdir(base_dir):
        base_dir = os.path.join(PROJECT_ROOT, "data")
    
    for cls in EUROSAT_CLASSES:
        cls_dir = os.path.join(base_dir, cls)
        if not os.path.isdir(cls_dir):
            matches = glob.glob(os.path.join(base_dir, f"*{cls}*"))
            if matches and os.path.isdir(matches[0]):
                cls_dir = matches[0]
        
        if os.path.isdir(cls_dir):
            cands = glob.glob(os.path.join(cls_dir, "*.jpg")) + glob.glob(os.path.join(cls_dir, "*.tif"))
            if cands:
                samples[cls] = sorted(cands)[0]
    
    # Fallback to demo sample satellite images if EuroSAT dataset folder is not present
    if not samples:
        sample_files = glob.glob(os.path.join(PROJECT_ROOT, "sample_satellite_*.jpg"))
        for s_path in sample_files:
            bname = os.path.basename(s_path).replace("sample_satellite_", "").replace(".jpg", "").capitalize()
            samples[bname] = s_path

    return samples


def make_diff_heatmap(orig: Image.Image, recon: Image.Image) -> Image.Image:
    """Generates an amplified error heat map."""
    arr_o = np.array(orig.convert("RGB"), dtype=np.float32) / 255.0
    arr_r = np.array(recon.convert("RGB"), dtype=np.float32) / 255.0
    diff = np.abs(arr_o - arr_r).mean(axis=-1)
    diff_amp = np.clip(diff * 4.0, 0.0, 1.0) # amplify by 4x
    colored = cm.inferno(diff_amp)[:, :, :3]
    return Image.fromarray((colored * 255.0).astype(np.uint8))


with st.sidebar:
    
    # 2. Wireless Channel
    channel_choice = st.radio(
        "📶 Wireless Channel Model",
        ["AWGN (Additive White Gaussian Noise)", "Rayleigh block fading (perfect CSI, MMSE)"],
        index=0,
        help="AWGN adds thermal noise. Rayleigh models block fading (one complex gain per image) with perfect CSI and MMSE equalization."
    )
    channel_type = "awgn" if "AWGN" in channel_choice else "rayleigh"
    
    # 3. Channel SNR Slider
    snr_db = st.slider(
        "⚡ Signal-to-Noise Ratio (SNR dB)",
        min_value=0.0,
        max_value=20.0,
        value=10.0,
        step=1.0,
        help="Lower SNR = harsher wireless interference; Higher SNR = clearer channel."
    )
    
    st.markdown("---")
    st.markdown("### **Bandwidth Constraints**")
    dev_str = str(engine.device).upper()
    st.markdown(f"""
    - **Source Real Values**: $12,288$ ($64 \\times 64 \\times 3$)
    - **Channel Uses**: $k_{{\\text{{real}}}} = 4,096$
    - **Bandwidth Ratio**: $\\rho_{{\\text{{real}}}} = 1/3$ ($\\rho_{{\\text{{comp}}}} = 1/6$)
    - **Power Constraint**: $\\mathbb{{E}}[|x|^2] = 1.0$
    - **Compute Device**: `{dev_str}`
    """)

# --- MAIN APP HEADER ---
st.markdown("<div class='main-title'>📡 DeepJSCC: Semantic Wireless Image Transmission</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Interactive Demonstration & Scientific Benchmark on EuroSAT Remote Sensing Imagery</div>", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🚀 Live Transmission",
    "🧠 Dual Semantic Intelligence",
    "📊 Research Benchmarks",
    "🔬 Ablation & Theory"
])

# ==============================================================================
# TAB 1: LIVE TRANSMISSION & RECONSTRUCTION
# ==============================================================================
with tab1:
    col_input, col_output = st.columns([1, 1.25], gap="large")
    
    with col_input:
        st.subheader("1. Input Image Selection")
        input_mode = st.radio(
            "Choose Input Source:",
            ["Curated EuroSAT Benchmark Samples", "Upload Custom Image"],
            horizontal=True
        )
        
        curated_samples = get_curated_samples()
        input_image = None
        sample_label = "Custom"
        
        if input_mode == "Curated EuroSAT Benchmark Samples":
            if curated_samples:
                selected_class = st.selectbox(
                    "EuroSAT Class Preset:",
                    list(curated_samples.keys()),
                    index=0
                )
                sample_path = curated_samples[selected_class]
                input_image = Image.open(sample_path).convert("RGB")
                sample_label = selected_class
            else:
                st.warning("Sample directory not found; defaulting to synthetic image.")
                input_image = Image.new("RGB", (64, 64), color=(70, 130, 180))
        else:
            uploaded_file = st.file_uploader("Upload Image (PNG, JPG, TIF)", type=["png", "jpg", "jpeg", "tif"])
            if uploaded_file is not None:
                input_image = Image.open(uploaded_file).convert("RGB")
            else:
                st.info("Upload an image or toggle preset samples above.")
                if curated_samples:
                    input_image = Image.open(list(curated_samples.values())[0]).convert("RGB")
                    sample_label = list(curated_samples.keys())[0]

        if input_image is not None:
            st.image(input_image, caption=f"Original Input ({sample_label}) - 64x64 RGB", width=220)
            
        transmit_btn = st.button("📡 Transmit Over Simulated Channel", type="primary", width="stretch")

    with col_output:
        st.subheader("2. Wireless Channel Output & Reconstruction")
        
        if input_image is not None:
            # Execute inference
            with st.spinner("Transmitting symbols over wireless channel..."):
                result = engine.transmit_and_reconstruct(
                    img_input=input_image,
                    model_key=selected_model_key,
                    channel=channel_type,
                    snr_db=snr_db
                )
                
            # Clear explanatory notes for research ablation or architectural reference models
            if "Model 4: Full SwinJSCC" in selected_model_key:
                st.info(
                    "🔬 **Scientific Research Finding (Collapsed Vision Transformer)**: Full SwinJSCC suffered output (mode) collapse "
                    "during training due to window attention masking on compact 64×64 patches. The network learned to predict the marginal dataset mean color field (~16 dB PSNR). "
                    "This validates the empirical limitation analyzed in Section VI-E of the paper. To see clear, high-fidelity transmissions, select **Model 3b** or **Model 1**."
                )
            elif not result.get("is_trained", True):
                if "Model 3a: SwinIR Refiner" in selected_model_key:
                    st.warning(
                        "📐 **Architectural Reference Pipeline (Untrained Weights)**: This model executes the complete Layer-4 reference architecture "
                        "(EuroSAT → ResNet-18 Layer-4 [512×2×2=2048] → DeepJSCC MLP [4096] → PowerNorm [P=1.0] → Channel → "
                        "DeepJSCC Dec → CNN Dec [3×64×64] → FiLM SNR Fusion → SwinIR Refiner → 64×64×3) to verify end-to-end tensor dimensions and module connectivity. "
                        "To see trained semantic reconstructions, select **Model 3b**."
                    )
                else:
                    st.warning(
                        "⚠️ **Untrained Weights Detected**: No checkpoint was found in `checkpoints/` for this model. "
                        "Executing pipeline with initialized weights. To run with pre-trained weights, place the corresponding `.pt` file in `checkpoints/`."
                    )

            recon_img = result["reconstructed_image"]
            orig_img = result["original_image"]
            diff_img = make_diff_heatmap(orig_img, recon_img)

            # Informative image captions
            if "Model 4: Full SwinJSCC" in selected_model_key:
                recon_caption = f"Reconstructed Output ({result['psnr_db']:.2f} dB - Collapsed Color Field)"
            elif not result.get("is_trained", True):
                recon_caption = f"Reconstructed Output ({result['psnr_db']:.2f} dB - Untrained Weights)"
            else:
                recon_caption = f"Reconstructed Output ({result['psnr_db']:.2f} dB)"
            
            # Display reconstructed vs original vs error map
            prelim_img = result.get("preliminary_image")
            if prelim_img is not None:
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.image(orig_img, caption="1. Original Input", width="stretch")
                with c2:
                    p_psnr = f" ({float(result['preliminary_psnr']):.2f} dB)" if result.get('preliminary_psnr') is not None else ""
                    p_tag = " (Untrained)" if not result.get("is_trained", True) else ""
                    st.image(prelim_img, caption=f"2. Preliminary CNN{p_psnr}{p_tag}", width="stretch")
                with c3:
                    ref_tag = " (Untrained)" if not result.get("is_trained", True) else ""
                    ref_name = "CNN Refiner (semantic)" if "Model 3b" in selected_model_key else "SwinIR Refined"
                    st.image(recon_img, caption=f"3. {ref_name} ({result['psnr_db']:.2f} dB){ref_tag}", width="stretch")
                with c4:
                    st.image(diff_img, caption="4. 4x Error Heatmap", width="stretch")
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.image(orig_img, caption="Original Input", width="stretch")
                with c2:
                    st.image(recon_img, caption=recon_caption, width="stretch")
                with c3:
                    st.image(diff_img, caption="4x Error Heatmap", width="stretch")
                
            # Key Fidelity Metrics
            st.markdown("---")
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.metric("PSNR (Peak SNR)", f"{result['psnr_db']:.2f} dB")
            with m2:
                st.metric("SSIM (Structural)", f"{result['ssim']:.4f}")
            with m3:
                mse_str = f"{result['mse']:.6f}" if 'mse' in result else "N/A"
                st.metric("MSE Distortion", mse_str)
            with m4:
                st.metric("Latency", f"{result['latency_ms']:.1f} ms")
            with m5:
                st.metric("Channel Uses", f"{result['channel_uses']}")

            st.caption("ℹ️ *Note: Per-image PSNR is higher than the pooled test PSNR in the tables (due to Jensen's inequality). Latency varies from run to run depending on host load.*")

# ==============================================================================
# TAB 2: DUAL SEMANTIC INTELLIGENCE
# ==============================================================================
with tab2:
    st.subheader("Dual Classifier Semantic Preservation Analysis")
    st.markdown("""
    To eliminate evaluator bias, downstream classification is evaluated simultaneously on **two separate pre-trained backbones**:
    - **Primary Classifier (ResNet-18)**: Trained on clean EuroSAT (95.85% test acc). *Seen during semantic-refinement training.*
    - **Secondary Classifier (MobileNet-V2)**: Independently trained on clean EuroSAT (96.93% test acc). *Secondary independent classifier evaluator, not used to train the semantic refiner.*
    """)
    
    if input_image is not None and 'result' in locals():
        r18_orig = result["original_resnet18"]
        r18_recon = result["reconstructed_resnet18"]
        mb_orig = result["original_mobilenet"]
        mb_recon = result["reconstructed_mobilenet"]
        
        col_r18, col_mb = st.columns(2, gap="large")
        
        with col_r18:
            st.markdown("#### 🔬 Primary Evaluator: ResNet-18")
            match_r18 = result["preserved_resnet18"]
            if match_r18:
                badge_r18 = "<div style='background-color:#065F46; color:#ECFDF5; border:1px solid #059669; padding:6px 12px; border-radius:6px; font-weight:700; font-size:13px; display:inline-block; margin-bottom:8px;'>✅ SEMANTIC PRESERVED (Class Match)</div>"
                desc_r18 = f"<div style='color:{'#34D399' if is_dark else '#059669'}; font-size:12px; margin-bottom:10px;'>Classifier correctly recognized the reconstructed image as <b>{r18_orig['class_name']}</b>!</div>"
            else:
                badge_r18 = "<div style='background-color:#7F1D1D; color:#FEF2F2; border:1px solid #DC2626; padding:6px 12px; border-radius:6px; font-weight:700; font-size:13px; display:inline-block; margin-bottom:8px;'>⚠️ SEMANTIC MISMATCH (Noise Flipped Decision)</div>"
                desc_r18 = f"<div style='color:{'#F87171' if is_dark else '#DC2626'}; font-size:12px; margin-bottom:10px;'>Prediction changed from <b>{r18_orig['class_name']}</b> to <b>{r18_recon['class_name']}</b>. Seen classifier decision changed; compare with the unseen classifier.</div>"
            
            st.markdown(badge_r18, unsafe_allow_html=True)
            st.markdown(desc_r18, unsafe_allow_html=True)
            
            st.write(f"**Original Class**: `{r18_orig['class_name']}` ({r18_orig['confidence']*100:.1f}%)")
            st.write(f"**Reconstructed Class**: `{r18_recon['class_name']}` ({r18_recon['confidence']*100:.1f}%)")
            
            # Bar chart of top 3 predictions
            if "top3" in r18_recon:
                top_df = pd.DataFrame(r18_recon["top3"], columns=["Class", "Confidence"]).set_index("Class")
                st.bar_chart(top_df)
                
        with col_mb:
            st.markdown("#### 📱 Secondary Independent Evaluator: MobileNet-V2")
            match_mb = result["preserved_mobilenet"]
            if match_mb:
                badge_mb = "<div style='background-color:#065F46; color:#ECFDF5; border:1px solid #059669; padding:6px 12px; border-radius:6px; font-weight:700; font-size:13px; display:inline-block; margin-bottom:8px;'>✅ SEMANTIC PRESERVED (Class Match)</div>"
                desc_mb = f"<div style='color:{'#34D399' if is_dark else '#059669'}; font-size:12px; margin-bottom:10px;'>Independent MobileNet-V2 verified class preservation as <b>{mb_orig['class_name']}</b>!</div>"
            else:
                badge_mb = "<div style='background-color:#7F1D1D; color:#FEF2F2; border:1px solid #DC2626; padding:6px 12px; border-radius:6px; font-weight:700; font-size:13px; display:inline-block; margin-bottom:8px;'>⚠️ SEMANTIC MISMATCH (Noise Flipped Decision)</div>"
                desc_mb = f"<div style='color:{'#F87171' if is_dark else '#DC2626'}; font-size:12px; margin-bottom:10px;'>Prediction changed from <b>{mb_orig['class_name']}</b> to <b>{mb_recon['class_name']}</b>. Unseen classifier decision changed; compare with the seen classifier.</div>"
            
            st.markdown(badge_mb, unsafe_allow_html=True)
            st.markdown(desc_mb, unsafe_allow_html=True)
            
            st.write(f"**Original Class**: `{mb_orig['class_name']}` ({mb_orig['confidence']*100:.1f}%)")
            st.write(f"**Reconstructed Class**: `{mb_recon['class_name']}` ({mb_recon['confidence']*100:.1f}%)")
            
            if "top3" in mb_recon:
                top_df2 = pd.DataFrame(mb_recon["top3"], columns=["Class", "Confidence"]).set_index("Class")
                st.bar_chart(top_df2)

# ==============================================================================
# TAB 3: RESEARCH BENCHMARKS & SNR SWEEPS
# ==============================================================================
with tab3:
    st.subheader("Master Benchmark Summary Table (SNR = 10 dB, N = 2,700 Test Images)")
    
    # Load master CSV (v2 includes latest balanced 10-epoch evaluation)
    master_csv_path = os.path.join(PROJECT_ROOT, "results", "final", "master_summary_v2.csv")
    if not os.path.isfile(master_csv_path):
        master_csv_path = os.path.join(PROJECT_ROOT, "results", "final", "master_summary_10dB.csv")

    if os.path.isfile(master_csv_path):
        master_df = pd.read_csv(master_csv_path)
        
        chan_view = st.radio("Channel Condition:", ["AWGN Channel @ 10 dB", "Rayleigh Channel @ 10 dB"], horizontal=True)
        
        param_map = {
            "Model 1 Fair (PlainDeepJSCC)": "0.78M",
            "Model 2d (ResNetJSCC 30ep)": "4.35M",
            "Model 2d Long (ResNetJSCC 60ep)": "4.35M",
            "Model 3 (SwinIR Refiner)": "5.02M",
            "Model 3b (Semantic lam=0.0003 S42)": "5.02M",
            "Model 3b (Semantic lam=0.0003 S43)": "5.02M",
            "Model 3b (Semantic lam=0.0003 S44)": "5.02M",
            "Model 3b (Semantic lam=0.001)": "5.02M",
            "Model 3b (Semantic lam=0.001, 10 ep Balanced)": "5.02M",
            "Model 3b (Semantic lam=0.003)": "5.02M",
            "Model 4 (Full SwinJSCC)": "2.66M",
            "Ablation C (SwinJSCC-NoShift)": "2.66M",
            "Ablation A (ConvJSCC Baseline)": "2.59M"
        }
        
        if "AWGN" in chan_view:
            display_cols = ["Model", "AWGN_PSNR", "AWGN_SSIM", "AWGN_ResNet18", "AWGN_MobileNet"]
            df_view = master_df[display_cols].copy()
            df_view.insert(1, "Total Params", df_view["Model"].map(param_map).fillna("N/A"))
            df_view.columns = ["Model Architecture", "Total Params", "PSNR (dB)", "SSIM", "ResNet-18 (%)", "MobileNet-V2 (%)"]
        else:
            display_cols = ["Model", "Rayleigh_PSNR", "Rayleigh_SSIM", "Rayleigh_ResNet18", "Rayleigh_MobileNet"]
            df_view = master_df[display_cols].copy()
            df_view.insert(1, "Total Params", df_view["Model"].map(param_map).fillna("N/A"))
            df_view.columns = ["Model Architecture", "Total Params", "PSNR (dB)", "SSIM", "ResNet-18 (%)", "MobileNet-V2 (%)"]

        model_rename = {
            "Model 3b (Semantic lam=0.001)": "Model 3b (Semantic λ=0.001, 6 ep)",
            "Model 3b (Semantic lam=0.001, 10 ep Balanced)": "Model 3b (Semantic λ=0.001, 10 ep)",
            "Model 3b (Semantic lam=0.0003 S42)": "Model 3b (Semantic λ=0.0003, Seed 42)",
            "Model 3b (Semantic lam=0.0003 S43)": "Model 3b (Semantic λ=0.0003, Seed 43)",
            "Model 3b (Semantic lam=0.0003 S44)": "Model 3b (Semantic λ=0.0003, Seed 44)",
            "Model 3b (Semantic lam=0.003)": "Model 3b (Semantic λ=0.003)",
        }
        df_view["Model Architecture"] = df_view["Model Architecture"].replace(model_rename)

        # Ensure numeric types
        numeric_cols = ["PSNR (dB)", "SSIM", "ResNet-18 (%)", "MobileNet-V2 (%)"]
        for col in numeric_cols:
            df_view[col] = pd.to_numeric(df_view[col], errors="coerce")

        max_indices = {col: df_view[col].idxmax() for col in numeric_cols}

        # Build clean, deterministic, high-contrast HTML table to prevent Glide Data Grid dark-mode contrast bugs
        bg_main = "#0F172A" if is_dark else "#FFFFFF"
        bg_alt = "#172033" if is_dark else "#F8FAFC"
        border_col = "#334155" if is_dark else "#CBD5E1"
        text_col = "#E2E8F0" if is_dark else "#0F172A"
        th_bg = "#1E293B" if is_dark else "#F1F5F9"
        th_col = "#F8FAFC" if is_dark else "#0F172A"
        
        # High-contrast highlight styling:
        # Dark mode: Deep forest emerald (#047857) with bold pure white text (#FFFFFF)
        # Light mode: Soft mint (#D1FAE5) with bold pine green text (#064E3B)
        hl_bg = "#047857" if is_dark else "#D1FAE5"
        hl_col = "#FFFFFF" if is_dark else "#064E3B"
        hl_border = "#10B981" if is_dark else "#059669"

        table_rows = []
        for r_idx, row in df_view.iterrows():
            r_bg = bg_alt if r_idx % 2 == 1 else bg_main
            row_html = f"<tr style='background-color:{r_bg}; color:{text_col}; border-bottom:1px solid {border_col};'>"
            row_html += f"<td style='padding:9px 14px; text-align:left; font-weight:600;'>{row['Model Architecture']}</td>"
            param_col_style = f"color:{'#94A3B8' if is_dark else '#64748B'};"
            row_html += f"<td style='padding:9px 14px; text-align:center; {param_col_style}'>{row['Total Params']}</td>"

            for col in numeric_cols:
                val = row[col]
                if pd.isna(val):
                    val_str = "N/A"
                elif "SSIM" in col:
                    val_str = f"{val:.4f}"
                elif "%" in col:
                    val_str = f"{val:.2f}%"
                else:
                    val_str = f"{val:.2f}"

                is_max = (max_indices.get(col) == r_idx)
                if is_max:
                    cell_str = f"<span style='background-color:{hl_bg}; color:{hl_col} !important; font-weight:700; border:1.5px solid {hl_border}; border-radius:4px; padding:3px 8px; display:inline-block;'>{val_str}</span>"
                else:
                    cell_str = val_str

                row_html += f"<td style='padding:9px 14px; text-align:center;'>{cell_str}</td>"
            row_html += "</tr>"
            table_rows.append(row_html)

        full_table_html = f"""
        <div style="overflow-x:auto; border:1px solid {border_col}; border-radius:8px; margin:10px 0 16px 0; box-shadow:0 4px 6px -1px rgba(0,0,0,0.1);">
            <table style="width:100%; border-collapse:collapse; font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size:13px;">
                <thead>
                    <tr style="background-color:{th_bg}; color:{th_col}; border-bottom:2px solid {border_col}; text-align:center;">
                        <th style="padding:11px 14px; text-align:left;">Model Architecture</th>
                        <th style="padding:11px 14px;">Total Params</th>
                        <th style="padding:11px 14px;">PSNR (dB)</th>
                        <th style="padding:11px 14px;">SSIM</th>
                        <th style="padding:11px 14px;">ResNet-18 (%)</th>
                        <th style="padding:11px 14px;">MobileNet-V2 (%)</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(table_rows)}
                </tbody>
            </table>
        </div>
        <div style="font-size:12px; color:{'#94A3B8' if is_dark else '#64748B'}; margin-bottom:12px;">
            <span style="display:inline-block; width:12px; height:12px; background-color:{hl_bg}; border:1px solid {hl_border}; border-radius:3px; vertical-align:middle; margin-right:6px;"></span>
            <b>Green highlighted cells</b> indicate the best-performing model for each empirical metric across the 2,700 EuroSAT test images.
        </div>
        """
        st.markdown(full_table_html, unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("Publication-Quality SNR Sweep Plots (0 dB to 20 dB)")
    
    sweep_type = st.selectbox(
        "Select Performance Metric:",
        ["Reconstruction PSNR vs. SNR", "Structural Similarity (SSIM) vs. SNR", "ResNet-18 Semantic Accuracy vs. SNR", "MobileNet-V2 Secondary Classifier Accuracy vs. SNR"]
    )
    
    c_p1, c_p2 = st.columns(2)
    with c_p1:
        st.markdown("**AWGN Channel**")
        if "PSNR" in sweep_type:
            p_img = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_psnr_vs_snr_awgn.png")
        elif "SSIM" in sweep_type:
            p_img = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_ssim_vs_snr_awgn.png")
        elif "ResNet" in sweep_type:
            p_img = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_acc_resnet18_awgn.png")
        else:
            p_img = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_acc_mobilenet_awgn.png")
        if os.path.isfile(p_img):
            st.image(p_img, width="stretch")
            
    with c_p2:
        st.markdown("**Rayleigh Block Fading Channel**")
        if "PSNR" in sweep_type:
            p_img2 = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_psnr_vs_snr_rayleigh.png")
        elif "SSIM" in sweep_type:
            p_img2 = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_ssim_vs_snr_rayleigh.png")
        elif "ResNet" in sweep_type:
            p_img2 = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_acc_resnet18_rayleigh.png")
        else:
            p_img2 = os.path.join(PROJECT_ROOT, "results", "final", "plots", "final_acc_mobilenet_rayleigh.png")
        if os.path.isfile(p_img2):
            st.image(p_img2, width="stretch")

# ==============================================================================
# TAB 4: ABLATION & SCIENTIFIC INSIGHTS
# ==============================================================================
with tab4:
    st.subheader("Stage 4 Vision Transformer Ablation Audit")
    
    st.markdown(r"""
    ### Why did Full SwinJSCC experience output (mode) collapse on EuroSAT?
    1. **Empirical Fact**: In EuroSAT test set ($N=2,700$), exactly 275 images belong to class 9 (`SeaLake`, $275/2700 = 10.1852\% \approx 10.19\%$). Both classifiers predicted `SeaLake` on 100% of samples because the decoder output collapsed to a constant, input-independent color field ($16.13\text{ dB}$).
    2. **Hypothesis: cyclic-shift masking**: Cyclic-shift window masking on small token grids (Stage 1: $16 \times 16$ tokens, $M=8, S=4$; Stage 3: $4 \times 4$ tokens, $M=4, S=2$) under channel noise may impede optimization from random initialization.
    3. **Ablation C (NoShift)**: Removing shifted windows restored convergence immediately under identical settings, boosting PSNR to **$27.06\text{ dB}$** ($+10.93\text{ dB}$) and ResNet accuracy to **$34.81\%$**.
    4. **Convolutional Superiority**: Parameter-matched `ConvJSCC` achieved **$27.66\text{ dB}$** and **$39.33\%$** accuracy with 2.6× lower GPU latency, demonstrating that standard 2D convolutions provide crucial translation-invariant inductive biases for compact satellite imagery.
    """)
    
    ablation_plot = os.path.join(PROJECT_ROOT, "results", "final", "plots", "ablation_stage4_comparison.png")
    if os.path.isfile(ablation_plot):
        st.image(ablation_plot, caption="Stage 4 JSCC Architecture Comparison (AWGN 10 dB)", width=700)
        
    st.markdown("---")
    st.subheader("Semantic Guidance Trade-off Curve (λ Sweep)")
    pareto_plot = os.path.join(PROJECT_ROOT, "results", "final", "semantic_analysis", "pareto_tradeoff.png")
    if os.path.isfile(pareto_plot):
        st.image(pareto_plot, caption="Fidelity vs. Semantic Accuracy Pareto Tradeoff", width=700)
        
    st.markdown(r"""
    - **$\lambda = 0.0003$ (Preferred Trade-off under Evaluated Conditions)**: Yields $+49.5\text{ pp}$ classification gain ($74.11\%$) with only $0.05\text{ dB}$ PSNR drop compared to the 30-epoch ResNet base ($25.44\text{ dB}$), and maintains strong performance on the secondary independent MobileNet-V2 classifier ($47.11\%$).
    - **$\lambda = 0.003$ (Classifier Over-Optimization)**: Further pushes seen ResNet-18 accuracy ($75.96\%$), but degrades secondary MobileNet-V2 performance down to $39.96\%$ and reduces PSNR to $25.08\text{ dB}$.
    """)
