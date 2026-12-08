import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig_dir = 'results/final/plots'
os.makedirs(fig_dir, exist_ok=True)

PLOT_MODELS = [
    ('Model 1 Fair (PlainDeepJSCC)', 'results/model1_fair/test_metrics.csv', '#1f77b4', 'o', '-'),
    ('Model 2d Long (ResNetJSCC)', 'results/model2d_long/test_metrics.csv', '#7f7f7f', 's', '--'),
    ('Model 3b (Semantic lam=0.0003)', 'results/model3b_lam0.0003/test_metrics.csv', '#2ca02c', '^', '-'),
    ('Model 4 (Full SwinJSCC)', 'results/model4/test_metrics.csv', '#d62728', 'x', ':'),
    ('Ablation C (SwinJSCC-NoShift)', 'results/model4_noshift/test_metrics.csv', '#9467bd', 'D', '-.'),
    ('Ablation A (ConvJSCC Baseline)', 'results/model4_conv/test_metrics.csv', '#ff7f0e', 'v', '-'),
]

# 1. PSNR, SSIM, Acc plots across SNRs
for ch in ['awgn', 'rayleigh']:
    ch_title = 'AWGN Channel' if ch == 'awgn' else 'Rayleigh Block Fading Channel'
    
    # --- PSNR ---
    plt.figure(figsize=(8, 5))
    for name, path, color, marker, ls in PLOT_MODELS:
        if os.path.exists(path):
            df = pd.read_csv(path)
            sub = df[df['channel'] == ch].sort_values('snr_db')
            plt.plot(sub['snr_db'], sub['psnr'], label=name, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=7)
    plt.xlabel('Channel SNR (dB)', fontsize=12, fontweight='bold')
    plt.ylabel('PSNR (dB)', fontsize=12, fontweight='bold')
    plt.title(f'Reconstruction Quality (PSNR) vs SNR -- {ch_title}', fontsize=13, fontweight='bold')
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/final_psnr_vs_snr_{ch}.png', dpi=300)
    plt.close()

    # --- SSIM ---
    plt.figure(figsize=(8, 5))
    for name, path, color, marker, ls in PLOT_MODELS:
        if os.path.exists(path):
            df = pd.read_csv(path)
            sub = df[df['channel'] == ch].sort_values('snr_db')
            plt.plot(sub['snr_db'], sub['ssim'], label=name, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=7)
    plt.xlabel('Channel SNR (dB)', fontsize=12, fontweight='bold')
    plt.ylabel('SSIM', fontsize=12, fontweight='bold')
    plt.title(f'Structural Similarity (SSIM) vs SNR -- {ch_title}', fontsize=13, fontweight='bold')
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/final_ssim_vs_snr_{ch}.png', dpi=300)
    plt.close()

    # --- Accuracy ResNet-18 ---
    plt.figure(figsize=(8, 5))
    for name, path, color, marker, ls in PLOT_MODELS:
        if os.path.exists(path):
            df = pd.read_csv(path)
            sub = df[df['channel'] == ch].sort_values('snr_db')
            plt.plot(sub['snr_db'], sub['accuracy'] * 100, label=name, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=7)
    plt.xlabel('Channel SNR (dB)', fontsize=12, fontweight='bold')
    plt.ylabel('ResNet-18 Top-1 Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title(f'Semantic Classification (ResNet-18) vs SNR -- {ch_title}', fontsize=13, fontweight='bold')
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/final_acc_resnet18_{ch}.png', dpi=300)
    plt.close()

    # --- Accuracy MobileNet-V2 ---
    plt.figure(figsize=(8, 5))
    for name, path, color, marker, ls in PLOT_MODELS:
        if os.path.exists(path):
            df = pd.read_csv(path)
            sub = df[df['channel'] == ch].sort_values('snr_db')
            plt.plot(sub['snr_db'], sub['accuracy_clf2'] * 100, label=name, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=7)
    plt.xlabel('Channel SNR (dB)', fontsize=12, fontweight='bold')
    plt.ylabel('MobileNet-V2 Zero-Shot Transfer Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title(f'Unseen Transfer (MobileNet-V2) vs SNR -- {ch_title}', fontsize=13, fontweight='bold')
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/final_acc_mobilenet_{ch}.png', dpi=300)
    plt.close()

# 2. Stage 4 Ablation Bar Chart (Full Swin vs NoShift vs ConvJSCC)
ablation_names = ['Full SwinJSCC\n(SW-MSA)', 'SwinJSCC-NoShift\n(W-MSA Only)', 'ConvJSCC\n(Pure ResConv)']
psnr_10 = [16.13, 27.06, 27.66]
res_10  = [10.19, 34.81, 39.33]
mob_10  = [10.19, 19.70, 20.78]

x = np.arange(len(ablation_names))
width = 0.24

fig, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=300)

rects1 = ax1.bar(x - width, psnr_10, width, label='PSNR (dB)', color='#1f77b4', edgecolor='#0F172A')
rects2 = ax1.bar(x, res_10, width, label='ResNet-18 Acc (%)', color='#2ca02c', edgecolor='#0F172A')
rects3 = ax1.bar(x + width, mob_10, width, label='MobileNet-V2 Acc (%)', color='#ff7f0e', edgecolor='#0F172A')

ax1.set_ylabel('Metric Value', fontsize=11, fontweight='bold')
ax1.set_title('Stage 4 Architecture Ablation Study (AWGN @ 10 dB, k=4,096 reals)', fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(ablation_names, fontsize=10, fontweight='bold')
ax1.set_ylim(0, 46)
ax1.legend(frameon=True, fontsize=9.5, loc='upper left')

for rect in rects1:
    h = rect.get_height()
    ax1.annotate(f'{h:.1f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
for rect in rects2:
    h = rect.get_height()
    ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
for rect in rects3:
    h = rect.get_height()
    ax1.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{fig_dir}/ablation_stage4_comparison.png', dpi=300)
plt.close()

print(f"All final comparison figures saved to: {fig_dir}")

