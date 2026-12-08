"""
generate_clean_pareto_plot.py
-----------------------------
Generates a crisp, publication-grade Pareto Trade-off plot with zero text overlap,
smart leader arrows, callout boxes, and clear dual-classifier representation.
Compares Model 3b (lambda=0.0003) against the 30-epoch Model 2d Base (25.44 dB, 0.05 dB drop).
"""

import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(PROJECT_ROOT, "results", "final", "semantic_analysis", "pareto_tradeoff.png")

def generate_pareto():
    fig, ax = plt.subplots(figsize=(10.5, 7.0), dpi=300)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.92, bottom=0.10)
    
    # Grid & styling
    ax.set_facecolor("#FAFAFA")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6, color="#CBD5E1")
    ax.set_axisbelow(True)

    # Models to plot
    # Comparing against 30-epoch Model 2d (25.44 dB)
    models = [
        {
            "name": "Model 3b (λ=0.003)",
            "psnr": 25.08,
            "r18": 75.96,
            "mob": 39.96,
            "color": "#DC2626", # Vibrant Red
            "callout_xy": (-145, 25),
            "label_text": "Model 3b (λ=0.003)\nR-18: 76.0% | Mob: 40.0%\n(High R-18, Transfer Drops)"
        },
        {
            "name": "Model 3b (λ=0.0003, Seed 42)",
            "psnr": 25.39,
            "r18": 74.11,
            "mob": 47.11,
            "color": "#059669", # Emerald Green (Pareto Sweet Spot)
            "callout_xy": (35, 15),
            "label_text": "Model 3b (λ=3×10⁻⁴) ★\nR-18: 74.1% | Mob: 47.1%\n(Pareto Sweet Spot: −0.05 dB)"
        },
        {
            "name": "Model 3b (λ=0.001, 10ep)",
            "psnr": 25.28,
            "r18": 74.48,
            "mob": 50.15,
            "color": "#D97706", # Amber Gold
            "callout_xy": (-145, -35),
            "label_text": "Model 3b (λ=0.001, 10ep) ★\nR-18: 74.5% | Mob: 50.2%\n(Peak MobileNet Transfer)"
        },
        {
            "name": "Model 1 Fair (PlainDeepJSCC)",
            "psnr": 31.07,
            "r18": 66.37,
            "mob": 42.04,
            "color": "#7C3AED", # Purple
            "callout_xy": (-155, 10),
            "label_text": "Model 1 Fair (PlainDeepJSCC)\nPSNR: 31.07 dB | R-18: 66.4%\n(High Pixel Fidelity)"
        },
        {
            "name": "Model 2d Base (30ep)",
            "psnr": 25.44,
            "r18": 24.59,
            "mob": 16.59,
            "color": "#475569", # Slate Gray
            "callout_xy": (35, -5),
            "label_text": "Model 2d Base (30ep)\nR-18: 24.6% | Mob: 16.6%\n(Pure MSE Saturation, 25.44 dB)"
        }
    ]

    # Draw connection lines between ResNet-18 and MobileNet-V2 for each model
    for m in models:
        ax.plot([m["psnr"], m["psnr"]], [m["mob"], m["r18"]],
                color=m["color"], linestyle=":", linewidth=1.5, alpha=0.6, zorder=2)

    # Plot points
    for m in models:
        # ResNet-18 (Seen Primary Evaluator)
        ax.scatter(m["psnr"], m["r18"], color=m["color"], s=140, marker="o",
                   edgecolors="#0F172A", linewidth=1.0, zorder=5)
        # MobileNet-V2 (Unseen Secondary Evaluator)
        ax.scatter(m["psnr"], m["mob"], color=m["color"], s=140, marker="^",
                   edgecolors="#0F172A", linewidth=1.0, zorder=5)

        # Callout annotation with arrow
        ax.annotate(
            m["label_text"],
            xy=(m["psnr"], m["r18"]),
            xytext=m["callout_xy"],
            textcoords="offset points",
            fontsize=8.5,
            fontweight="medium",
            color="#0F172A",
            bbox=dict(
                boxstyle="round,pad=0.35",
                fc="white",
                ec=m["color"],
                lw=1.2,
                alpha=0.95
            ),
            arrowprops=dict(
                arrowstyle="->",
                connectionstyle="arc3,rad=0.08",
                color=m["color"],
                lw=1.2
            ),
            zorder=6
        )

    # Shaded Pareto Frontier Region
    ax.axvspan(25.0, 25.45, ymin=0.62, ymax=0.96, color="#ECFDF5", alpha=0.45, zorder=1)
    ax.text(25.24, 82.0, "Optimal Semantic Region (PSNR ≥ 25 dB)",
            fontsize=9.0, color="#047857", fontweight="bold", ha="center",
            bbox=dict(boxstyle="square,pad=0.25", fc="#D1FAE5", ec="#059669", lw=0.8, alpha=0.9))

    # Axis ranges and labels
    ax.set_xlim(24.5, 31.8)
    ax.set_ylim(10.0, 88.0)
    ax.set_xlabel("Reconstruction PSNR (dB) @ 10 dB AWGN Channel", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Downstream Classification Accuracy (%)", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_title("Pareto Trade-Off: Reconstruction Fidelity vs. Downstream Semantic Accuracy",
                 fontsize=13, fontweight="bold", pad=12, color="#0F172A")

    # Legend for symbols
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Seen Primary Evaluator (ResNet-18, 95.85% Clean)',
               markerfacecolor='#1E293B', markeredgecolor='black', markersize=9),
        Line2D([0], [0], marker='^', color='w', label='Unseen Independent Evaluator (MobileNet-V2, 96.93% Clean)',
               markerfacecolor='#1E293B', markeredgecolor='black', markersize=9),
        Line2D([0], [0], color='#94A3B8', linestyle=':', label='Cross-Architecture Transfer Gap',
               linewidth=1.8),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8.8, framealpha=0.95, edgecolor="#CBD5E1")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] Clean, non-overlapping Pareto trade-off plot generated at: {OUT_PATH}")

if __name__ == "__main__":
    generate_pareto()
