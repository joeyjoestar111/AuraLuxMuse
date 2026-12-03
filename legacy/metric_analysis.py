import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns


def build_data() -> pd.DataFrame:
    """Build synthetic benchmark data for model variants.

    Manual only has subjective scores (S_exp/S_non) and does not include FID.
    """
    rows = [
        ("Manual", 2.71, 3.88, np.nan),
        ("Autoformer", 1.28, 1.15, 3.98),
        ("BART", 1.76, 2.18, 4.21),
        ("SpecTNT", 1.34, 1.03, 3.95),
        ("T5", 1.77, 1.84, 4.28),
        ("CLAP", 2.31, 3.02, 5.06),
        ("SLAP", 2.07, 2.21, 7.20),
        ("AudioCLIP", 2.25, 2.01, 5.21),
        ("AuraLuxMuse", 3.19, 3.45, 4.89),
        ("Without Soft Alignment", 2.26, 2.86, 18.06),
        ("Without PAMoE", 2.83, 3.47, 10.97),
    ]
    return pd.DataFrame(rows, columns=["Model", "S_exp", "S_non", "FID"])


def compute_egss(df: pd.DataFrame, lam: float) -> pd.Series:
    return lam * df["S_exp"] + (1.0 - lam) * df["S_non"]


def run_sensitivity_plot(df: pd.DataFrame) -> None:
    lambdas = np.round(np.arange(0.0, 1.01, 0.1), 1)
    records = []
    for lam in lambdas:
        work = df.copy()
        work["lambda"] = lam
        work["EGSS"] = compute_egss(work, lam)
        records.append(work[["Model", "lambda", "EGSS"]])

    plot_df = pd.concat(records, ignore_index=True)

    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    sns.lineplot(
        data=plot_df,
        x="lambda",
        y="EGSS",
        hue="Model",
        marker="o",
        linewidth=1.8,
        ax=ax,
    )

    ax.axvline(0.7, color="black", linestyle="--", linewidth=1.2)
    y_bottom = float(plot_df["EGSS"].min())
    y_top = float(plot_df["EGSS"].max())
    y_pos = y_bottom + 0.12 * (y_top - y_bottom)
    ax.text(
        0.715,
        y_pos,
        "Proposed Setting (lambda=0.7)",
        fontsize=9,
        ha="left",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.75},
    )

    ax.set_title("Sensitivity Analysis of EGSS to Lambda", fontsize=12)
    ax.set_xlabel("Lambda (lambda)")
    ax.set_ylabel("EGSS")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, which="major", linestyle="--", alpha=0.5)
    ax.legend(
        title="Model",
        frameon=True,
        fontsize=8,
        title_fontsize=9,
        ncol=1,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
    )
    fig.tight_layout()
    fig.savefig("sensitivity_analysis.png", bbox_inches="tight")
    plt.close(fig)


def run_correlation_plot(df: pd.DataFrame, lam: float = 0.7) -> tuple[float, float, float, float]:
    corr_df = df.copy()
    corr_df["EGSS"] = compute_egss(corr_df, lam)
    corr_df = corr_df.dropna(subset=["FID"]).copy()

    pearson_r, pearson_p = pearsonr(corr_df["FID"], corr_df["EGSS"])
    spearman_rho, spearman_p = spearmanr(corr_df["FID"], corr_df["EGSS"])

    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=160)
    sns.regplot(
        data=corr_df,
        x="FID",
        y="EGSS",
        ci=95,
        scatter_kws={"s": 50, "alpha": 0.85},
        line_kws={"linewidth": 2.0},
        ax=ax,
    )

    ax.set_title("Correlation Analysis: FID vs EGSS (lambda=0.7)", fontsize=12)
    ax.set_xlabel("FID Score (lower is better)")
    ax.set_ylabel("EGSS (lambda=0.7)")

    annotation = (
        f"Pearson r = {pearson_r:.4f} (p = {pearson_p:.4g})\n"
        f"Spearman rho = {spearman_rho:.4f} (p = {spearman_p:.4g})"
    )
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )

    fig.tight_layout()
    fig.savefig("correlation_analysis.png", bbox_inches="tight")
    plt.close(fig)

    return pearson_r, pearson_p, spearman_rho, spearman_p


def main() -> None:
    df = build_data()
    run_sensitivity_plot(df)
    pearson_r, pearson_p, spearman_rho, spearman_p = run_correlation_plot(df, lam=0.7)

    print(f"Pearson r: {pearson_r:.10f}")
    print(f"Pearson p-value: {pearson_p:.10g}")
    print(f"Spearman rho: {spearman_rho:.10f}")
    print(f"Spearman p-value: {spearman_p:.10g}")


if __name__ == "__main__":
    main()
