import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_ARTIFACT_DIR = r"C:\Users\haris\Downloads\Harish\Hackathon\train\artifacts"


def select_representative_wells(oof):
    stats = (
        oof.groupby("WELL_ID", sort=False)
        .agg(
            n_rows=("MD", "size"),
            gr_cov=("gr_valid_mask", "mean"),
            const_rmse=("TVT", lambda s: np.sqrt(np.mean((s.to_numpy() - oof.loc[s.index, "TVT_const"].to_numpy()) ** 2))),
            ens_rmse=("TVT", lambda s: np.sqrt(np.mean((s.to_numpy() - oof.loc[s.index, "pred_ens"].to_numpy()) ** 2))),
        )
        .reset_index()
    )
    stats["gain"] = stats["const_rmse"] - stats["ens_rmse"]
    long_wells = stats[stats["n_rows"] >= 3500]
    if len(long_wells) < 3:
        long_wells = stats

    dropout_pool = long_wells[(long_wells["gr_cov"] >= 0.25) & (long_wells["gr_cov"] <= 0.75)]
    if len(dropout_pool) == 0:
        dropout_pool = long_wells.sort_values("gr_cov").head(20)
    w_dropout = dropout_pool.sort_values("gain", ascending=False).iloc[0]["WELL_ID"]

    remaining = long_wells[long_wells["WELL_ID"] != w_dropout]
    w_best_gain = remaining.sort_values("gain", ascending=False).iloc[0]["WELL_ID"]

    remaining = remaining[remaining["WELL_ID"] != w_best_gain]
    med_rmse = remaining["ens_rmse"].median()
    w_typical = remaining.iloc[(remaining["ens_rmse"] - med_rmse).abs().argsort()[:1]]["WELL_ID"].iloc[0]

    return [
        (w_best_gain, "High-Gain Well"),
        (w_dropout, "Heavy GR-Dropout Well"),
        (w_typical, "Median-Error Well"),
    ]


def plot_well_profiles(oof, meta, out_path):
    picks = select_representative_wells(oof)
    q_pres = meta["q_hat_gr_present"]
    q_drop = meta["q_hat_gr_dropout"]

    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 11))
    for ax, (wid, tag) in zip(axes, picks):
        sub = oof[oof["WELL_ID"] == wid].sort_values("MD")
        md = sub["MD"].to_numpy()
        y_true = sub["TVT"].to_numpy()
        y_const = sub["TVT_const"].to_numpy()
        y_ens = sub["pred_ens"].to_numpy()
        gr_m = sub["gr_valid_mask"].to_numpy()
        q = np.where(gr_m > 0.5, q_pres, q_drop)

        ax.fill_between(md, y_ens - q, y_ens + q, color="#2b6cb0", alpha=0.18, label="90% Conformal Band")
        ax.plot(md, y_true, color="black", linewidth=1.8, label="Actual TVT")
        ax.plot(md, y_const, color="gray", linestyle="--", linewidth=1.2, alpha=0.8, label="Constant Hold")
        ax.plot(md, y_ens, color="#2b6cb0", linewidth=1.6, label="Nested Hybrid Ensemble")

        drop_mask = gr_m <= 0.5
        if drop_mask.any():
            ymin, ymax = ax.get_ylim()
            ax.fill_between(md, ymin, ymax, where=drop_mask, color="#e53e3e", alpha=0.10, label="GR Dropout")

        rmse_c = float(np.sqrt(np.mean((y_true - y_const) ** 2)))
        rmse_e = float(np.sqrt(np.mean((y_true - y_ens) ** 2)))
        cov = float(np.mean(np.abs(y_true - y_ens) <= q)) * 100.0
        ax.invert_yaxis()
        ax.set_title(
            f"{tag} ({wid}) | Const RMSE: {rmse_c:.2f} ft -> Ensemble RMSE: {rmse_e:.2f} ft | 90% Cov: {cov:.1f}%"
        )
        ax.set_xlabel("Measured Depth (MD, ft)")
        ax.set_ylabel("True Vertical Thickness (TVT, ft)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8, ncol=3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_gate_analysis(oof, out_path):
    gates = oof["oof_gates"].to_numpy()
    gr_m = oof["gr_valid_mask"].to_numpy() > 0.5
    phys_std = oof["phys_std"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].hist(gates[gr_m], bins=40, density=True, alpha=0.6, color="#2b6cb0", label=f"GR Present (mean={gates[gr_m].mean():.3f})")
    axes[0].hist(gates[~gr_m], bins=40, density=True, alpha=0.55, color="#e53e3e", label=f"GR Dropout (mean={gates[~gr_m].mean():.3f})")
    axes[0].set_title("Learned Physics Gate Distribution")
    axes[0].set_xlabel("Physics Gate Value g(h)")
    axes[0].set_ylabel("Density")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8.5)

    valid = np.isfinite(phys_std) & (phys_std >= 0)
    qs = np.unique(np.quantile(phys_std[valid], np.linspace(0.0, 0.98, 13)))
    bins = np.digitize(phys_std[valid], qs[1:-1])
    x_med, g_mean, g_p25, g_p75 = [], [], [], []
    g_valid = gates[valid]
    p_valid = phys_std[valid]
    for b in range(len(qs) - 1):
        m = bins == b
        if m.sum() < 50:
            continue
        x_med.append(float(np.median(p_valid[m])))
        g_mean.append(float(np.mean(g_valid[m])))
        g_p25.append(float(np.percentile(g_valid[m], 25)))
        g_p75.append(float(np.percentile(g_valid[m], 75)))

    axes[1].fill_between(x_med, g_p25, g_p75, color="#2b6cb0", alpha=0.2, label="IQR (P25-P75)")
    axes[1].plot(x_med, g_mean, marker="o", color="#2b6cb0", linewidth=1.8, label="Mean Gate")
    axes[1].set_title("Physics Gate vs. Posterior Structural Uncertainty")
    axes[1].set_xlabel("Physics Posterior Std (phys_std, ft)")
    axes[1].set_ylabel("Learned Gate Value g(h)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_rmse_vs_distance(oof, out_path):
    edges = np.array([0, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 7000], dtype=np.float32)
    rel_h = oof["rel_H"].to_numpy()
    y_true = oof["TVT"].to_numpy()
    models = {
        "Constant Hold": ("TVT_const", "gray", "--"),
        "Physics Bank (PostMean)": ("TVT_phys_post", "#dd6b20", ":"),
        "Physics-Gated FT-Trans": ("pred_ft", "#38a169", "-."),
        "XGBoost v6": ("pred_xgb", "#805ad5", "-."),
        "Nested Hybrid Ensemble": ("pred_ens", "#2b6cb0", "-"),
    }

    fig, ax = plt.subplots(figsize=(10, 5.2))
    centers = 0.5 * (edges[:-1] + edges[1:])
    for label, (col, color, ls) in models.items():
        preds = oof[col].to_numpy()
        rmses, xs = [], []
        for lo, hi, cx in zip(edges[:-1], edges[1:], centers):
            m = (rel_h >= lo) & (rel_h < hi)
            if m.sum() < 500:
                continue
            xs.append(cx)
            rmses.append(float(np.sqrt(np.mean((y_true[m] - preds[m]) ** 2))))
        lw = 2.4 if "Ensemble" in label else 1.6
        ax.plot(xs, rmses, marker="o", linestyle=ls, color=color, linewidth=lw, label=label)

    ax.set_title("TVT Prediction Error vs. Blind Horizontal Distance (773 Wells OOF)")
    ax.set_xlabel("Horizontal Distance Past Prediction Start (rel_H, ft)")
    ax.set_ylabel("Binned RMSE (ft)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_benchmark_summary(summary_df, zone_df, out_path):
    short_names = [
        m.replace(" Baseline", "")
        .replace(" (Posterior Mean)", "\n(PostMean)")
        .replace(" (Const-Anchored)", "\n(Const-Anc)")
        .replace("Physics-Gated ", "Gated\n")
        .replace("Nested Hybrid ", "Nested Hybrid\n")
        for m in summary_df["Model"]
    ]
    x = np.arange(len(short_names))
    w = 0.27

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(x - w, summary_df["Pooled_RMSE_ft"], width=w, color="#2b6cb0", label="Pooled RMSE")
    axes[0].bar(x, summary_df["GR_Present_RMSE"], width=w, color="#38a169", label="GR Present RMSE")
    axes[0].bar(x + w, summary_df["GR_Dropout_RMSE"], width=w, color="#e53e3e", label="GR Dropout RMSE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].set_ylabel("RMSE (ft) — Lower is Better")
    axes[0].set_title("5-Fold CV Regression Benchmark")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    ax2 = axes[1]
    b1 = ax2.bar(x - 0.18, zone_df["Zone_Macro_F1"], width=0.35, color="#805ad5", label="Zone Macro F1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.5)
    ax2.set_ylabel("Macro F1 (Left Axis)", color="#805ad5")
    ax2.set_ylim(0.30, 0.40)
    ax2.grid(True, axis="y", alpha=0.3)
    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.002, f"{bar.get_height():.4f}", ha="center", fontsize=7.5)

    ax2_r = ax2.twinx()
    ax2_r.plot(x + 0.18, zone_df["Zone_Accuracy"] * 100.0, marker="s", color="#2b6cb0", linewidth=2.0, label="Zone Accuracy (%)")
    ax2_r.set_ylabel("Zone Accuracy % (Right Axis)", color="#2b6cb0")
    ax2_r.set_ylim(95.0, 98.0)
    ax2.set_title("Stratigraphic Formation-Zone Classification")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    artifact_dir = args.artifact_dir
    fig_dir = os.path.join(artifact_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    oof = pd.read_parquet(os.path.join(artifact_dir, "oof_predictions_v6.parquet"))
    summary_df = pd.read_csv(os.path.join(artifact_dir, "cv5_summary_v6.csv"))
    zone_df = pd.read_csv(os.path.join(artifact_dir, "cv5_formation_f1_v6.csv"))
    with open(os.path.join(artifact_dir, "cv5_models", "cv5_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    plot_well_profiles(oof, meta, os.path.join(fig_dir, "fig1_well_profiles_conformal.png"))
    plot_gate_analysis(oof, os.path.join(fig_dir, "fig2_physics_gate_analysis.png"))
    plot_rmse_vs_distance(oof, os.path.join(fig_dir, "fig3_rmse_vs_distance.png"))
    plot_benchmark_summary(summary_df, zone_df, os.path.join(fig_dir, "fig4_benchmark_and_zones.png"))
    print(f"Saved 4 final 5-fold figures to: {fig_dir}")


if __name__ == "__main__":
    main()