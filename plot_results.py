# Plot saved CNN and ResNet results
# Install numpy pandas matplotlib
# Use --split test or --split val
# Read saved results without changing them
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ["cnn", "resnet"]
COLORS = {"cnn": "#1B73B8", "resnet": "#D88324"}
DISPLAY = {"cnn": "CNN", "resnet": "ResNet"}
NOISES = ["baseline", "muscle", "electrode", "powerline", "gaussian"]
NOISE_LABELS = {
    "baseline": "Baseline wander",
    "muscle": "Muscle artefact",
    "electrode": "Electrode motion",
    "powerline": "Power-line interference",
    "gaussian": "Gaussian noise",
}
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SNRS = [-6, 0, 6, 12, 18]


def load_results(split):
    folder = ROOT / "results" / f"robustness_{split}"
    summary_file = folder / "summary.csv"
    class_file = folder / "per_class.csv"
    if not summary_file.is_file() or not class_file.is_file():
        raise FileNotFoundError(
            f"Could not find {summary_file} and {class_file}. "
            f"Complete run_robustness.py --split {split} first."
        )
    summary = pd.read_csv(summary_file)
    classes = pd.read_csv(class_file)
    required_summary = {
        "model", "condition_id", "noise_type", "snr_db",
        "macro_auroc", "macro_sensitivity", "macro_specificity",
    }
    required_class = {
        "model", "condition_id", "noise_type", "snr_db", "class", "auroc",
        "TP", "FP", "TN", "FN",
    }
    for name, frame, columns in [
        ("summary.csv", summary, required_summary),
        ("per_class.csv", classes, required_class),
    ]:
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name} has no rows.")
        if not frame["model"].isin(MODELS).all():
            raise ValueError(f"{name} contains unknown model names.")
        if frame["condition_id"].isna().any():
            raise ValueError(f"{name} has missing condition identifiers.")

    summary["snr_num"] = pd.to_numeric(summary["snr_db"], errors="coerce")
    classes["snr_num"] = pd.to_numeric(classes["snr_db"], errors="coerce")
    for name, frame in [("summary", summary), ("per_class", classes)]:
        noisy = frame[frame["condition_id"] != "original"]
        if noisy["snr_num"].isna().any():
            raise ValueError(f"Invalid noisy SNR entries in {name}.")
        if not noisy["snr_num"].isin(SNRS).all():
            raise ValueError(f"Unexpected SNR values in {name}.")
        if not noisy["noise_type"].isin(NOISES).all():
            raise ValueError(f"Unexpected noise type in {name}.")
    if summary.duplicated(["condition_id", "model"]).any():
        raise ValueError("Duplicate condition/model pairs in summary.csv.")
    if classes.duplicated(["condition_id", "model", "class"]).any():
        raise ValueError("Duplicate condition/model/class pairs in per_class.csv.")
    if not np.isfinite(
        summary[["macro_auroc", "macro_sensitivity", "macro_specificity"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Summary metrics contain NaN or infinity.")

    originals = summary[summary["condition_id"] == "original"]
    if sorted(originals["model"].tolist()) != sorted(MODELS):
        raise ValueError("Expected exactly one original-recording row per model.")
    n_cond = summary["condition_id"].nunique()
    if len(summary) != 152 or len(classes) != 760 or n_cond != 76:
        print(
            f"WARNING: Expected complete experiment (152/760/76), got "
            f"{len(summary)}/{len(classes)}/{n_cond}. "
            "Plots will use available data."
        )
    return summary, classes


def style_axis(ax, ylabel="Macro-AUROC", ylim=(0.45, 1.01)):
    ax.set_xticks(SNRS)
    ax.set_xticklabels([f"{snr:+d}" for snr in SNRS])
    ax.set_xlabel("Signal-to-noise ratio (dB)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.22, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def grouped(summary, metric):
    noisy = summary[summary["condition_id"] != "original"].copy()
    return noisy.groupby(
        ["model", "noise_type", "snr_num"], as_index=False
    ).agg(mean=(metric, "mean"), std=(metric, "std"), repetitions=(metric, "count"))


def auroc_vs_snr(summary, output):
    data = grouped(summary, "macro_auroc")
    clean = summary[summary["condition_id"] == "original"].set_index("model")["macro_auroc"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for ax, noise in zip(axes.flat, NOISES):
        for model in MODELS:
            subset = data[(data.model == model) & (data.noise_type == noise)]
            subset = subset.set_index("snr_num").reindex(SNRS)
            ax.errorbar(
                SNRS, subset["mean"], yerr=subset["std"].fillna(0),
                color=COLORS[model], marker="o", linewidth=2,
                capsize=3, label=f"{DISPLAY[model]} (noisy)",
            )
            ax.axhline(clean[model], color=COLORS[model],
                       linestyle="--", alpha=0.5, linewidth=1.3)
        style_axis(ax)
        ax.invert_xaxis()
        ax.set_title(NOISE_LABELS[noise], fontweight="semibold")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(
        handles, labels, loc="center", frameon=False, fontsize=12,
        title="Dashed lines = clean-model baseline\nError bars = SD across 3 noise seeds"
    )
    fig.suptitle("CNN vs ResNet: ECG noise robustness on held-out test ECGs",
                 fontsize=16, fontweight="bold")
    fig.savefig(output / "01_auroc_vs_snr.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def auroc_drop(summary, output):
    clean = summary[summary["condition_id"] == "original"].set_index("model")["macro_auroc"]
    noisy = summary[summary["condition_id"] != "original"].copy()
    noisy["auroc_loss"] = noisy.apply(
        lambda r: float(clean[r["model"]]) - float(r["macro_auroc"]), axis=1
    )
    data = grouped(noisy, "auroc_loss")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for ax, noise in zip(axes.flat, NOISES):
        for model in MODELS:
            subset = data[(data.model == model) & (data.noise_type == noise)]
            subset = subset.set_index("snr_num").reindex(SNRS)
            ax.errorbar(
                SNRS, subset["mean"], yerr=subset["std"].fillna(0),
                color=COLORS[model], marker="o", capsize=3,
                linewidth=2, label=DISPLAY[model]
            )
        ax.axhline(0, color="gray", linewidth=0.9, linestyle=":")
        style_axis(ax, ylabel="Macro-AUROC loss (clean − noisy)", ylim=(-0.025, 0.42))
        ax.set_title(NOISE_LABELS[noise], fontweight="semibold")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False, fontsize=12)
    fig.suptitle("Loss of classification performance caused by ECG noise",
                 fontsize=16, fontweight="bold")
    fig.savefig(output / "02_auroc_degradation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def sensitivity_specificity(summary, output):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for row, model in enumerate(MODELS):
        for col, (field, name) in enumerate([
            ("macro_sensitivity", "Sensitivity"),
            ("macro_specificity", "Specificity"),
        ]):
            ax = axes[row, col]
            clean = summary[
                (summary["condition_id"] == "original") &
                (summary["model"] == model)
            ][field].iloc[0]
            data = grouped(summary, field)
            for noise in NOISES:
                sub = data[(data.model == model) & (data.noise_type == noise)]
                sub = sub.set_index("snr_num").reindex(SNRS)
                ax.plot(SNRS, sub["mean"], marker="o", linewidth=1.8,
                        label=NOISE_LABELS[noise])
            ax.axhline(clean, color="black", linestyle="--",
                       linewidth=1.2, label="Original ECG")
            style_axis(ax, ylabel=f"Macro-{name.lower()}", ylim=(0.3, 1.01))
            ax.set_title(f"{DISPLAY[model]} — {name}", fontweight="semibold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Sensitivity and specificity across ECG noise conditions",
                 fontsize=16, fontweight="bold")
    fig.savefig(output / "03_sensitivity_specificity.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)


def per_class_auroc(classes, output):
    noisy = classes[
        (classes["condition_id"] != "original") &
        (classes["snr_num"] == -6)
    ].copy()
    avg = noisy.groupby(
        ["class", "noise_type", "model"], as_index=False
    )["auroc"].mean()
    clean = classes[classes["condition_id"] == "original"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    xs = np.arange(len(NOISES))
    for ax, class_name in zip(axes.flat, CLASSES):
        for model, shift in [("cnn", -0.18), ("resnet", 0.18)]:
            d = avg[(avg["class"] == class_name) & (avg["model"] == model)]
            vals = d.set_index("noise_type").reindex(NOISES)["auroc"]
            ax.bar(xs + shift, vals, width=0.36,
                   label=DISPLAY[model], color=COLORS[model], alpha=0.85)
            baseline = clean[
                (clean["class"] == class_name) & (clean["model"] == model)
            ]["auroc"]
            if not baseline.empty:
                ax.axhline(float(baseline.iloc[0]), color=COLORS[model],
                           linestyle="--", linewidth=1.15, alpha=0.75)
        ax.set_xticks(xs)
        ax.set_xticklabels(["Baseline", "Muscle", "Electrode", "Power line", "Gaussian"],
                           rotation=25, ha="right")
        ax.set_ylim(0.25, 1.01)
        ax.set_ylabel("Class AUROC")
        ax.set_title(class_name, fontweight="semibold")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(
        handles, labels, loc="center", frameon=False,
        title="Dashed lines = original baseline"
    )
    fig.suptitle("Per-diagnosis AUROC at −6 dB (means across 3 noise seeds)",
                 fontsize=16, fontweight="bold")
    fig.savefig(output / "04_per_class_auroc_minus6db.png", dpi=220,
                bbox_inches="tight")
    plt.close(fig)


def confusion_plots(classes, output):
    # Plot a binary confusion matrix for each diagnosis
    for class_name in CLASSES:
        fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
        selections = [
            ("original", "cnn", "CNN — original ECG"),
            ("original", "resnet", "ResNet — original ECG"),
            ("powerline_snr-6_seed42", "cnn", "CNN — power-line −6 dB"),
            ("powerline_snr-6_seed42", "resnet", "ResNet — power-line −6 dB"),
        ]
        for ax, (cid, model, title) in zip(axes.flat, selections):
            row = classes[
                (classes["condition_id"] == cid) &
                (classes["model"] == model) &
                (classes["class"] == class_name)
            ]
            if len(row) != 1:
                ax.axis("off")
                ax.set_title(f"{title}: no data")
                continue
            r = row.iloc[0]
            matrix = np.array(
                [[r["TN"], r["FP"]], [r["FN"], r["TP"]]], dtype=int
            )
            ax.imshow(matrix, cmap="Blues", vmin=0,
                      vmax=max(int(matrix.max()), 1))
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                            fontsize=15, color="white" if
                            matrix[i, j] > matrix.max() / 2 else "black")
            ax.set_xticks([0, 1], labels=["Negative", "Positive"])
            ax.set_yticks([0, 1], labels=["Negative", "Positive"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(title)
        fig.suptitle(f"{class_name}: binary confusion matrices on fold 10",
                     fontsize=15, fontweight="bold")
        fig.savefig(output / f"05_confusion_{class_name}.png", dpi=220,
                    bbox_inches="tight")
        plt.close(fig)


def export_stats(summary, output, split):
    original = summary[summary["condition_id"] == "original"].set_index("model")
    noise = summary[summary["condition_id"] != "original"].copy()
    noise["auroc_loss"] = noise.apply(
        lambda row: original.loc[row["model"], "macro_auroc"] - row["macro_auroc"],
        axis=1,
    )
    data = noise.groupby(["model", "noise_type", "snr_num"], as_index=False).agg(
        mean_auroc=("macro_auroc", "mean"),
        sd_auroc=("macro_auroc", "std"),
        mean_sensitivity=("macro_sensitivity", "mean"),
        sd_sensitivity=("macro_sensitivity", "std"),
        mean_specificity=("macro_specificity", "mean"),
        sd_specificity=("macro_specificity", "std"),
        mean_auroc_loss=("auroc_loss", "mean"),
        repetitions=("macro_auroc", "count"),
    )
    data = data.sort_values(["noise_type", "snr_num", "model"])
    data.to_csv(output / "descriptive_statistics.csv", index=False)
    print("\nOriginal ECG macro-AUROC:")
    for model in MODELS:
        print(f"  {DISPLAY[model]}: {original.loc[model, 'macro_auroc']:.4f}")
    print("\nAt −6 dB power-line noise (mean ± SD over repetitions):")
    for model in MODELS:
        row = data[
            (data.model == model) &
            (data.noise_type == "powerline") &
            (data.snr_num == -6)
        ]
        if len(row) == 1:
            r = row.iloc[0]
            print(
                f"  {DISPLAY[model]}: AUROC {r.mean_auroc:.4f} ± {r.sd_auroc:.4f}; "
                f"loss {r.mean_auroc_loss:.4f}"
            )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    summary, classes = load_results(args.split)
    output = (Path(args.output_dir) if args.output_dir else
              ROOT / "results" / f"figures_{args.split}")
    output.mkdir(parents=True, exist_ok=True)
    export_stats(summary, output, args.split)
    auroc_vs_snr(summary, output)
    auroc_drop(summary, output)
    sensitivity_specificity(summary, output)
    per_class_auroc(classes, output)
    confusion_plots(classes, output)
    print(f"\nSaved 9 PNG figures and descriptive_statistics.csv to:\n{output}")
    print("These charts use ONLY the recorded results; models were not retrained.")


if __name__ == "__main__":
    main()
