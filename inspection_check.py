import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cnn import ECG_CNN
from noise import add_noise, measure_snr_db
from resnet import ECG_ResNet

ROOT = Path(__file__).resolve().parent
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
SAMPLES = ROOT / "data" / "inspection_samples.npz"
THRESHOLDS = ROOT / "results" / "evaluation_val" / "thresholds.json"


def export_samples(n):
    # Make a small, portable pack from the existing fold-9 validation cache.
    folder = ROOT / "data" / "cache"
    paths = [folder / f"val_{part}.npy" for part in ("signals", "labels", "ids")]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Validation cache not found. Run this on the DESKTOP that has the "
            "completed experiment, not on your laptop. Missing: " + ", ".join(missing)
        )

    signals = np.load(paths[0], mmap_mode="r")
    labels = np.load(paths[1], mmap_mode="r")
    ids = np.load(paths[2], mmap_mode="r")
    if signals.ndim != 3 or signals.shape[1:] != (12, 5000):
        raise ValueError(f"Unexpected ECG cache shape: {signals.shape}")
    if labels.shape != (len(signals), 5) or ids.shape != (len(signals),):
        raise ValueError("Validation cache signals, labels and IDs do not match")

    n = min(n, len(signals))
    indices = np.linspace(0, len(signals) - 1, num=n, dtype=int)
    SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SAMPLES,
        signals=np.asarray(signals[indices], dtype=np.float32),
        labels=np.asarray(labels[indices], dtype=np.uint8),
        ids=np.asarray(ids[indices], dtype=np.int64),
    )
    print(f"Exported {n} REAL validation ECGs (fold 9) to: {SAMPLES}")
    print(f"Sample file size: {SAMPLES.stat().st_size / (1024 * 1024):.1f} MiB")
    print("Copy this file to the same path on your laptop.")
    print("These samples are from fold 9, NOT from the held-out test fold 10.")


def load_thresholds():
    if not THRESHOLDS.exists():
        raise FileNotFoundError(f"Missing validation thresholds: {THRESHOLDS}")
    with THRESHOLDS.open(encoding="utf-8") as f:
        d = json.load(f)
    if d.get("classes") != list(CLASSES):
        raise ValueError("Threshold file has a different diagnosis class order")
    if "fold 9" not in d.get("source", ""):
        raise ValueError("Expected the frozen thresholds selected on fold 9")
    result = {}
    for model in ("cnn", "resnet"):
        result[model] = np.asarray([d[model][c] for c in CLASSES], dtype=np.float64)
        if not np.isfinite(result[model]).all() or not ((0 <= result[model]) & (result[model] <= 1)).all():
            raise ValueError(f"Invalid thresholds for {model}")
    return result


def load_trained_model(model_type, name):
    path = ROOT / "models" / f"{name}_best.pth"
    if not path.exists():
        raise FileNotFoundError(f"Missing trained model checkpoint: {path}")
    net = model_type()
    # Your own trusted checkpoints may contain DirectML/NumPy pickle helpers.
    # Never use weights_only=False for untrusted checkpoint files.
    state = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(state)
    net.eval()
    return net


def predict(model, signal):
    tensor = torch.from_numpy(np.asarray(signal, dtype=np.float32).copy()).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(tensor)).cpu().numpy()[0]
    if probabilities.shape != (5,) or not np.isfinite(probabilities).all():
        raise ValueError("Expected five finite diagnosis probabilities")
    return probabilities


def inspect(sample_index, noise_type, snr, seed):
    if not SAMPLES.exists():
        raise FileNotFoundError(
            f"Missing {SAMPLES}. First run 'python inspection_check.py --export-samples' "
            "on your desktop, then copy the resulting NPZ file to the laptop."
        )
    with np.load(SAMPLES) as samples:
        signals = samples["signals"]
        labels = samples["labels"]
        ids = samples["ids"]
    if signals.ndim != 3 or signals.shape[1:] != (12, 5000) or labels.shape != (len(signals), 5):
        raise ValueError("Portable sample pack has invalid dimensions")
    if not 0 <= sample_index < len(signals):
        raise ValueError(f"Sample index must be 0 through {len(signals) - 1}")

    clean = np.asarray(signals[sample_index], dtype=np.float32)
    if not np.isfinite(clean).all() or float(np.mean(clean ** 2)) <= 0:
        raise ValueError("Selected ECG has zero/non-finite signal power")
    noisy = add_noise(clean, noise_type, snr, seed=seed, noise_bank=None)
    measured = measure_snr_db(clean, noisy)
    if abs(measured - snr) > 0.05:
        raise AssertionError(f"Measured SNR {measured:.3f} does not match target {snr}")

    thresholds = load_thresholds()
    models = {
        "cnn": load_trained_model(ECG_CNN, "cnn"),
        "resnet": load_trained_model(ECG_ResNet, "resnet"),
    }
    print("\nECG PROJECT — OFFLINE INSPECTION CHECK")
    print("Device: CPU  |  No retraining  |  Input: genuine validation ECG")
    print(f"ECG ID: {ids[sample_index]}  |  Shape: {tuple(clean.shape)}")
    print(f"Noise: {noise_type}  |  Target SNR: {snr:+g} dB  |  Measured SNR: {measured:+.3f} dB")
    print("True diagnostic labels:", ", ".join(c for c, y in zip(CLASSES, labels[sample_index]) if y) or "none")

    output = ROOT / "results" / "inspection"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, model in models.items():
        p_clean = predict(model, clean)
        p_noisy = predict(model, noisy)
        print(f"\n{name.upper()}: clean -> noisy probability (validation threshold)")
        for i, cls in enumerate(CLASSES):
            predicted_clean = bool(p_clean[i] >= thresholds[name][i])
            predicted_noisy = bool(p_noisy[i] >= thresholds[name][i])
            print(f"  {cls:4s}: {p_clean[i]:.3f} -> {p_noisy[i]:.3f} "
                  f"(cutoff {thresholds[name][i]:.3f}; predicted {int(predicted_clean)} -> {int(predicted_noisy)})")
            records.append({
                "ecg_id": int(ids[sample_index]), "model": name, "class": cls,
                "true_label": int(labels[sample_index, i]),
                "threshold": float(thresholds[name][i]),
                "original_probability": float(p_clean[i]),
                "noisy_probability": float(p_noisy[i]),
                "original_prediction": int(predicted_clean),
                "noisy_prediction": int(predicted_noisy),
                "noise_type": noise_type, "target_snr_db": float(snr),
                "measured_snr_db": float(measured),
            })

    with (output / "prediction_example.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    t = np.arange(5000) / 500
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    a.plot(t, clean[1], linewidth=0.7, color="#137E93")
    a.set_title("Original ECG — lead II (validation fold 9)")
    b.plot(t, noisy[1], linewidth=0.7, color="#BB6722")
    b.set_title(f"Same ECG with {noise_type} noise, {snr:+g} dB")
    for ax in (a, b):
        ax.set_ylabel("Amplitude (mV)")
        ax.grid(alpha=0.2)
    b.set_xlabel("Time (seconds)")
    fig.tight_layout()
    plot_path = output / "original_vs_noisy_ecg.png"
    fig.savefig(plot_path, dpi=170)
    plt.close(fig)

    print(f"\nPASSED: Both models loaded and made predictions on the same ECG.")
    print(f"Graph saved: {plot_path}")
    print(f"Probabilities saved: {output / 'prediction_example.csv'}")
    print("This is an illustration using validation data, not a re-evaluation of test fold 10.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-samples", action="store_true", help="Desktop only: package fold-9 ECG samples")
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--noise-type", choices=("powerline", "gaussian"), default="powerline")
    parser.add_argument("--snr", type=float, default=-6.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.export_samples:
        if args.num_samples < 1:
            parser.error("--num-samples must be at least 1")
        export_samples(args.num_samples)
    else:
        inspect(args.sample_index, args.noise_type, args.snr, args.seed)


if __name__ == "__main__":
    main()
