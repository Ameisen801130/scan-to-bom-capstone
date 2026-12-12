"""Plot PILOT learning curves and classify likely under-/overtraining."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def assess_training(results: pd.DataFrame) -> tuple:
    results = results.copy()
    results.columns = [str(column).strip() for column in results.columns]
    train_cols = [
        column
        for column in ("train/box_loss", "train/cls_loss", "train/dfl_loss")
        if column in results.columns
    ]
    val_cols = [
        column
        for column in ("val/box_loss", "val/cls_loss", "val/dfl_loss")
        if column in results.columns
    ]
    if not train_cols or not val_cols:
        raise RuntimeError("results.csv enthält keine erwarteten Loss-Spalten.")

    results = results.copy()
    results["train_total"] = results[train_cols].sum(axis=1)
    results["val_total"] = results[val_cols].sum(axis=1)

    map_col = "metrics/mAP50-95(B)"
    if map_col not in results.columns:
        map_col = "metrics/mAP50-95"
    if map_col not in results.columns:
        raise RuntimeError("results.csv enthält keine mAP50-95-Spalte.")
    map50_col = "metrics/mAP50(B)"
    if map50_col not in results.columns:
        map50_col = "metrics/mAP50"

    best_index = int(results[map_col].astype(float).idxmax())
    best_epoch = best_index + 1
    final_epochs = results.tail(min(5, len(results)))
    val_slope = float(final_epochs["val_total"].diff().dropna().mean())
    train_slope = float(final_epochs["train_total"].diff().dropna().mean())
    last_ratio = float(results["val_total"].iloc[-1] / max(results["val_total"].min(), 1e-9))

    if best_epoch >= len(results) - 2 and val_slope < -0.002:
        assessment = "untertrainiert"
        reason = "Der Validierungsfehler fällt am Ende noch deutlich."
    elif val_slope > 0.002 and train_slope < 0:
        first_rise = results["val_total"].iloc[: -1]
        rising = results["val_total"].iloc[-1] > results["val_total"].iloc[best_index]
        assessment = "übertrainiert"
        over_epoch = max(best_epoch, int(results[results["val_total"] == results["val_total"].iloc[-1]].index.min()) + 1) if rising else best_epoch
        reason = f"Der Validierungsfehler steigt ab etwa Epoche {over_epoch}, während der Trainingsfehler fällt."
    elif last_ratio <= 1.05 and best_epoch <= len(results) - 3:
        assessment = "gut"
        reason = "Der Validierungsfehler ist am Ende flach und die beste Epoche liegt vor dem Schluss."
    else:
        assessment = "gut"
        reason = "Der Validierungsfehler ist am Ende weitgehend stabil."

    return assessment, reason, best_epoch, map50_col, map_col


def plot_learning_curves(results_csv: Path, view_name: str, image_count: int, output_path: Path) -> dict:
    results = pd.read_csv(results_csv)
    results.columns = [str(column).strip() for column in results.columns]
    assessment, reason, best_epoch, map50_col, map95_col = assess_training(results)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for loss_name in ("box_loss", "cls_loss", "dfl_loss"):
        train_col = f"train/{loss_name}"
        val_col = f"val/{loss_name}"
        if train_col in results.columns:
            axes[0].plot(results.index + 1, results[train_col], label=f"Training {loss_name}")
        if val_col in results.columns:
            axes[0].plot(results.index + 1, results[val_col], linestyle="--", label=f"Validierung {loss_name}")
    axes[0].set_xlabel("Epoche")
    axes[0].set_ylabel("Fehler")
    axes[0].set_title("Trainings- und Validierungsfehler")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)
    axes[0].axvline(best_epoch, color="#d97706", linestyle=":", linewidth=2)
    axes[0].text(best_epoch, axes[0].get_ylim()[1], f" beste Epoche {best_epoch}", va="top")

    if map50_col in results.columns:
        axes[1].plot(results.index + 1, results[map50_col], label="mAP50")
    axes[1].plot(results.index + 1, results[map95_col], label="mAP50-95")
    axes[1].axvline(best_epoch, color="#d97706", linestyle=":", linewidth=2)
    axes[1].set_xlabel("Epoche")
    axes[1].set_ylabel("Validierungswert")
    axes[1].set_title("mAP-Verlauf")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle(f"PILOT-Lernkurven · {view_name} · {image_count} Bilder")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    print(f"{view_name}: {assessment} – {reason}")
    return {
        "assessment": assessment,
        "reason": reason,
        "best_epoch": best_epoch,
        "figure": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--view", required=True)
    parser.add_argument("--images", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(plot_learning_curves(
        args.results, args.view, args.images, args.output
    ), indent=2))


if __name__ == "__main__":
    main()
