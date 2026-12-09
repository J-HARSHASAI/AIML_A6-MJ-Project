"""Inspect trained RCAFN gate weights on cached validation data."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .adaptive_fusion import FusionHead, SEEDS, cache_path


def describe(weights):
    return {
        "count": int(weights.size),
        "mean": float(weights.mean()),
        "std": float(weights.std()),
        "p05_median_p95": np.quantile(weights, [0.05, 0.5, 0.95]).tolist(),
        "fraction_at_or_below_0_10": float(np.mean(weights <= 0.10)),
        "fraction_between_0_40_and_0_60": float(np.mean((weights >= 0.40) & (weights <= 0.60))),
        "fraction_at_or_above_0_90": float(np.mean(weights >= 0.90)),
    }


@torch.inference_mode()
def inspect_checkpoint(path, values):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = FusionHead(values["image"].shape[1], adaptive=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    inputs = {}
    for name, value in values.items():
        scaler = checkpoint["scalers"][name]
        inputs[name] = ((torch.from_numpy(value) - scaler["mean"]) / scaler["scale"]).float()

    retinal = model.retinal(inputs["image"])
    clinical = model.clinical(inputs["clinical"])
    weights = torch.sigmoid(model.gate(torch.cat((retinal, clinical), dim=1)))
    learned = model(inputs["image"], inputs["clinical"]).sigmoid()
    equal = model.classifier(0.5 * (retinal + clinical)).squeeze(1).sigmoid()
    return weights.squeeze(1).numpy(), learned.numpy(), equal.numpy()


def main():
    with np.load(cache_path(smoke=False), allow_pickle=False) as cached:
        values = {name: cached[f"validation_{name}"] for name in ("image", "clinical")}
        labels = cached["validation_label"]
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected both CIMT labels in the validation feature cache.")

    folder = Path("outputs/adaptive_fusion_checkpoints")
    results = {
        "split": "validation",
        "patients": len(labels),
        "weight": "Retinal multiplier w; clinical multiplier is 1-w.",
        "counterfactual": "Set w to 0.5 in the adaptive checkpoint, with all other parameters frozen.",
        "per_seed": [],
    }
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(12, 3.7), sharey=True, layout="constrained")
    learned_all, equal_all = [], []
    for seed, axis in zip(SEEDS, axes):
        weights, learned, equal = inspect_checkpoint(folder / f"adaptive_gate_{seed}.pt", values)
        learned_all.append(learned)
        equal_all.append(equal)
        results["per_seed"].append({
            "seed": seed,
            "weights": describe(weights),
            "weights_by_cimt_label": {
                "normal": describe(weights[labels == 0]),
                "thickened": describe(weights[labels == 1]),
            },
            "learned_gate_auroc": roc_auc_score(labels, learned),
            "same_checkpoint_equal_weight_auroc": roc_auc_score(labels, equal),
        })
        axis.hist(weights, bins=np.linspace(0, 1, 21), color="#20717d", edgecolor="white")
        axis.axvline(0.5, color="#a84920", linestyle="--", linewidth=1.5)
        axis.set(xlim=(0, 1), xlabel="Retinal weight", title=f"Seed {seed}")
    axes[0].set_ylabel("Validation patients")
    fig.suptitle("RCAFN gate weights across validation patients")
    results["three_seed_mean_predictions"] = {
        "learned_gate_auroc": roc_auc_score(labels, np.mean(learned_all, axis=0)),
        "same_checkpoints_equal_weight_auroc": roc_auc_score(labels, np.mean(equal_all, axis=0)),
    }

    output = Path("results")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "gate_diagnostics.png", dpi=160)
    plt.close(fig)
    (output / "gate_diagnostics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved results/gate_diagnostics.json and results/gate_diagnostics.png")


if __name__ == "__main__":
    main()
