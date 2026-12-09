"""Cache frozen retinal embeddings and compare fixed and adaptive RCAFN fusion."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.models import resnet50

from .bilateral import BilateralDataset
from .cohort import load_cohort
from .fusion_baseline import clinical_features, fit_and_score, paired_auc_difference, summarize
from .image_baseline import SIZE, WEIGHTS, encode_split, smoke_subset

SEEDS = (11, 22, 33)
EMBEDDING_SIZE = 32
BOUNDED_GATE = (0.20, 0.80)


class FusionHead(nn.Module):
    def __init__(self, image_dim, adaptive, gate_bounds=(0.0, 1.0)):
        super().__init__()
        self.gate_bounds = gate_bounds
        self.retinal = nn.Sequential(nn.Linear(image_dim, EMBEDDING_SIZE), nn.ReLU())
        self.clinical = nn.Sequential(nn.Linear(2, EMBEDDING_SIZE), nn.ReLU())
        self.classifier = nn.Linear(EMBEDDING_SIZE, 1)
        if adaptive:
            self.gate = nn.Linear(2 * EMBEDDING_SIZE, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        else:
            self.gate = None

    def retinal_weight(self, retinal, clinical):
        if self.gate is None:
            return 0.5
        lower, upper = self.gate_bounds
        raw_weight = torch.sigmoid(self.gate(torch.cat((retinal, clinical), dim=1)))
        return lower + (upper - lower) * raw_weight

    def forward(self, images, clinical):
        retinal = self.retinal(images)
        clinical = self.clinical(clinical)
        weight = self.retinal_weight(retinal, clinical)
        return self.classifier(weight * retinal + (1 - weight) * clinical).squeeze(1)


def cache_path(smoke):
    return Path("outputs") / ("crop_features_smoke.npz" if smoke else "crop_features.npz")


def extract(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Encoding on {device}", flush=True)
    cohort = load_cohort(args.metadata)
    encoder = resnet50(weights=WEIGHTS)
    encoder.fc = nn.Identity()
    encoder.eval().to(device)
    arrays = {}
    for split in ("train", "validation"):
        dataset = BilateralDataset(cohort, args.images, split, size=SIZE, use_clahe=False)
        if {patient.label for patient in dataset.patients} != {0, 1}:
            raise ValueError(f"Expected both CIMT classes in {split}.")
        if args.smoke:
            smoke_subset(dataset)
        print(f"{split}: {len(dataset)} patients", flush=True)
        image, label = encode_split(dataset, encoder, device, args.batch_size)
        arrays[f"{split}_image"] = image
        arrays[f"{split}_clinical"] = clinical_features(dataset, label)
        arrays[f"{split}_label"] = label

    destination = cache_path(args.smoke)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {destination}")


def train_head(train_x, train_y, val_x, seed, adaptive, epochs, gate_bounds=(0.0, 1.0)):
    torch.manual_seed(seed)
    model = FusionHead(train_x[0].shape[1], adaptive=adaptive, gate_bounds=gate_bounds)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    shuffle = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(train_y), generator=shuffle).split(64):
            optimizer.zero_grad()
            loss = loss_fn(model(train_x[0][batch], train_x[1][batch]), train_y[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        scores = model(*val_x).sigmoid().numpy()
    return model, scores


def fit(args):
    with np.load(cache_path(args.smoke), allow_pickle=False) as cache:
        train_y, val_y = (cache[f"{split}_label"] for split in ("train", "validation"))
        train_clinical, val_clinical = (cache[f"{split}_clinical"] for split in ("train", "validation"))
        scalers = {}
        train_x, val_x = [], []
        for field in ("image", "clinical"):
            train_values, val_values = (cache[f"{split}_{field}"] for split in ("train", "validation"))
            scaler = StandardScaler().fit(train_values)
            scalers[field] = {
                "mean": torch.from_numpy(scaler.mean_),
                "scale": torch.from_numpy(scaler.scale_),
            }
            train_x.append(torch.from_numpy(scaler.transform(train_values).astype(np.float32)))
            val_x.append(torch.from_numpy(scaler.transform(val_values).astype(np.float32)))

    labels = torch.tensor(train_y, dtype=torch.float32)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    epochs = 1 if args.smoke else args.epochs
    clinical_scores = fit_and_score(train_clinical, train_y, val_clinical)
    gate_bounds = BOUNDED_GATE if args.bounded else (0.0, 1.0)
    run_name = "bounded_fusion" if args.bounded else "adaptive_fusion"
    checkpoints = Path("outputs") / f"{run_name}_checkpoints"
    if not args.smoke:
        checkpoints.mkdir(parents=True, exist_ok=True)
    by_model = {"fixed_equal_weight": [], "adaptive_gate": []}
    per_seed = []
    for seed in seeds:
        row = {"seed": seed}
        for name, predictions in by_model.items():
            model, scores = train_head(
                train_x, labels, val_x, seed, name == "adaptive_gate", epochs, gate_bounds,
            )
            predictions.append(scores)
            row[name] = summarize(val_y, scores)
            if args.bounded and name == "adaptive_gate":
                with torch.inference_mode():
                    weight = model.retinal_weight(model.retinal(val_x[0]), model.clinical(val_x[1]))
                    weights = weight.flatten().numpy()
                row["retinal_gate_weights"] = {
                    "mean": float(weights.mean()),
                    "p05_median_p95": np.quantile(weights, [0.05, 0.5, 0.95]).tolist(),
                    "fraction_within_0_01_of_lower_bound": float(np.mean(weights <= gate_bounds[0] + 0.01)),
                    "fraction_within_0_01_of_upper_bound": float(np.mean(weights >= gate_bounds[1] - 0.01)),
                }
            if not args.smoke:
                torch.save(
                    {"model": model.state_dict(), "scalers": scalers, "seed": seed, "epochs": epochs,
                     "gate_bounds": model.gate_bounds},
                    checkpoints / f"{name}_{seed}.pt",
                )
        per_seed.append(row)
        print(f"Seed {seed}: fixed AUROC {row['fixed_equal_weight']['auroc']:.3f}, "
              f"adaptive AUROC {row['adaptive_gate']['auroc']:.3f}", flush=True)
    if args.smoke:
        print("Smoke check passed for both neural fusion models.")
        return

    scores = {name: np.mean(predictions, axis=0) for name, predictions in by_model.items()}
    scores["age_and_gender"] = clinical_scores
    adaptive = scores["adaptive_gate"]
    comparisons = {}
    for reference in ("fixed_equal_weight", "age_and_gender"):
        comparisons[f"adaptive_minus_{reference}"] = {
            "auroc_delta": summarize(val_y, adaptive)["auroc"] - summarize(val_y, scores[reference])["auroc"],
            "paired_stratified_bootstrap_95ci": paired_auc_difference(val_y, adaptive, scores[reference]),
        }
    results = {
        "endpoint": "Thickened CIMT",
        "encoder": "Frozen ResNet-50, ImageNet-1K V2, crop-only 224 px, mean across eyes",
        "fit": {"split": "train", "subjects": len(train_y), "epochs": epochs},
        "evaluation": {"split": "validation", "subjects": len(val_y)},
        "seeds": list(seeds),
        "adaptive_retinal_weight_bounds": list(gate_bounds),
        "per_seed": per_seed,
        "mean_seed_probability_models": {name: summarize(val_y, p) for name, p in scores.items()},
        "comparisons": comparisons,
    }
    destination = Path("results") / f"{run_name}_validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extractor = sub.add_parser("extract", help="Cache train and validation features.")
    extractor.add_argument("--metadata", type=Path, required=True)
    extractor.add_argument("--images", type=Path, required=True)
    extractor.add_argument("--batch-size", type=int, default=8)
    extractor.add_argument("--smoke", action="store_true")
    trainer = sub.add_parser("train", help="Fit both heads on the cached features.")
    trainer.add_argument("--epochs", type=int, default=30)
    trainer.add_argument("--smoke", action="store_true")
    trainer.add_argument("--bounded", action="store_true", help="Constrain the learned retinal weight to 0.20–0.80.")
    args = parser.parse_args()
    if args.command == "extract":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive.")
        extract(args)
    else:
        if args.epochs < 1:
            parser.error("--epochs must be positive.")
        if not cache_path(args.smoke).is_file():
            parser.error(f"{cache_path(args.smoke)} is missing. Run the corresponding extract command first.")
        fit(args)


if __name__ == "__main__":
    main()
