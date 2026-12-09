"""Fine-tune ResNet-50 layer4 and compare frozen and tuned retinal features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from .adaptive_fusion import SEEDS, cache_path, train_head
from .bilateral import BilateralDataset
from .cohort import load_cohort
from .fusion_baseline import clinical_features, fit_and_score, paired_auc_difference, summarize
from .image_baseline import SIZE, WEIGHTS, encode_split, smoke_subset


def load_frozen(train, validation):
    with np.load(cache_path(smoke=False), allow_pickle=False) as cached:
        frozen = []
        for name, dataset in (("train", train), ("validation", validation)):
            labels = cached[f"{name}_label"]
            if not np.array_equal(cached[f"{name}_clinical"], clinical_features(dataset, labels)):
                raise ValueError(f"Frozen cache does not match the current {name} cohort order.")
            frozen.append(cached[f"{name}_image"])
    return frozen


def tune(encoder, dataset, device, batch_size, epochs):
    encoder.requires_grad_(False)
    encoder.layer4.requires_grad_(True)
    # Keep the pretrained BatchNorm running statistics fixed at small batch sizes.
    encoder.eval()
    head = nn.Linear(encoder.layer4[-1].conv3.out_channels, 1).to(device)
    optimizer = torch.optim.AdamW([
        {"params": encoder.layer4.parameters(), "lr": 1e-5},
        {"params": head.parameters(), "lr": 1e-3},
    ], weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(SEEDS[0])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    transform = WEIGHTS.transforms()
    mean = torch.tensor(transform.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(transform.std, device=device).view(1, 3, 1, 1)

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for index, batch in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            eyes = torch.cat((batch["left"], batch["right"]), dim=0).to(device)
            left, right = encoder((eyes - mean) / std).chunk(2)
            labels = batch["label"].to(device=device, dtype=torch.float32)
            logits = head((left + right) / 2).squeeze(1)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            if index == len(loader) or index % 25 == 0:
                print(f"Epoch {epoch}/{epochs}: {index}/{len(loader)} batches", flush=True)
        print(f"  Training loss: {total_loss / len(dataset):.4f}", flush=True)


def standardize(train, validation):
    scaler = StandardScaler().fit(train)
    return [torch.from_numpy(scaler.transform(x).astype(np.float32)) for x in (train, validation)]


def downstream(train_image, val_image, train_y, clinical, val_clinical):
    train_scaled, val_scaled = standardize(train_image, val_image)
    y = torch.tensor(train_y, dtype=torch.float32)
    per_seed = []
    for seed in SEEDS:
        _, scores = train_head(
            [train_scaled, clinical], y, [val_scaled, val_clinical],
            seed=seed, adaptive=False, epochs=30,
        )
        per_seed.append(scores)
    return {
        "image_only": fit_and_score(train_image, train_y, val_image),
        "fixed_fusion": np.mean(per_seed, axis=0),
    }, per_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3, help="Layer4 fine-tuning epochs.")
    parser.add_argument("--smoke", action="store_true", help="Train one epoch on up to eight training pairs.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")

    cohort = load_cohort(args.metadata)
    train = BilateralDataset(cohort, args.images, "train", size=SIZE, use_clahe=False)
    validation = BilateralDataset(cohort, args.images, "validation", size=SIZE, use_clahe=False)
    for dataset in (train, validation):
        if {patient.label for patient in dataset.patients} != {0, 1}:
            parser.error("Training and validation must each contain both labels.")
        if args.smoke:
            smoke_subset(dataset)
    if not args.smoke and not cache_path(smoke=False).is_file():
        parser.error("outputs/crop_features.npz is missing. Run the adaptive_fusion extract command first.")
    if not args.smoke:
        frozen_train, frozen_val = load_frozen(train, validation)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; layer4 fine-tuning on {len(train)} training patients.", flush=True)
    torch.manual_seed(SEEDS[0])
    encoder = resnet50(weights=WEIGHTS).to(device)
    encoder.fc = nn.Identity()
    tune(encoder, train, device, args.batch_size, 1 if args.smoke else args.epochs)
    if args.smoke:
        features, labels = encode_split(validation, encoder, device, args.batch_size)
        if not np.isfinite(features).all():
            raise ValueError("Fine-tuning produced non-finite feature values.")
        print(f"Smoke check passed: updated layer4 and encoded {len(labels)} validation pairs.")
        return

    encoder.requires_grad_(False)
    print("Extracting fine-tuned training features", flush=True)
    tuned_train, train_y = encode_split(train, encoder, device, args.batch_size)
    print("Extracting fine-tuned validation features", flush=True)
    tuned_val, val_y = encode_split(validation, encoder, device, args.batch_size)
    train_clin, val_clin = clinical_features(train, train_y), clinical_features(validation, val_y)
    train_clin_scaled, val_clin_scaled = standardize(train_clin, val_clin)
    scores = {"age_and_gender": fit_and_score(train_clin, train_y, val_clin)}
    per_seed = {}
    for name, (train_x, val_x) in {
        "frozen": (frozen_train, frozen_val),
        "fine_tuned": (tuned_train, tuned_val),
    }.items():
        print(f"Fitting matched classifiers for {name} features", flush=True)
        results, seed_scores = downstream(train_x, val_x, train_y, train_clin_scaled, val_clin_scaled)
        scores.update({f"{name}_{model}": prediction for model, prediction in results.items()})
        per_seed[name] = [
            {"seed": seed, **summarize(val_y, prediction)}
            for seed, prediction in zip(SEEDS, seed_scores)
        ]

    metrics = {name: summarize(val_y, prediction) for name, prediction in scores.items()}
    comparisons = {}
    for candidate, reference in (
        ("fine_tuned_image_only", "frozen_image_only"),
        ("fine_tuned_fixed_fusion", "frozen_fixed_fusion"),
        ("fine_tuned_fixed_fusion", "age_and_gender"),
    ):
        comparisons[f"{candidate}_minus_{reference}"] = {
            "auroc_delta": metrics[candidate]["auroc"] - metrics[reference]["auroc"],
            "paired_stratified_bootstrap_95ci": paired_auc_difference(
                val_y, scores[candidate], scores[reference],
            ),
        }

    checkpoint = Path("outputs/finetuned_resnet50_layer4.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"layer4": encoder.layer4.cpu().state_dict(), "weights": WEIGHTS.name,
                "seed": SEEDS[0], "epochs": args.epochs, "image_size": SIZE}, checkpoint)
    output = Path("results/finetuned_encoder_validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "endpoint": "Thickened CIMT",
        "preprocessing": "crop only, 224 px",
        "fit": {"split": "train", "subjects": len(train_y), "layer4_epochs": args.epochs,
                "encoder_seeds": [SEEDS[0]], "layer4_learning_rate": 1e-5},
        "evaluation": {"split": "validation", "subjects": len(val_y)},
        "models": metrics,
        "fixed_fusion_per_seed": per_seed,
        "comparisons": comparisons,
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, summary in metrics.items():
        print(f"{name}: AUROC {summary['auroc']:.4f}")
    print(f"Saved {output} and {checkpoint}")


if __name__ == "__main__":
    main()
