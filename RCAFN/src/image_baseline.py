"""Patient-level image baseline for RCAFN using frozen ResNet-50 features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from .bilateral import BilateralDataset
from .cohort import load_cohort


SIZE = 224
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


def encode_split(dataset, encoder, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    transforms = WEIGHTS.transforms()
    # The bilateral loader already scales pixels and resizes the full fundus
    # field. Use the weight-specific normalization without a center crop.
    mean = torch.tensor(transforms.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(transforms.std, device=device).view(1, 3, 1, 1)
    features, labels = [], []
    with torch.inference_mode():
        for index, batch in enumerate(loader, start=1):
            eyes = torch.cat((batch["left"], batch["right"]), dim=0).to(device)
            left, right = encoder((eyes - mean) / std).chunk(2)
            features.append(((left + right) / 2).cpu().numpy())
            labels.append(batch["label"].numpy())
            if index == len(loader) or index % 25 == 0:
                print(f"  {index}/{len(loader)} batches", flush=True)
    return np.concatenate(features), np.concatenate(labels)


def smoke_subset(dataset):
    selected = []
    for label in (0, 1):
        selected.extend([p for p in dataset.patients if p.label == label][:4])
    dataset.patients = selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--variant", choices=("crop", "clahe"), default="crop")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Check eight patients per split.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    cohort = load_cohort(args.metadata)
    train = BilateralDataset(cohort, args.images, "train", size=SIZE, use_clahe=args.variant == "clahe")
    val = BilateralDataset(cohort, args.images, "validation", size=SIZE, use_clahe=args.variant == "clahe")
    for split in (train, val):
        if {patient.label for patient in split.patients} != {0, 1}:
            parser.error("Training and validation must each contain both labels.")
        if args.smoke:
            smoke_subset(split)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; preprocessing: {args.variant}", flush=True)
    encoder = resnet50(weights=WEIGHTS)
    encoder.fc = torch.nn.Identity()
    encoder.eval().to(device)

    print("Encoding training pairs", flush=True)
    train_x, train_y = encode_split(train, encoder, device, args.batch_size)
    print("Encoding validation pairs", flush=True)
    val_x, val_y = encode_split(val, encoder, device, args.batch_size)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(val_x)[:, 1]
    if args.smoke:
        print(f"Smoke check passed: {len(train_y)} training and {len(val_y)} validation pairs.")
        return

    tn, fp, fn, tp = confusion_matrix(val_y, probabilities >= 0.5, labels=[0, 1]).ravel()
    results = {
        "endpoint": "Thickened CIMT",
        "encoder": "Frozen ResNet-50, ImageNet-1K V2",
        "pooling": "mean across left and right eyes",
        "classifier": "logistic regression with training-fitted standardization",
        "size": SIZE,
        "preprocessing": args.variant,
        "augmentation": "none",
        "fit": {"split": "train", "subjects": len(train_y)},
        "evaluation": {"split": "validation", "subjects": len(val_y)},
        "auroc": roc_auc_score(val_y, probabilities),
        "average_precision": average_precision_score(val_y, probabilities),
        "threshold": 0.5,
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
    }
    out = Path("results") / f"image_{args.variant}_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(results, indent=2) + "\n"
    out.write_text(content, encoding="utf-8")
    print(content, end="")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
