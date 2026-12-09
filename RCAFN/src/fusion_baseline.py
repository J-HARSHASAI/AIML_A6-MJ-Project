"""Compare fixed image-clinical concatenation with matched single-modality baselines."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import resnet50

from .bilateral import BilateralDataset
from .cohort import load_cohort
from .image_baseline import SIZE, WEIGHTS, encode_split, smoke_subset


def clinical_features(dataset, image_labels):
    # encode_split uses a sequential loader over this same patient list.
    if not np.array_equal(image_labels, [patient.label for patient in dataset.patients]):
        raise ValueError("Image labels are out of order relative to the cohort.")
    return np.asarray([(patient.age, patient.gender) for patient in dataset.patients])


def fit_and_score(train_x, train_y, val_x):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train_x, train_y)
    return model.predict_proba(val_x)[:, 1]


def summarize(labels, scores):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= 0.5, labels=[0, 1]).ravel()
    return {
        "auroc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "threshold": 0.5,
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def paired_auc_difference(labels, fusion_scores, clinical_scores):
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(1000):
        rows = np.concatenate((
            rng.choice(positives, size=len(positives), replace=True),
            rng.choice(negatives, size=len(negatives), replace=True),
        ))
        differences.append(
            roc_auc_score(labels[rows], fusion_scores[rows])
            - roc_auc_score(labels[rows], clinical_scores[rows])
        )
    return np.quantile(differences, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Check a few patients per split.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    cohort = load_cohort(args.metadata)
    train = BilateralDataset(cohort, args.images, "train", size=SIZE, use_clahe=False)
    val = BilateralDataset(cohort, args.images, "validation", size=SIZE, use_clahe=False)
    for dataset in (train, val):
        if {patient.label for patient in dataset.patients} != {0, 1}:
            parser.error("Training and validation must each contain both labels.")
        if args.smoke:
            smoke_subset(dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; preprocessing: crop", flush=True)
    encoder = resnet50(weights=WEIGHTS)
    encoder.fc = torch.nn.Identity()
    encoder.eval().to(device)
    print("Encoding training pairs", flush=True)
    train_img, train_y = encode_split(train, encoder, device, args.batch_size)
    print("Encoding validation pairs", flush=True)
    val_img, val_y = encode_split(val, encoder, device, args.batch_size)
    train_clin = clinical_features(train, train_y)
    val_clin = clinical_features(val, val_y)

    inputs = {
        "image_only": (train_img, val_img),
        "age_and_gender": (train_clin, val_clin),
        "fixed_concatenation": (
            np.column_stack((train_img, train_clin)),
            np.column_stack((val_img, val_clin)),
        ),
    }
    scores = {name: fit_and_score(train_x, train_y, val_x) for name, (train_x, val_x) in inputs.items()}
    if args.smoke:
        print(f"Smoke check passed: all three models, {len(train_y)} training and {len(val_y)} validation pairs.")
        return

    metrics = {name: summarize(val_y, values) for name, values in scores.items()}
    clinical = metrics["age_and_gender"]
    fusion = metrics["fixed_concatenation"]
    results = {
        "endpoint": "Thickened CIMT",
        "encoder": "Frozen ResNet-50, ImageNet-1K V2, mean across eyes",
        "image_size": SIZE,
        "image_preprocessing": "crop",
        "augmentation": "none",
        "classifier": "L2 logistic regression with training-fitted standardization",
        "fit": {"split": "train", "subjects": len(train_y)},
        "evaluation": {"split": "validation", "subjects": len(val_y)},
        "models": metrics,
        "fusion_minus_age_and_gender": {
            "auroc": fusion["auroc"] - clinical["auroc"],
            "average_precision": fusion["average_precision"] - clinical["average_precision"],
            "auroc_paired_stratified_bootstrap_95ci": paired_auc_difference(
                val_y, scores["fixed_concatenation"], scores["age_and_gender"]
            ),
        },
    }
    output = Path("results/fusion_crop_validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(results, indent=2) + "\n"
    output.write_text(content, encoding="utf-8")
    print(content, end="")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
