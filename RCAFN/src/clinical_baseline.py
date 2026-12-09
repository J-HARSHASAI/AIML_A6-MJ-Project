"""Validation-only logistic reference models for the clinical features."""
import argparse
import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cohort import load_cohort


def evaluate(train, validation, features):
    train_x = [[getattr(patient, field) for field in features] for patient in train]
    val_x = [[getattr(patient, field) for field in features] for patient in validation]
    train_y = [patient.label for patient in train]
    val_y = [patient.label for patient in validation]
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(val_x)[:, 1]
    tn, fp, fn, tp = confusion_matrix(val_y, probabilities >= 0.5, labels=[0, 1]).ravel()
    return {
        "features": features,
        "auroc": roc_auc_score(val_y, probabilities),
        "average_precision": average_precision_score(val_y, probabilities),
        "threshold": 0.5,
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/clinical_validation.json"))
    args = parser.parse_args()
    cohort = load_cohort(args.metadata)
    train = [patient for patient in cohort if patient.split == "train"]
    val = [patient for patient in cohort if patient.split == "validation"]
    if any({patient.label for patient in split} != {0, 1} for split in (train, val)):
        raise ValueError("Training and validation must each contain both labels.")
    results = {
        "endpoint": "Thickened CIMT (release label 1)",
        "fit": {"split": "train", "subjects": len(train)},
        "evaluation": {"split": "validation", "subjects": len(val)},
        "models": {
            "age_only": evaluate(train, val, ["age"]),
            "age_and_gender": evaluate(train, val, ["age", "gender"]),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(results, indent=2) + "\n"
    args.output.write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
