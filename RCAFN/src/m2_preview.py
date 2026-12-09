"""Save a paired-eye grid comparing raw, cropped, and CLAHE images."""
import argparse
from pathlib import Path
import random

import matplotlib.pyplot as plt

from .bilateral import load_rgb
from .cohort import load_cohort
from .preprocess import preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/m2_preview.png"))
    args = parser.parse_args()
    cohort = load_cohort(args.metadata)
    rng = random.Random(42)
    samples = []
    for label in (0, 1):
        eligible = [patient for patient in cohort if patient.split == "train" and patient.label == label]
        if len(eligible) < 3:
            raise ValueError(f"Expected at least three training records for label {label}.")
        samples.extend(rng.sample(sorted(eligible, key=lambda p: p.patient_id), 3))

    fig, axes = plt.subplots(len(samples), 6, figsize=(13, 2.1 * len(samples)))
    headings = ("Left raw", "Left crop", "Left CLAHE", "Right raw", "Right crop", "Right CLAHE")
    for index, (row, patient) in enumerate(zip(axes, samples), start=1):
        for offset, filename in ((0, patient.left_eye), (3, patient.right_eye)):
            raw = load_rgb(args.images / filename)
            row[offset].imshow(raw)
            for axis, clahe in zip(row[offset+1:offset+3], (False, True)):
                try:
                    axis.imshow(preprocess(raw, use_clahe=clahe))
                except ValueError as error:
                    axis.text(0.5, 0.5, "Manual check", ha="center", va="center")
                    print(f"Sample {index}, {'left' if offset == 0 else 'right'} eye: {error}")
        row[0].set_ylabel(f"{index} · {'Thickened' if patient.label else 'Normal'}")
        for axis, heading in zip(row, headings):
            axis.set_xticks([])
            axis.set_yticks([])
            if index == 1:
                axis.set_title(heading)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
