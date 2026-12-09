"""Indexable bilateral dataset compatible with a PyTorch DataLoader."""
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocess import augment_pair, preprocess


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


class BilateralDataset:
    def __init__(self, cohort, image_dir, split, size=512, use_clahe=True, augment=False):
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if augment and split != "train":
            raise ValueError("Augmentation is only available for training.")
        self.patients = [patient for patient in cohort if patient.split == split]
        self.image_dir = Path(image_dir)
        self.size = size
        self.use_clahe = use_clahe
        self.augment = augment

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, index):
        patient = self.patients[index]
        left = preprocess(load_rgb(self.image_dir / patient.left_eye), self.size, self.use_clahe)
        right = preprocess(load_rgb(self.image_dir / patient.right_eye), self.size, self.use_clahe)
        if self.augment:
            left, right = augment_pair(left, right, np.random)
        return {
            "left": left.transpose(2, 0, 1).astype(np.float32) / 255.0,
            "right": right.transpose(2, 0, 1).astype(np.float32) / 255.0,
            "age": np.float32(patient.age),
            "gender": patient.gender,
            "label": patient.label,
            "patient_id": patient.patient_id,
        }
