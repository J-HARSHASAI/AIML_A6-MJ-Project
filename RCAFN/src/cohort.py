"""Read one bilateral record per patient from the China-Fundus-CIMT release."""
from dataclasses import dataclass
import json
import math

SPLITS = {1: "train", 2: "validation", 3: "test"}


@dataclass(frozen=True)
class Patient:
    patient_id: str
    split: str
    left_eye: str
    right_eye: str
    age: float
    gender: int
    label: int


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate metadata key: {key}")
        result[key] = value
    return result


def load_cohort(path):
    with open(path, encoding="utf-8-sig") as handle:
        records = json.load(handle, object_pairs_hook=unique_keys)
    if not isinstance(records, dict) or not records:
        raise ValueError("Expected a nonempty JSON object keyed by patient ID.")

    patients = []
    for patient_id, record in records.items():
        left, right = record["left_eye"], record["right_eye"]
        if "/" in patient_id or "\\" in patient_id or (left, right) != (
            f"{patient_id}_L.png", f"{patient_id}_R.png",
        ):
            raise ValueError(f"Invalid bilateral image filenames for {patient_id}")
        group, gender, label = map(float, (record["group"], record["gender"], record["label"]))
        age = float(record["True_age"])
        if group not in SPLITS or gender not in (0, 1) or label not in (0, 1):
            raise ValueError(f"Invalid split, gender, or class code for {patient_id}")
        if not math.isfinite(age) or not 0 <= age <= 120:
            raise ValueError(f"Invalid age for {patient_id}")
        patients.append(Patient(patient_id, SPLITS[group], left, right, age, int(gender), int(label)))
    return patients
