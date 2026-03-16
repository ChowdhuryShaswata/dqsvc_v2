from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dqsvc.paths import DATASETS_DIR, REPO_ROOT


@dataclass(frozen=True, slots=True)
class DatasetFiles:
    features: Path
    labels: Path


DATASET_FILES = {
    "carc": DatasetFiles(
        features=DATASETS_DIR / "CARC" / "carc_16comp_x.csv",
        labels=DATASETS_DIR / "CARC" / "carc_16comp_y.csv",
    ),
    "cyp2d6": DatasetFiles(
        features=DATASETS_DIR / "CYP2D6data" / "liver_16comp_x.csv",
        labels=DATASETS_DIR / "CYP2D6data" / "liver_16comp_y.csv",
    ),
    "dili": DatasetFiles(
        features=DATASETS_DIR / "DILIdatasets" / "dili_16comp_x.csv",
        labels=DATASETS_DIR / "DILIdatasets" / "dili_16comp_y.csv",
    ),
    "hia": DatasetFiles(
        features=DATASETS_DIR / "HIAdatasets" / "hia_16comp_x.csv",
        labels=DATASETS_DIR / "HIAdatasets" / "hia_16comp_y.csv",
    ),
}


def available_datasets() -> tuple[str, ...]:
    return tuple(sorted(DATASET_FILES))


def resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def resolve_dataset_files(
    *,
    dataset: str,
    features_file: str | Path | None = None,
    labels_file: str | Path | None = None,
) -> DatasetFiles:
    if features_file or labels_file:
        if not features_file or not labels_file:
            raise ValueError(
                "When overriding dataset paths, both features_file and labels_file are required."
            )
        return DatasetFiles(
            features=resolve_repo_path(features_file),
            labels=resolve_repo_path(labels_file),
        )

    try:
        return DATASET_FILES[dataset.lower()]
    except KeyError as exc:
        choices = ", ".join(available_datasets())
        raise ValueError(f"Unknown dataset '{dataset}'. Choose one of: {choices}.") from exc
