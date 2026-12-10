"""Reshape the RSNA Pneumonia Detection chest X-ray data into JSONL files that fit the HypotheSAEs schema.

Input: the RSNA folder, containing
    stage2_train_metadata.csv   one row per opacity bounding box (or one row for patients with none):
                                patientId, x, y, width, height, Target, class, age, sex, modality, position
    Training/Images/{patientId}.png and Training/Masks/{patientId}.png

    This is the expected format that comes from a download of the dataset at https://www.kaggle.com/datasets/iamtapendu/rsna-pneumonia-processed-dataset?resource=download

Test metadata has dummy predictions, so it is dropped from the dataset we use. 

Output: JSONL files with one row per patient (one image each):
    patient_id, label (1 = pneumonia, 0 = not), class, image_path, mask_path, boxes ([x, y, width, height] per box),
    n_boxes, age, sex, view_position (AP or PA)
image_path plays the role of the text column: it is what gets embedded, and what the interpreter and
annotator look at.

Patients are split into train/val/holdout, stratified by class so each split keeps the same mix of
Lung Opacity / Normal / No Lung Opacity - Not Normal. With --negatives normal, patients labelled
"No Lung Opacity / Not Normal" are dropped, so the classification task becomes Pneumonia v.s. Normal 
instead of Pneumonia v.s. everything else; a slightly easier task.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_llm_idiosyncrasy_data import size_tag, write_jsonl  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
POSITIVE_CLASS = "Lung Opacity"
NOT_NORMAL_CLASS = "No Lung Opacity / Not Normal"
PATIENT_COLUMNS = ["Target", "class", "age", "sex", "modality", "position"]


def load_patients(rsna_dir: Path) -> pd.DataFrame:
    """Collapse the per-box metadata to one row per patient, checking that it is consistent."""
    meta = pd.read_csv(rsna_dir / "stage2_train_metadata.csv")

    # Every per-patient column should take a single value across a patient's box rows.
    n_values = meta.groupby("patientId")[PATIENT_COLUMNS].nunique(dropna=False)
    inconsistent = n_values[(n_values > 1).any(axis=1)]
    if len(inconsistent):
        raise ValueError(f"{len(inconsistent)} patients have conflicting metadata across rows (first: {inconsistent.index[0]})")

    has_box = meta[["x", "y", "width", "height"]].notna().all(axis=1)
    partial_box = meta[["x", "y", "width", "height"]].notna().any(axis=1) & ~has_box
    if partial_box.any():
        raise ValueError(f"{partial_box.sum()} rows have only some bounding box coordinates")

    boxes = (
        meta[has_box]
        .groupby("patientId")[["x", "y", "width", "height"]]
        .apply(lambda df: df.astype(float).values.tolist())
        .rename("boxes")
    )
    patients = meta.groupby("patientId")[PATIENT_COLUMNS].first().join(boxes)
    patients["boxes"] = patients["boxes"].apply(lambda b: b if isinstance(b, list) else [])
    patients["n_boxes"] = patients["boxes"].apply(len)

    # Target, class and boxes should all agree on who has pneumonia.
    positive_by_class = patients["class"] == POSITIVE_CLASS
    if not ((patients["Target"] == 1) == positive_by_class).all():
        raise ValueError("Target and class disagree for some patients")
    if not ((patients["n_boxes"] > 0) == positive_by_class).all():
        raise ValueError("Some patients have boxes without pneumonia, or pneumonia without boxes")
    return patients


def attach_paths(patients: pd.DataFrame, rsna_dir: Path) -> pd.DataFrame:
    """Add absolute image and mask paths, checking every patient has both files."""
    image_dir, mask_dir = rsna_dir / "Training" / "Images", rsna_dir / "Training" / "Masks"
    images = {p.stem for p in image_dir.glob("*.png")}
    masks = {p.stem for p in mask_dir.glob("*.png")}
    ids = set(patients.index)

    missing_images, missing_masks = ids - images, ids - masks
    if missing_images or missing_masks:
        raise ValueError(f"{len(missing_images)} patients have no image and {len(missing_masks)} have no mask in {rsna_dir}")
    extra = images - ids
    if extra:
        print(f"Warning: {len(extra)} images in {image_dir} have no metadata and are skipped")

    patients = patients.copy()
    patients["image_path"] = [str(image_dir / f"{pid}.png") for pid in patients.index]
    patients["mask_path"] = [str(mask_dir / f"{pid}.png") for pid in patients.index]
    return patients


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rsna_dir", type=Path, default=Path("~/Downloads/rsna"))
    parser.add_argument("--out_dir", type=Path, default=REPO_ROOT / "rsna_data")
    parser.add_argument("--n_val", type=int, default=2000, help="Patients in val (before --negatives filtering)")
    parser.add_argument("--n_holdout", type=int, default=2000, help="Patients in holdout (before --negatives filtering)")
    parser.add_argument(
        "--negatives",
        choices=["all", "normal"],
        default="all",
        help="all: pneumonia vs every other patient; normal: pneumonia vs Normal only",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rsna_dir = args.rsna_dir.expanduser().resolve()
    patients = attach_paths(load_patients(rsna_dir), rsna_dir)

    implausible_age = (patients["age"] > 110).sum()
    if implausible_age:
        print(f"Warning: {implausible_age} patients have an age over 110 (kept as is)")

    # Stratified split by patient: holdout first, then val from the rest.
    rest, holdout = train_test_split(
        patients, test_size=args.n_holdout, stratify=patients["class"], random_state=args.seed
    )
    train, val = train_test_split(rest, test_size=args.n_val, stratify=rest["class"], random_state=args.seed)

    file_prefix = "rsna-pneumonia" if args.negatives == "all" else "rsna-pneumonia-vs-normal"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, df in (("train", train), ("val", val), ("holdout", holdout)):
        if args.negatives == "normal":
            df = df[df["class"] != NOT_NORMAL_CLASS]
        rows = [
            {
                "patient_id": pid,
                "label": int(r["Target"]),
                "class": r["class"],
                "image_path": r["image_path"],
                "mask_path": r["mask_path"],
                "boxes": r["boxes"],
                "n_boxes": int(r["n_boxes"]),
                "age": int(r["age"]),
                "sex": r["sex"],
                "view_position": r["position"],
            }
            for pid, r in df.iterrows()
        ]
        out_path = args.out_dir / f"{file_prefix}-{split}-{size_tag(len(rows))}.json"
        write_jsonl(rows, out_path)
        n_pos = sum(r["label"] for r in rows)
        share_ap = sum(r["view_position"] == "AP" for r in rows) / len(rows)
        print(
            f"{split:8s} {len(rows):6d} patients ({n_pos} pneumonia, {n_pos / len(rows):.1%}; "
            f"{share_ap:.0%} AP): {out_path}"
        )


if __name__ == "__main__":
    main()
