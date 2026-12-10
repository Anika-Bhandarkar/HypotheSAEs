""" We want to understand whether a specialized image embedding model is needed to run HypotheSAE on a pneumonia classification task. 

This script compares image embedding models on the RSNA pneumonia datasets. It takes a stratified sample of 4,000 train scans and uses 2000 val scans and embeds each of them. 
Then, fit a probe for each model and for each task: Pneumonia v.s. normal (drops abnormal scans) and pneumonia v.s. every other patient and report AUROC on val. 

A reference row reporting raw AUROC from view position alone is reported, since that appears to be a major confound in the data. 
"""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent
NOT_NORMAL_CLASS = "No Lung Opacity / Not Normal"
DEFAULT_MODELS = ["google/siglip-so400m-patch14-384", "google/medsiglip-448"]


def sample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Sample n scans from the dataset, stratifying by class. Keep everything for n=None or too-large n."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    picked, _ = train_test_split(df, train_size=n, stratify=df["class"], random_state=seed)
    return picked.reset_index(drop=True)


@torch.no_grad()
def embed_images(model_name: str, paths: list[str], device: str, batch_size: int) -> np.ndarray:
    """Pooled image embeddings, L2-normalized, one row per path."""
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    chunks = []
    for start in tqdm(range(0, len(paths), batch_size), desc=model_name.split("/")[-1]):
        images = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
        pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        out = model.get_image_features(pixel_values=pixel_values)
        features = out if isinstance(out, torch.Tensor) else out.pooler_output
        chunks.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy())

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return np.concatenate(chunks)


def cached_embeddings(model_name: str, df: pd.DataFrame, name: str, args: argparse.Namespace) -> np.ndarray:
    """Load embeddings for df's patients from the cache, or compute and save them."""
    stem = args.cache_dir / f"rsna_{model_name.replace('/', '__')}_{name}"
    npy_path, ids_path = stem.with_suffix(".npy"), stem.with_suffix(".ids.json")
    ids = df["patient_id"].tolist()

    if npy_path.exists() and ids_path.exists():
        if json.loads(ids_path.read_text()) != ids:
            raise ValueError(f"{npy_path} was computed for different patients; delete it or change the sample")
        print(f"Loaded cached embeddings: {npy_path}")
        return np.load(npy_path)

    emb = embed_images(model_name, df["image_path"].tolist(), args.device, args.batch_size)
    if emb.shape[0] != len(ids) or not np.isfinite(emb).all():
        raise ValueError(f"{model_name} returned {emb.shape} embeddings with non-finite values or the wrong row count")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, emb)
    ids_path.write_text(json.dumps(ids))
    print(f"Saved {emb.shape} embeddings: {npy_path}")
    return emb


def fit_probe(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, seed: int) -> np.ndarray:
    """Standardize, fit L2 logistic regression with CV-chosen strength, and return val probabilities."""
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(
            Cs=10,
            l1_ratios=(0.0,),
            cv=StratifiedKFold(5, shuffle=True, random_state=seed),
            scoring="roc_auc",
            max_iter=5000,
            n_jobs=-1,
            use_legacy_attributes=False,
        ),
    )
    probe.fit(X_train, y_train)
    return probe.predict_proba(X_val)[:, 1]


def bootstrap_aucs(y: np.ndarray, scores: dict[str, np.ndarray], n_bootstrap: int, seed: int) -> dict[str, np.ndarray]:
    """AUROC of every score on the same bootstrap draws of val patients."""
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in scores}
    while len(next(iter(draws.values()))) < n_bootstrap:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():  # A draw with one class has no AUROC
            continue
        for name, s in scores.items():
            draws[name].append(roc_auc_score(y[idx], s[idx]))
    return {name: np.array(v) for name, v in draws.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", type=Path, default=REPO_ROOT / "rsna_data")
    parser.add_argument("--n_train", type=int, default=4000, help="Train patients to sample (before dropping Not Normal)")
    parser.add_argument("--n_val", type=int, default=None, help="Val patients to sample; default all (for smoke tests)")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--cache_dir", type=Path, default=REPO_ROOT / "emb_cache")
    parser.add_argument("--out_csv", type=Path, default=REPO_ROOT / "results" / "rsna_embedding_probe.csv")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train = sample(pd.read_json(args.data_dir / "rsna-pneumonia-train-22684.json", lines=True), args.n_train, args.seed)
    val = sample(pd.read_json(args.data_dir / "rsna-pneumonia-val-2K.json", lines=True), args.n_val, args.seed)
    train_name = f"train_n{len(train)}_seed{args.seed}"
    val_name = f"val_n{len(val)}" + ("" if args.n_val is None else f"_seed{args.seed}")

    embeddings = {
        m: (cached_embeddings(m, train, train_name, args), cached_embeddings(m, val, val_name, args)) for m in args.models
    }

    rows = []
    for task in ("vs_normal", "vs_all"):
        keep_train = (train["class"] != NOT_NORMAL_CLASS).values if task == "vs_normal" else np.ones(len(train), bool)
        keep_val = (val["class"] != NOT_NORMAL_CLASS).values if task == "vs_normal" else np.ones(len(val), bool)
        y_train, y_val = train["label"].values[keep_train], val["label"].values[keep_val]

        scores = {"view position only (AP=1)": (val["view_position"].values[keep_val] == "AP").astype(float)}
        for m, (X_train, X_val) in embeddings.items():
            print(f"Fitting probe: {task}, {m}")
            scores[m] = fit_probe(X_train[keep_train], y_train, X_val[keep_val], args.seed)

        boot = bootstrap_aucs(y_val, scores, args.n_bootstrap, args.seed)
        point = {name: roc_auc_score(y_val, s) for name, s in scores.items()}
        if len(args.models) == 2:
            first, second = args.models
            diff_name = f"{second} - {first}"
            point[diff_name] = point[second] - point[first]
            boot[diff_name] = boot[second] - boot[first]

        for name, auc in point.items():
            low, high = np.percentile(boot[name], [2.5, 97.5])
            rows.append({
                "task": task, "row": name, "n_train": len(y_train), "n_val": len(y_val),
                "val_pos_rate": round(y_val.mean(), 3), "auroc": auc, "ci_low": low, "ci_high": high,
            })

    results = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_csv, index=False)

    display = results.copy()
    display["val AUROC [95% CI]"] = [
        f"{r.auroc:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" if " - " in r.row else f"{r.auroc:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"
        for r in results.itertuples()
    ]
    print()
    print(display[["task", "row", "n_train", "n_val", "val_pos_rate", "val AUROC [95% CI]"]].to_string(index=False))
    print(f"\nSaved: {args.out_csv}")


if __name__ == "__main__":
    main()
