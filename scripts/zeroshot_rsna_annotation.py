"""Measure how well text-image similarity works as an annotator for RSNA chest X-rays.
Goal: is MedSigLIP necessary to use embeddings to annotate RSNA data? Hypothesis: SigLIP does not have 
training needed to accurately annotate the data given ground truth features that are very granular and use 
heavy medical jargon. 

For each model, compare cosine similarity of images with positive or negative presence of the metadata below with 
a text description of the features. Report AUROC and paired MedSigLIP - SigLIP difference.

    finding / finding_vs_normal   "lung opacity" etc.                label (all val / pneumonia vs Normal only)
    view                          "portable AP chest radiograph"     view_position == AP
    location                      right-lung vs left-lung phrase     side of the opacity, among one-sided pneumonia (box is on one side)
    bilateral                     "bilateral opacities" etc.         opacity on both sides, among pneumonia (boxes on both sides)
    negation                      "no lung opacity" etc.             label == 0 (AUROC below 0.5: the "no" is ignored)
    wording                       report vs everyday phrasing        label

"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_rsna_embeddings import DEFAULT_MODELS, NOT_NORMAL_CLASS, REPO_ROOT, sample  # noqa: E402

# (test, phrase). Location phrases are (right lung, left lung) pairs.
PHRASES = [
    ("finding", "lung opacity"),
    ("finding", "pneumonia"),
    ("finding", "airspace consolidation"),
    ("finding_vs_normal", "lung opacity"),
    ("finding_vs_normal", "pneumonia"),
    ("finding_vs_normal", "airspace consolidation"),
    ("view", "portable AP chest radiograph"),
    ("view", "anteroposterior chest x-ray taken at the bedside"),
    ("location", ("opacity in the right lung", "opacity in the left lung")),
    ("location", ("right lower lobe consolidation", "left lower lobe consolidation")),
    ("location", ("right-sided pneumonia", "left-sided pneumonia")),
    ("bilateral", "bilateral opacities"),
    ("bilateral", "opacities in both lungs"),
    ("bilateral", "bilateral pneumonia"),
    ("negation", "no lung opacity"),
    ("negation", "clear lungs"),
    ("negation", "no evidence of pneumonia"),
    ("wording", "patchy airspace consolidation"),
    ("wording", "focal consolidation"),
    ("wording", "cloudy white patches in the lungs"),
    ("wording", "hazy areas in the lungs"),
]


def opacity_side(boxes: list) -> str:
    """'right', 'left' or 'both' lungs. The patient's right lung is on the left of the image."""
    sides = {"right" if x + w / 2 < 512 else "left" for x, _, w, _ in boxes}
    return "both" if len(sides) == 2 else sides.pop()


def ground_truth(test: str, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(mask of patients included in the test, 0/1 truth for those patients)."""
    label = df["label"].values
    side = np.array([opacity_side(b) if b else "none" for b in df["boxes"]])
    if test in ("finding", "wording"):
        return np.ones(len(df), bool), label
    if test == "finding_vs_normal":
        keep = (df["class"] != NOT_NORMAL_CLASS).values
        return keep, label[keep]
    if test == "view":
        return np.ones(len(df), bool), (df["view_position"].values == "AP").astype(int)
    if test == "location":
        keep = np.isin(side, ["right", "left"])
        return keep, (side[keep] == "right").astype(int)
    if test == "bilateral":
        keep = label == 1
        return keep, (side[keep] == "both").astype(int)
    if test == "negation":
        return np.ones(len(df), bool), 1 - label
    raise ValueError(test)


def load_cached(model_name: str, df: pd.DataFrame, name: str, cache_dir: Path) -> np.ndarray:
    stem = cache_dir / f"rsna_{model_name.replace('/', '__')}_{name}"
    if json.loads(stem.with_suffix(".ids.json").read_text()) != df["patient_id"].tolist():
        raise ValueError(f"{stem}.npy was computed for different patients than this sample")
    return np.load(stem.with_suffix(".npy"))


@torch.no_grad()
def text_scorer(model_name: str, phrases: list[str]) -> tuple[dict[str, np.ndarray], float, float]:
    """Normalized text embeddings per phrase, plus the model's logit scale (exponentiated) and bias."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    max_length = AutoConfig.from_pretrained(model_name).text_config.max_position_embeddings
    # SigLIP models were trained on text padded to max_length; other padding gives worse embeddings.
    tokens = tokenizer(phrases, padding="max_length", max_length=max_length, truncation=True, return_tensors="pt")
    emb = model.get_text_features(**tokens).pooler_output
    emb = torch.nn.functional.normalize(emb.float(), dim=-1).numpy()
    return dict(zip(phrases, emb)), model.logit_scale.exp().item(), model.logit_bias.item()


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return thresholds[np.argmax(f1[:-1])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", type=Path, default=REPO_ROOT / "rsna_data")
    parser.add_argument("--n_train", type=int, default=2000, help="Must match the cached train sample")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--cache_dir", type=Path, default=REPO_ROOT / "emb_cache")
    parser.add_argument("--out_csv", type=Path, default=REPO_ROOT / "results" / "rsna_zeroshot_annotation.csv")
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train = sample(pd.read_json(args.data_dir / "rsna-pneumonia-train-22684.json", lines=True), args.n_train, args.seed)
    val = pd.read_json(args.data_dir / "rsna-pneumonia-val-2K.json", lines=True)
    all_phrases = sorted({p for _, ph in PHRASES for p in (ph if isinstance(ph, tuple) else (ph,))})

    # scores[(test, phrase label, model)] = (train scores, val scores, val scores on the model's own yes/no scale)
    scores = {}
    for m in args.models:
        train_img = load_cached(m, train, f"train_n{len(train)}_seed{args.seed}", args.cache_dir)
        val_img = load_cached(m, val, f"val_n{len(val)}", args.cache_dir)
        text_emb, scale, bias = text_scorer(m, all_phrases)
        for test, phrase in PHRASES:
            if isinstance(phrase, tuple):  # Right minus left; the model's own call is "right" if positive
                right, left = text_emb[phrase[0]], text_emb[phrase[1]]
                tr, va = train_img @ (right - left), val_img @ (right - left)
                label, own = f"{phrase[0]} | vs | {phrase[1]}", va * scale
            else:
                tr, va = train_img @ text_emb[phrase], val_img @ text_emb[phrase]
                label, own = phrase, va * scale + bias  # Logit; probability > 0.5 when positive
            scores[(test, label, m)] = (tr, va, own)

    rng = np.random.default_rng(args.seed)
    rows, summary = [], []
    for test in dict.fromkeys(t for t, _ in PHRASES):
        keep_tr, y_tr = ground_truth(test, train)
        keep_va, y_va = ground_truth(test, val)
        keys = [k for k in scores if k[0] == test]

        # The same bootstrap draws of val patients for every phrase and model in this test.
        draws = []
        while len(draws) < args.n_bootstrap:
            idx = rng.integers(0, len(y_va), len(y_va))
            if y_va[idx].min() != y_va[idx].max():
                draws.append(idx)
        boot = {k: np.array([roc_auc_score(y_va[i], scores[k][1][keep_va][i]) for i in draws]) for k in keys}

        for k in keys:
            tr, va, own = (s[keep] for s, keep in zip(scores[k], (keep_tr, keep_va, keep_va)))
            threshold = best_f1_threshold(y_tr, tr)
            rows.append({
                "test": test, "phrase": k[1], "model": k[2], "n_val": len(y_va), "true_rate": round(y_va.mean(), 3),
                "auroc": roc_auc_score(y_va, va), "ci_low": np.percentile(boot[k], 2.5), "ci_high": np.percentile(boot[k], 97.5),
                "own_yes_rate": (own > 0).mean(), "f1_train_threshold": f1_score(y_va, va >= threshold),
            })

        mean_boot = {m: np.mean([boot[k] for k in keys if k[2] == m], axis=0) for m in args.models}
        mean_point = {m: np.mean([r["auroc"] for r in rows if r["test"] == test and r["model"] == m]) for m in args.models}
        entry = {"test": test, "n_val": len(y_va)}
        for m in args.models:
            entry[m] = f"{mean_point[m]:.3f} [{np.percentile(mean_boot[m], 2.5):.3f}, {np.percentile(mean_boot[m], 97.5):.3f}]"
        if len(args.models) == 2:
            first, second = args.models
            diff = mean_boot[second] - mean_boot[first]
            entry["difference (2nd - 1st)"] = (
                f"{mean_point[second] - mean_point[first]:+.3f} [{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]"
            )
        summary.append(entry)

    results = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_csv, index=False)

    pd.set_option("display.width", 250)
    display = results.assign(
        model=results["model"].str.split("/").str[-1],
        auroc=[f"{r.auroc:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]" for r in results.itertuples()],
    ).round(3)
    print(display[["test", "phrase", "model", "n_val", "true_rate", "auroc", "own_yes_rate", "f1_train_threshold"]].to_string(index=False))
    print("\nMean AUROC per test [95% CI]:")
    print(pd.DataFrame(summary).rename(columns=lambda c: c.split("/")[-1]).to_string(index=False))
    print(f"\nSaved: {args.out_csv}")


if __name__ == "__main__":
    main()
