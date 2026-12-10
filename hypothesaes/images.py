"""Image versions of the HypotheSAEs pipeline steps that touch raw examples.

Images are passed around as file paths wherever the text pipeline passes texts, so SAE training and
neuron selection are unchanged. What changes:
    embeddings      get_image_embeddings: pooled image embeddings from a Hugging Face image-text model
    interpretation  ImageNeuronInterpreter: sends top- and zero-activating images to a vision LLM
    annotation      annotate_images: asks a vision LLM whether one image shows a property
    glue            interpret_image_sae / generate_image_hypotheses / evaluate_image_hypotheses mirror the
                    functions of the same names (without "image") in quickstart.py
    comparison      similarity_fidelity / similarity_annotations / annotation_agreement decide which images show
                    a hypothesis by text-image similarity in the embedding model's own space, instead of an LLM
Nothing in the existing modules is modified; this file reuses their sampling, selection, caching and scoring.
"""

import base64
import concurrent.futures
import io
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from tqdm.auto import tqdm

from .annotate import CACHE_DIR, _store_annotation, generate_cache_key, get_annotation_cache, parse_completion, save_annotation_cache
from .embedding import CACHE_DIR as EMB_CACHE_DIR
from .evaluation import score_hypotheses
from .interpret_neurons import InterpretConfig, LLMConfig, NeuronInterpreter, SamplingConfig, ScoringConfig, sample_top_zero
from .llm_api import get_completion
from .sae import SparseAutoencoder
from .select_neurons import select_neurons

DEFAULT_IMAGE_SIZE = 768  # Images are resized to this many pixels per side before being sent to the LLM
DEFAULT_DETAIL = "high"  # OpenAI image detail level: "low" is cheaper but keeps less fine detail

INTERPRET_PROMPT_HEADER = """You are a machine learning researcher who has trained a neural network on an image dataset. You are trying to understand what image features cause a specific neuron in the neural network to fire.

You are given two sets of SAMPLES: POSITIVE SAMPLES that strongly activate the neuron, and NEGATIVE SAMPLES from the same distribution that do not activate the neuron.
Your goal is to identify a feature that is present in the positive samples but absent in the negative samples.
{task_specific_instructions}"""

INTERPRET_PROMPT_FOOTER = """Rules about the feature you identify:
- The feature should be objective, focusing on concrete visual attributes rather than abstract concepts.
- The feature should be present in the positive samples and absent in the negative samples. Do not output a generic feature which also appears in negative samples.
- The feature should be as specific as possible, while still applying to all of the positive samples.

Do not output anything besides the feature.
Please suggest exactly one feature, starting with "-" and surrounded by quotes "". Your response is:
- \""""

ANNOTATE_PROMPT = """Check whether the IMAGE satisfies a PROPERTY. Respond with Yes or No with an explanation that discusses the evidence from the IMAGE (at most a sentence). When uncertain, output No.
PROPERTY: "{hypothesis}"
IMAGE:"""


# ---------------------------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------------------------

def load_embedding_cache(cache_name: str) -> Dict[str, np.ndarray]:
    """Image path -> embedding, from {EMB_CACHE_DIR}/{cache_name}.npz (empty if there is no cache yet)."""
    cache_path = os.path.join(EMB_CACHE_DIR, f"{cache_name}.npz")
    if not os.path.exists(cache_path):
        return {}
    stored = np.load(cache_path)
    return dict(zip(stored["paths"].tolist(), stored["embeddings"]))


def save_embedding_cache(cache_name: str, cache: Dict[str, np.ndarray]) -> None:
    os.makedirs(EMB_CACHE_DIR, exist_ok=True)
    np.savez(os.path.join(EMB_CACHE_DIR, f"{cache_name}.npz"), paths=np.array(list(cache)), embeddings=np.stack(list(cache.values())))


@torch.no_grad()
def get_image_embeddings(
    paths: List[str],
    model: str = "google/medsiglip-448",
    cache_name: Optional[str] = None,
    batch_size: int = 16,
    device: Optional[str] = None,
    save_every: int = 512,
) -> np.ndarray:
    """Pooled, L2-normalized image embeddings, one row per path.

    Cached by path in {EMB_CACHE_DIR}/{cache_name}.npz and saved every save_every images, so an
    interrupted run resumes where it stopped and later calls only embed paths not seen before.
    scripts/modal_embed_images.py fills the same cache on a cloud GPU.
    """
    from transformers import AutoImageProcessor, AutoModel

    cache = load_embedding_cache(cache_name) if cache_name else {}
    missing = list(dict.fromkeys(p for p in paths if p not in cache))
    print(f"Found {len(paths) - len(missing)} cached embeddings; embedding {len(missing)} images with {model}")

    def save():
        if cache_name:
            save_embedding_cache(cache_name, cache)

    if missing:
        device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        processor = AutoImageProcessor.from_pretrained(model)
        net = AutoModel.from_pretrained(model).to(device).eval()
        since_save = 0
        for start in tqdm(range(0, len(missing), batch_size), desc="Embedding images"):
            batch = missing[start : start + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch]
            pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            out = net.get_image_features(pixel_values=pixel_values)
            features = out if isinstance(out, torch.Tensor) else out.pooler_output
            features = torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()
            cache.update(zip(batch, features))
            since_save += len(batch)
            if since_save >= save_every:
                save()
                since_save = 0
        save()
        del net
        if device == "mps":
            torch.mps.empty_cache()

    return np.stack([cache[p] for p in paths])


# ---------------------------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=2048)
def image_data_url(path: str, size: int = DEFAULT_IMAGE_SIZE) -> str:
    """Grayscale JPEG data URL of the image, resized to size x size."""
    img = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _image_part(path: str, size: int, detail: str) -> Dict[str, str]:
    return {"type": "input_image", "image_url": image_data_url(path, size), "detail": detail}


def image_grid(
    paths: List[str],
    boxes: Optional[List[List[List[float]]]] = None,
    ncols: int = 6,
    tile: int = 192,
) -> Image.Image:
    """Contact sheet of images, optionally with [x, y, width, height] boxes drawn in red (in original pixel units)."""
    nrows = max(1, -(-len(paths) // ncols))
    sheet = Image.new("RGB", (ncols * tile, nrows * tile), "white")
    for i, path in enumerate(paths):
        img = Image.open(path).convert("RGB")
        if boxes is not None and boxes[i]:
            draw = ImageDraw.Draw(img)
            width = max(2, img.width // 128)
            for x, y, w, h in boxes[i]:
                draw.rectangle([x, y, x + w, y + h], outline="red", width=width)
        sheet.paste(img.resize((tile, tile)), ((i % ncols) * tile, (i // ncols) * tile))
    return sheet


# ---------------------------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------------------------

def annotate_single_image(
    image_path: str,
    concept: str,
    model: str = "gpt-5-mini",
    image_size: int = DEFAULT_IMAGE_SIZE,
    detail: str = DEFAULT_DETAIL,
    max_retries: int = 3,
    **llm_kwargs,
) -> Optional[int]:
    """1 if the vision LLM says the image shows the concept, 0 if not, None if every attempt failed."""
    llm_kwargs.pop("max_words_per_example", None)  # Text-only option; may arrive from shared kwargs
    messages = [{"role": "user", "content": [
        {"type": "input_text", "text": ANNOTATE_PROMPT.format(hypothesis=concept)},
        _image_part(image_path, image_size, detail),
        {"type": "input_text", "text": "Output:"},
    ]}]
    for attempt in range(max_retries):
        try:
            response = get_completion(messages=messages, model=model, **llm_kwargs).strip().lower()
            annotation = parse_completion(response)
            if annotation is not None:
                return annotation
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Failed to annotate {image_path} after {max_retries} attempts: {e}")
    return None


def annotate_images(
    tasks: List[Tuple[str, str]],
    model: str = "gpt-5-mini",
    cache_path: Optional[str] = None,
    n_workers: int = 10,
    show_progress: bool = True,
    progress_desc: str = "Annotating images",
    checkpoint_every: int = 200,
    **annotation_kwargs,
) -> Dict[str, Dict[str, int]]:
    """Annotate (image_path, concept) tasks; returns results[concept][image_path]. Same cache format as annotate()."""
    cache = get_annotation_cache(cache_path) if cache_path else {}
    results: Dict[str, Dict[str, int]] = {}
    uncached = []
    for path, concept in tasks:
        results.setdefault(concept, {})
        key = generate_cache_key(concept, path)
        if key in cache:
            results[concept][path] = cache[key]
        else:
            uncached.append((path, concept))
    uncached = list(dict.fromkeys(uncached))
    print(f"Found {len(tasks) - len(uncached)} cached items; annotating {len(uncached)} uncached items")

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(annotate_single_image, image_path=path, concept=concept, model=model, **annotation_kwargs): (path, concept)
            for path, concept in uncached
        }
        for done, future in enumerate(
            tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=progress_desc, disable=not show_progress), 1
        ):
            path, concept = futures[future]
            annotation = future.result()
            if annotation is not None:
                _store_annotation(results, concept, path, annotation, cache)
            if cache_path and done % checkpoint_every == 0:
                save_annotation_cache(cache_path, cache)

    if cache_path:
        save_annotation_cache(cache_path, cache)
    return results


def annotate_images_with_concepts(
    paths: List[str],
    concepts: List[str],
    model: str = "gpt-5-mini",
    cache_name: Optional[str] = None,
    n_workers: int = 10,
    **annotation_kwargs,
) -> Dict[str, np.ndarray]:
    """Annotate every image with every concept; returns concept -> array aligned with paths (failures count as 0)."""
    results = annotate_images(
        tasks=[(p, c) for p in paths for c in concepts],
        model=model,
        cache_path=os.path.join(CACHE_DIR, f"{cache_name}_hypothesis-eval.json") if cache_name else None,
        n_workers=n_workers,
        **annotation_kwargs,
    )
    arrays = {}
    for concept in concepts:
        values = [results[concept].get(p) for p in paths]
        n_failed = sum(v is None for v in values)
        if n_failed:
            print(f"[WARNING] {n_failed} annotations failed for '{concept}'; counting them as 0")
        arrays[concept] = np.array([0 if v is None else v for v in values])
    return arrays


# ---------------------------------------------------------------------------------------------
# Interpretation
# ---------------------------------------------------------------------------------------------

class ImageNeuronInterpreter(NeuronInterpreter):
    """NeuronInterpreter whose prompts carry images; 'texts' arguments are image paths."""

    def __init__(self, *args, image_size: int = DEFAULT_IMAGE_SIZE, detail: str = DEFAULT_DETAIL, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_size = image_size
        self.detail = detail

    def _build_interpretation_prompt(self, texts, activations, neuron_idx, candidate_idx, config):
        """Return Responses API messages (instead of a text prompt), or None if the neuron is dead."""
        if np.all(activations[:, neuron_idx] <= 0):
            print(f"[WARNING] All activations for neuron {neuron_idx} are <= 0. This neuron may be dead. Skipping interpretation.")
            return None
        examples = config.sampling.function(
            texts=texts,
            activations=activations,
            neuron_idx=neuron_idx,
            n_examples=config.sampling.n_examples,
            max_words_per_example=None,
            random_seed=config.sampling.random_seed + candidate_idx,
            **config.sampling.sampling_kwargs,
        )
        content = [{"type": "input_text", "text": INTERPRET_PROMPT_HEADER.format(task_specific_instructions=config.task_specific_instructions)}]
        for heading, key in (("POSITIVE SAMPLES", "positive_texts"), ("NEGATIVE SAMPLES", "negative_texts")):
            content.append({"type": "input_text", "text": f"\n{heading}:"})
            for i, path in enumerate(examples[key], 1):
                content.append({"type": "input_text", "text": f"{heading.split()[0].capitalize()} sample {i}:"})
                content.append(_image_part(path, self.image_size, self.detail))
        content.append({"type": "input_text", "text": "\n" + INTERPRET_PROMPT_FOOTER})
        return [{"role": "user", "content": content}]

    def _get_interpretation_openai(self, prompt, llm_kwargs=None, timeout=None):
        try:
            request_kwargs = dict(llm_kwargs or {})
            if timeout is not None:
                request_kwargs["timeout"] = timeout
            response = get_completion(messages=prompt, model=self.interpreter_model, **request_kwargs)
            return self._parse_interpretation(response)
        except Exception as e:
            print(f"Failed to get interpretation: {e}")
            return None

    def score_interpretations(self, texts, activations, interpretations, config=None, show_progress=True, **annotation_kwargs):
        """Same as NeuronInterpreter.score_interpretations, but annotates images."""
        config = config or ScoringConfig()
        tasks, scoring_info = [], {}
        for neuron_idx, neuron_interps in interpretations.items():
            examples = config.sampling_function(
                texts=texts,
                activations=activations,
                neuron_idx=neuron_idx,
                n_examples=config.n_examples,
                max_words_per_example=None,
                random_seed=neuron_idx,
                **config.sampling_kwargs,
            )
            eval_paths = examples["positive_texts"] + examples["negative_texts"]
            scoring_info[neuron_idx] = {
                "paths": eval_paths,
                "activations": examples["positive_activations"] + examples["negative_activations"],
                "binarized": np.concatenate([np.ones(len(examples["positive_texts"])), np.zeros(len(examples["negative_texts"]))]),
            }
            tasks += [(path, interp) for interp in neuron_interps if interp is not None for path in eval_paths]

        cache_path = None if self.cache_name is None else os.path.join(CACHE_DIR, f"{self.cache_name}_interp-scoring.json")
        annotations = annotate_images(
            tasks=tasks,
            model=self.annotator_model,
            cache_path=cache_path,
            n_workers=self.n_workers_annotation,
            show_progress=show_progress,
            progress_desc=f"Scoring interpretation fidelity ({len(interpretations)} neurons, {config.n_examples} images each)",
            image_size=self.image_size,
            detail=self.detail,
            **annotation_kwargs,
        )

        all_metrics = {}
        for neuron_idx, neuron_interps in interpretations.items():
            info = scoring_info[neuron_idx]
            all_metrics[neuron_idx] = {}
            for interp in neuron_interps:
                if interp is None:
                    all_metrics[neuron_idx][interp] = {"recall": 0.0, "precision": 0.0, "f1": 0.0, "correlation": 0.0}
                    continue
                annot = [annotations.get(interp, {}).get(p) or 0 for p in info["paths"]]  # Failed annotations count as 0
                all_metrics[neuron_idx][interp] = self._compute_metrics(
                    annotations=np.array(annot), labels=info["binarized"], activations=info["activations"]
                )
        return all_metrics


# ---------------------------------------------------------------------------------------------
# Pipeline functions (image versions of quickstart.py)
# ---------------------------------------------------------------------------------------------

def _activations(embeddings, sae: SparseAutoencoder) -> np.ndarray:
    X = embeddings if isinstance(embeddings, torch.Tensor) else torch.tensor(np.asarray(embeddings), dtype=torch.float)
    return sae.get_activations(X)


def _interpret_config(n_examples, temperature, max_tokens, llm_kwargs, n_candidates, task_specific_instructions):
    config = InterpretConfig(
        sampling=SamplingConfig(n_examples=n_examples, max_words_per_example=None),
        llm=LLMConfig(temperature=temperature, max_output_tokens=max_tokens, llm_kwargs=llm_kwargs or {}),
        n_candidates=n_candidates,
    )
    if task_specific_instructions is not None:
        config.task_specific_instructions = task_specific_instructions
    return config


def interpret_image_sae(
    paths: List[str],
    embeddings: Union[np.ndarray, torch.Tensor],
    sae: SparseAutoencoder,
    *,
    neuron_indices: Optional[List[int]] = None,
    n_random_neurons: Optional[int] = None,
    interpreter_model: str = "gpt-5.2",
    n_examples_for_interpretation: int = 20,
    interpret_temperature: float = 0.7,
    max_interpretation_tokens: Optional[int] = None,
    interpret_llm_kwargs: Optional[Dict[str, Any]] = None,
    task_specific_instructions: Optional[str] = None,
    show_examples_n: int = 6,
    boxes: Optional[List[List[List[float]]]] = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    detail: str = DEFAULT_DETAIL,
) -> pd.DataFrame:
    """Interpret chosen or random neurons and display each neuron's top-activating images.

    boxes, if given, is one list of [x, y, width, height] boxes per path, drawn on the displayed images only
    (the LLM never sees them).
    """
    if (neuron_indices is None) == (n_random_neurons is None):
        raise ValueError("Pass exactly one of neuron_indices or n_random_neurons")
    activations = _activations(embeddings, sae)
    if neuron_indices is None:
        neuron_indices = np.random.choice(activations.shape[1], size=n_random_neurons, replace=False)

    interpreter = ImageNeuronInterpreter(interpreter_model=interpreter_model, image_size=image_size, detail=detail)
    config = _interpret_config(
        n_examples_for_interpretation, interpret_temperature, max_interpretation_tokens, interpret_llm_kwargs, 1, task_specific_instructions
    )
    interpretations = interpreter.interpret_neurons(texts=paths, activations=activations, neuron_indices=neuron_indices, config=config)

    rows = []
    for idx in neuron_indices:
        acts = activations[:, idx]
        print(f"\nNeuron {idx} ({(acts != 0).mean():.1%} active): {interpretations[idx][0]}")
        if show_examples_n > 0:
            top = np.argsort(acts)[-show_examples_n:][::-1]
            try:
                from IPython.display import display
                display(image_grid([paths[i] for i in top], boxes=[boxes[i] for i in top] if boxes is not None else None))
            except ImportError:
                print("Top images:", [paths[i] for i in top])
        rows.append({"neuron_idx": int(idx), "interpretation": interpretations[idx][0]})
    return pd.DataFrame(rows)


def generate_image_hypotheses(
    paths: List[str],
    labels: Union[List[int], np.ndarray],
    embeddings: Union[np.ndarray, torch.Tensor],
    sae: SparseAutoencoder,
    *,
    cache_name: Optional[str] = None,
    classification: bool = True,
    selection_method: str = "separation_score",
    n_selected_neurons: int = 20,
    interpreter_model: str = "gpt-5.2",
    annotator_model: str = "gpt-5-mini",
    n_examples_for_interpretation: int = 20,
    interpret_temperature: float = 0.7,
    max_interpretation_tokens: Optional[int] = None,
    interpret_llm_kwargs: Optional[Dict[str, Any]] = None,
    annotation_llm_kwargs: Optional[Dict[str, Any]] = None,
    n_candidate_interpretations: int = 1,
    n_scoring_examples: int = 100,
    scoring_metric: str = "f1",
    n_workers_interpretation: int = 5,
    n_workers_annotation: int = 10,
    task_specific_instructions: Optional[str] = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    detail: str = DEFAULT_DETAIL,
) -> pd.DataFrame:
    """Image version of quickstart.generate_hypotheses: select predictive neurons, interpret them, score fidelity."""
    labels = np.asarray(labels)
    activations = _activations(embeddings, sae)
    print(f"Activations shape: {activations.shape}")

    print(f"\nStep 1: Selecting top {n_selected_neurons} predictive neurons")
    selected, scores = select_neurons(
        activations=activations, target=labels, n_select=n_selected_neurons,
        method=selection_method, classification=classification, verbose=True,
    )

    print("\nStep 2: Interpreting selected neurons")
    interpreter = ImageNeuronInterpreter(
        cache_name=cache_name,
        interpreter_model=interpreter_model,
        annotator_model=annotator_model,
        n_workers_interpretation=n_workers_interpretation,
        n_workers_annotation=n_workers_annotation,
        image_size=image_size,
        detail=detail,
    )
    config = _interpret_config(
        n_examples_for_interpretation, interpret_temperature, max_interpretation_tokens,
        interpret_llm_kwargs, n_candidate_interpretations, task_specific_instructions,
    )
    interpretations = interpreter.interpret_neurons(texts=paths, activations=activations, neuron_indices=selected, config=config)

    if n_scoring_examples == 0:
        return pd.DataFrame([
            {"neuron_idx": idx, f"target_{selection_method}": s, "interpretation": interpretations[idx][0]}
            for idx, s in zip(selected, scores)
        ])

    print("\nStep 3: Scoring interpretations")
    metrics = interpreter.score_interpretations(
        texts=paths, activations=activations, interpretations=interpretations,
        config=ScoringConfig(n_examples=n_scoring_examples), **(annotation_llm_kwargs or {}),
    )
    rows = []
    for idx, s in zip(selected, scores):
        best = max(interpretations[idx], key=lambda interp: metrics[idx][interp][scoring_metric])
        rows.append({
            "neuron_idx": idx,
            f"target_{selection_method}": s,
            "interpretation": best,
            f"{scoring_metric}_fidelity_score": metrics[idx][best][scoring_metric],
        })
    return pd.DataFrame(rows)


def evaluate_image_hypotheses(
    hypotheses_df: pd.DataFrame,
    paths: List[str],
    labels: Union[List[int], np.ndarray],
    *,
    cache_name: Optional[str] = None,
    annotator_model: str = "gpt-5-mini",
    classification: bool = True,
    n_workers_annotation: int = 10,
    corrected_pval_threshold: float = 0.1,
    annotation_llm_kwargs: Optional[Dict[str, Any]] = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    detail: str = DEFAULT_DETAIL,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Image version of quickstart.evaluate_hypotheses: annotate held-out images, then score_hypotheses."""
    hypotheses = hypotheses_df["interpretation"].dropna().tolist()
    print(f"Step 1: Annotating {len(paths)} images with {len(hypotheses)} hypotheses")
    annotations = annotate_images_with_concepts(
        paths=paths, concepts=hypotheses, model=annotator_model, cache_name=cache_name,
        n_workers=n_workers_annotation, image_size=image_size, detail=detail, **(annotation_llm_kwargs or {}),
    )
    print("Step 2: Computing predictiveness of hypothesis annotations")
    return score_hypotheses(
        hypothesis_annotations=annotations, y_true=np.asarray(labels),
        classification=classification, corrected_pval_threshold=corrected_pval_threshold,
    )


# ---------------------------------------------------------------------------------------------
# Comparison: decide which images show a hypothesis by text-image similarity, instead of an LLM
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_text_side(model: str):
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    net = AutoModel.from_pretrained(model).eval()
    return tokenizer, net, AutoConfig.from_pretrained(model).text_config.max_position_embeddings


@torch.no_grad()
def embed_texts(texts: List[str], model: str = "google/medsiglip-448", batch_size: int = 32) -> np.ndarray:
    """L2-normalized embeddings from the model's text encoder, in the same space as get_image_embeddings."""
    tokenizer, net, max_length = _load_text_side(model)
    n_long = sum(len(tokenizer(t)["input_ids"]) > max_length for t in texts)
    if n_long:
        print(f"[WARNING] {n_long} of {len(texts)} texts exceed {max_length} tokens; the text encoder only sees their start")
    chunks = []
    for start in range(0, len(texts), batch_size):
        # SigLIP models were trained on text padded to max_length; other padding gives worse embeddings.
        tokens = tokenizer(texts[start : start + batch_size], padding="max_length", max_length=max_length, truncation=True, return_tensors="pt")
        out = net.get_text_features(**tokens)
        features = out if isinstance(out, torch.Tensor) else out.pooler_output
        chunks.append(torch.nn.functional.normalize(features.float(), dim=-1).numpy())
    return np.concatenate(chunks)


def _similarity_setup(hypotheses_df: pd.DataFrame, sae: SparseAutoencoder, train_embeddings, model: str):
    """Hypotheses, their source neurons, their text embeddings and their yes/no thresholds.

    No labels say which images truly show an LLM-written hypothesis, so the threshold is set without them: an
    image shows the hypothesis if its similarity is in the top p fraction of train images, where p is the
    fraction of train images on which the hypothesis's source neuron fires.
    """
    df = hypotheses_df.dropna(subset=["interpretation"])
    hypotheses, neurons = df["interpretation"].tolist(), df["neuron_idx"].astype(int).tolist()
    text_emb = embed_texts(hypotheses, model)
    train_emb = np.asarray(train_embeddings)
    acts = _activations(train_emb, sae)
    train_scores = train_emb @ text_emb.T
    thresholds = [float(np.quantile(train_scores[:, j], 1 - (acts[:, n] > 0).mean())) for j, n in enumerate(neurons)]
    return hypotheses, neurons, text_emb, thresholds, acts


def similarity_fidelity(
    hypotheses_df: pd.DataFrame,
    sae: SparseAutoencoder,
    embeddings: Union[np.ndarray, torch.Tensor],
    model: str = "google/medsiglip-448",
    n_scoring_examples: int = 100,
) -> pd.DataFrame:
    """Fidelity of each hypothesis when text-image similarity, not an LLM, decides which images show it.

    Scored on the same top- and zero-activating train images as the LLM fidelity scoring in
    generate_image_hypotheses (same sampling function and seeds). similarity_f1 uses the thresholds described in
    _similarity_setup; similarity_auroc needs no threshold: how well similarity ranks the top-activating images
    above the zero-activating ones.
    """
    emb = np.asarray(embeddings)
    hypotheses, neurons, text_emb, thresholds, acts = _similarity_setup(hypotheses_df, sae, emb, model)
    rows = []
    for j, n in enumerate(neurons):
        examples = sample_top_zero(texts=list(range(len(emb))), activations=acts, neuron_idx=n, n_examples=n_scoring_examples, random_seed=n)
        idx = examples["positive_texts"] + examples["negative_texts"]
        y = np.concatenate([np.ones(len(examples["positive_texts"])), np.zeros(len(examples["negative_texts"]))])
        scores = emb[idx] @ text_emb[j]
        rows.append({
            "neuron_idx": n,
            "similarity_f1": f1_score(y, scores >= thresholds[j]),
            "similarity_auroc": roc_auc_score(y, scores),
        })
    return pd.DataFrame(rows)


def similarity_annotations(
    hypotheses_df: pd.DataFrame,
    sae: SparseAutoencoder,
    train_embeddings: Union[np.ndarray, torch.Tensor],
    embeddings: Union[np.ndarray, torch.Tensor],
    model: str = "google/medsiglip-448",
) -> Dict[str, np.ndarray]:
    """0/1 per image and hypothesis for `embeddings` (e.g. the holdout set), thresholded as in _similarity_setup.

    Same format as annotate_images_with_concepts, so the result can go straight into score_hypotheses.
    """
    hypotheses, _, text_emb, thresholds, _ = _similarity_setup(hypotheses_df, sae, train_embeddings, model)
    scores = np.asarray(embeddings) @ text_emb.T
    return {h: (scores[:, j] >= thresholds[j]).astype(int) for j, h in enumerate(hypotheses)}


def annotation_agreement(llm_annotations: Dict[str, np.ndarray], similarity_annotations: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Per hypothesis: how often each annotator says yes, how often they agree, and Cohen's kappa (agreement beyond chance)."""
    rows = []
    for h, sim in similarity_annotations.items():
        llm, sim = np.asarray(llm_annotations[h]), np.asarray(sim)
        rows.append({
            "hypothesis": h,
            "llm_prevalence": llm.mean(),
            "similarity_prevalence": sim.mean(),
            "agreement": (llm == sim).mean(),
            "cohen_kappa": cohen_kappa_score(llm, sim) if np.unique(np.concatenate([llm, sim])).size > 1 else np.nan,
        })
    return pd.DataFrame(rows)
