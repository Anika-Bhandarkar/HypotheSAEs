"""Embed RSNA images on a Modal cloud GPU and write back into the embedding cache a local run uses.

The result is identical in format to hypothesaes.images.get_image_embeddings, the process just runs on a modal GPU. 
MedSigLIP is quite slow at embedding on a Mac GPU and I had some Modal credits to use, so I added functionality to 
get this running on Modal to speed things up. 

Setup (once):
    .venv/bin/pip install modal
    .venv/bin/modal setup                                       # log in to Modal
    .venv/bin/modal secret create huggingface HF_TOKEN=<token>  # needed for gated models such as MedSigLIP

Run scripts/prepare_rsna_pneumonia_data.py first, then:
    .venv/bin/modal run scripts/modal_embed_images.py --task rsna-pneumonia-vs-normal --model google/medsiglip-448

What happens:
    1. The task's images (train and val by default) that are not in the Modal Volume "rsna-images" yet are
       uploaded, unchanged, so embeddings match ones computed locally.
    2. Up to MODAL_MAX_CONTAINERS GPU containers each load the model once and embed chunks of images.
       Model weights are kept in the Modal Volume "hf-cache", so they download only once.
    3. Embeddings are merged into the local cache after every few chunks, so an interrupted run resumes.

Environment variables, read when the app is defined: MODAL_GPU (default "L4"), MODAL_MAX_CONTAINERS
(default 4), and MODAL_HF_SECRET (default "huggingface"; set it to "" for ungated models if you have no
Hugging Face secret on Modal).
"""

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
GPU = os.environ.get("MODAL_GPU", "L4")
MAX_CONTAINERS = int(os.environ.get("MODAL_MAX_CONTAINERS", "4"))
HF_SECRET = os.environ.get("MODAL_HF_SECRET", "huggingface")

app = modal.App("hypothesaes-image-embeddings")
images_volume = modal.Volume.from_name("rsna-images", create_if_missing=True)
hf_volume = modal.Volume.from_name("hf-cache", create_if_missing=True)
container_image = modal.Image.debian_slim(python_version="3.13").uv_pip_install(
    "torch==2.15.0", "transformers==5.27.0", "pillow", "numpy"  # Same versions as the local .venv
)


@app.cls(
    image=container_image,
    # The container re-imports this file, so it needs the same settings to define the same class.
    env={"MODAL_GPU": GPU, "MODAL_MAX_CONTAINERS": str(MAX_CONTAINERS), "MODAL_HF_SECRET": HF_SECRET},
    gpu=GPU,
    volumes={"/images": images_volume, "/root/.cache/huggingface": hf_volume},
    secrets=[modal.Secret.from_name(HF_SECRET)] if HF_SECRET else [],
    max_containers=MAX_CONTAINERS,
    timeout=3600,
)
class Embedder:
    model_name: str = modal.parameter()

    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.net = AutoModel.from_pretrained(self.model_name).to("cuda").eval()  # float32, as locally
        hf_volume.commit()  # Keep downloaded weights for later runs
        torch.backends.cuda.matmul.allow_tf32 = False  # Keep numerics close to the local float32 embeddings
        torch.backends.cudnn.allow_tf32 = False

    @modal.method()
    def embed(self, names: list[str], batch_size: int = 32):
        """Embed /images/{name} for each name; returns a float32 array, one row per name."""
        from concurrent.futures import ThreadPoolExecutor

        import numpy as np
        import torch
        from PIL import Image

        def load(name):
            return Image.open(f"/images/{name}").convert("RGB")

        with ThreadPoolExecutor(8) as pool:
            images = list(pool.map(load, names))
        chunks = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                pixel_values = self.processor(images=images[start : start + batch_size], return_tensors="pt")["pixel_values"]
                out = self.net.get_image_features(pixel_values=pixel_values.to("cuda"))
                features = out if isinstance(out, torch.Tensor) else out.pooler_output
                chunks.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)


def upload_missing(paths: list[str]) -> None:
    """Upload images whose file name is not in the Volume yet (file names are patient IDs, so unique)."""
    present = {Path(entry.path).name for entry in images_volume.listdir("/")}
    missing = [p for p in paths if Path(p).name not in present]
    print(f"{len(paths) - len(missing)} images already in the Modal Volume; uploading {len(missing)}")
    if missing:
        with images_volume.batch_upload() as batch:
            for p in missing:
                batch.put_file(p, f"/{Path(p).name}")


@app.local_entrypoint()
def main(
    task: str = "rsna-pneumonia-vs-normal",
    model: str = "google/medsiglip-448",
    splits: str = "train,val",
    cache_name: str = "",
    chunk_size: int = 256,
    limit: int = 0,
):
    import glob

    import pandas as pd

    from hypothesaes.images import load_embedding_cache, save_embedding_cache

    # The notebook's default cache name for this task and model.
    cache_name = cache_name or f"{task}_{model.split('/')[-1]}"
    paths = []
    for split in splits.split(","):
        (split_file,) = glob.glob(str(REPO_ROOT / "rsna_data" / f"{task}-{split}-*.json"))
        paths += pd.read_json(split_file, lines=True)["image_path"].tolist()
    paths = list(dict.fromkeys(paths))
    if limit:
        paths = paths[:limit]

    cache = load_embedding_cache(cache_name)
    todo = [p for p in paths if p not in cache]
    print(f"{task} ({splits}): {len(paths)} images, {len(paths) - len(todo)} already cached in {cache_name}.npz")
    if not todo:
        return
    upload_missing(todo)

    chunks = [todo[i : i + chunk_size] for i in range(0, len(todo), chunk_size)]
    embedder = Embedder(model_name=model)
    names = [[Path(p).name for p in chunk] for chunk in chunks]
    for i, emb in enumerate(embedder.embed.map(names), 1):  # map returns results in input order
        cache.update(zip(chunks[i - 1], emb))
        if i % 8 == 0 or i == len(chunks):
            save_embedding_cache(cache_name, cache)
            print(f"Embedded {min(i * chunk_size, len(todo))}/{len(todo)} images; saved to {cache_name}.npz")
