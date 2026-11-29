"""Embedders for semantic frame search.

* ClipEmbedder - openai/clip-vit-base-patch32 (free, CPU). Text and images share one
  vector space, so a text query like "person near the fence at night" can retrieve real
  video frames by pixels, and simulated frames by their descriptions.
* HashEmbedder - zero-dependency fallback (feature hashing of words + bigrams with a
  small security synonym map). Lets the whole system and the test-suite run offline.
"""
from __future__ import annotations

import os
import re
import zlib
from functools import lru_cache

import numpy as np

SYNONYMS = {
    "pickup": "truck", "lorry": "truck", "sedan": "car", "hatchback": "car", "suv": "car", "jeep": "car",
    "man": "person", "woman": "person", "individual": "person", "figure": "person", "intruder": "person",
    "someone": "person", "people": "person", "men": "person", "guy": "person",
    "flames": "fire", "burning": "fire", "motorbike": "motorcycle", "scooter": "motorcycle",
    "loitering": "pacing", "lurking": "pacing", "hanging": "pacing",
    "gray": "grey", "f-150": "f150",
}


class HashEmbedder:
    name = "hash-384"
    dim = 384
    modality = "text"

    def _tokens(self, text: str) -> list[str]:
        words = [SYNONYMS.get(w, w) for w in re.findall(r"[a-z0-9-]+", text.lower())]
        words = [w for w in words if len(w) > 1 and w not in {"the", "at", "in", "of", "a", "an", "is", "on", "near", "and"}]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in self._tokens(t):
                h = zlib.crc32(tok.encode())
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)

    def embed_images(self, paths: list[str]) -> np.ndarray:
        raise NotImplementedError("HashEmbedder cannot embed images")


class ClipEmbedder:
    name = "clip-vit-b32"
    dim = 512
    modality = "text+image"

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_name).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)

    def _norm(self, x) -> np.ndarray:
        if not hasattr(x, "detach"):          # transformers >= 5 returns a ModelOutput
            x = next(v for v in (getattr(x, k, None) for k in ("image_embeds", "text_embeds", "pooler_output"))
                     if v is not None)
        x = x.detach().cpu().numpy().astype(np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 64):
                batch = self.proc(text=texts[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=77)
                out.append(self._norm(self.model.get_text_features(**batch)))
        return np.vstack(out) if out else np.zeros((0, self.dim), np.float32)

    def embed_images(self, paths: list[str]) -> np.ndarray:
        from PIL import Image
        out = []
        with self.torch.no_grad():
            for i in range(0, len(paths), 16):
                imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 16]]
                batch = self.proc(images=imgs, return_tensors="pt")
                out.append(self._norm(self.model.get_image_features(**batch)))
        return np.vstack(out) if out else np.zeros((0, self.dim), np.float32)


def embedder_for_index(index):
    """Use the same embedder that built the index so query vectors live in the same space."""
    row = index.db.execute("SELECT model FROM embeddings LIMIT 1").fetchone()
    if not row:
        return None
    if not row[0].startswith("clip"):
        return get_embedder("hash")
    try:
        return get_embedder("clip")
    except Exception as e:      # index built with CLIP but torch/transformers not installed (e.g. light cloud deploy)
        print(f"[embeddings] CLIP unavailable ({e.__class__.__name__}); semantic search falls back to keywords")
        return None


@lru_cache(maxsize=2)
def get_embedder(kind: str | None = None):
    kind = (kind or os.getenv("EMBEDDER", "auto")).lower()
    if kind == "hash":
        return HashEmbedder()
    if kind in ("clip", "auto"):
        try:
            return ClipEmbedder()
        except Exception as e:  # torch/transformers missing or offline
            if kind == "clip":
                raise
            print(f"[embeddings] CLIP unavailable ({e.__class__.__name__}); using hash embedder")
    return HashEmbedder()
