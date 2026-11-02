"""Optional dense embeddings. Search works with BM25 alone when none are configured.

Backends, chosen by environment variables:
  KB_EMBED_MODEL=BAAI/bge-m3            local sentence-transformers model
  KB_EMBED_URL=http://gpu-node:8001/v1  OpenAI-compatible /embeddings endpoint
                                        (e.g. `vllm serve BAAI/bge-m3 --task embed`)
"""

from __future__ import annotations

import json
import os
import urllib.request

import numpy as np


class Embedder:
    def __init__(self, model: str, url: str | None = None, batch_size: int = 32):
        self.model, self.url, self.batch_size = model, url, batch_size
        self._st = None
        if not url:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:8000] for t in texts[i : i + self.batch_size]]
            if self._st is not None:
                vecs = self._st.encode(batch, normalize_embeddings=True)
            else:
                vecs = self._remote(batch)
            out.append(np.asarray(vecs, dtype=np.float32))
        arr = np.vstack(out) if out else np.zeros((0, 0), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    def _remote(self, batch: list[str]) -> list[list[float]]:
        req = urllib.request.Request(
            self.url.rstrip("/") + "/embeddings",
            data=json.dumps({"model": self.model, "input": batch}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.load(r)["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]


def embedder_from_env() -> Embedder | None:
    model = os.environ.get("KB_EMBED_MODEL")
    if not model:
        return None
    return Embedder(model, url=os.environ.get("KB_EMBED_URL"))
