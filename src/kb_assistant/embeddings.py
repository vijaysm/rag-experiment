"""Optional dense embeddings. Search works with BM25 alone when none are configured.

Backends, chosen by environment variables:
  KB_EMBED_MODEL=BAAI/bge-m3            local sentence-transformers model
  KB_EMBED_URL=http://gpu-node:8001/v1  OpenAI-compatible /embeddings endpoint
                                        (e.g. `vllm serve BAAI/bge-m3 --task embed`)
  KB_EMBED_URL=alcf                     the ALCF inference service (token from ALCF_AI_TOKEN),
                                        e.g. KB_EMBED_MODEL=google/embeddinggemma-300m
  KB_EMBED_INSTRUCTION=1                prepend BGE instruction prefixes (default on for bge)
  KB_EMBED_BATCH=32                     batch size
  KB_EMBED_MAX_TOKENS=512               tokens kept per text (the head: title and summary)
"""

from __future__ import annotations

import json
import os
import urllib.request

import numpy as np

# BGE-m3 and similar instruction-tuned embedders need distinct query/document prefixes.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DOC_PREFIX = "Represent this document for retrieval: "


def _needs_instruction(model: str) -> bool:
    m = model.lower()
    return any(k in m for k in ["bge", "e5", "gte", "instructor"])


def _truncate_chars(texts: list[str], max_tokens: int) -> list[str]:
    """A character cap (about 4 characters per token). It bounds what a remote endpoint
    receives and spares the local tokenizer megabyte-long strings; the local model then
    truncates exactly with its own tokenizer (max_seq_length).

    Earlier code counted tokens with tiktoken's cl100k_base, which downloads its vocabulary
    on first use: on a compute node without internet every batch waited for that download
    to time out, and embedding 94,000 chunks would have taken days."""
    cap = max_tokens * 4
    return [t[:cap] for t in texts]


class Embedder:
    def __init__(self, model: str, url: str | None = None, batch_size: int = 32, use_instruction: bool | None = None):
        self.model, self.url, self.batch_size = model, url, batch_size
        if use_instruction is None:
            env_flag = os.environ.get("KB_EMBED_INSTRUCTION")
            if env_flag is not None:
                use_instruction = env_flag not in ("0", "false", "False")
            else:
                use_instruction = _needs_instruction(model)
        self.use_instruction = use_instruction
        self.max_tokens = int(os.environ.get("KB_EMBED_MAX_TOKENS", "512"))
        self._st = None
        if not url:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(model)
            self._st.max_seq_length = min(self._st.max_seq_length or self.max_tokens, self.max_tokens)

    def _prep_batch(self, texts: list[str], is_query: bool) -> list[str]:
        if self.use_instruction:
            prefix = QUERY_PREFIX if is_query else DOC_PREFIX
            return [prefix + t for t in texts]
        return texts

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Embed texts. Set is_query=True for queries to use query instruction prefix."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch_raw = texts[i : i + self.batch_size]
            batch_raw = _truncate_chars(batch_raw, self.max_tokens * (2 if self._st is not None else 1))
            batch = self._prep_batch(batch_raw, is_query=is_query)
            if self._st is not None:
                vecs = self._st.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            else:
                vecs = self._remote(batch)
            out.append(np.asarray(vecs, dtype=np.float32))
        arr = np.vstack(out) if out else np.zeros((0, 0), dtype=np.float32)
        # Ensure normalized (remote may already be normalized, but re-normalize)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query], is_query=True)[0]

    def _remote(self, batch: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        alcf = "alcf.anl.gov" in self.url
        key = os.environ.get("KB_EMBED_API_KEY") or (os.environ.get("ALCF_AI_TOKEN") if alcf
                                                     else os.environ.get("KB_LLM_API_KEY"))
        if alcf and not key:
            raise RuntimeError("the ALCF inference service needs a token: export ALCF_AI_TOKEN=<token> "
                               "(see docs/ALCF_INFERENCE.md)")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            self.url.rstrip("/") + "/embeddings",
            data=json.dumps({"model": self.model, "input": batch}).encode(),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.load(r)["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]


def embedder_from_env() -> Embedder | None:
    model = os.environ.get("KB_EMBED_MODEL")
    if not model:
        return None
    batch = int(os.environ.get("KB_EMBED_BATCH", "32"))
    url = os.environ.get("KB_EMBED_URL")
    if url == "alcf":
        from .agent.chat_backend import ALCF_URL
        url = ALCF_URL
    return Embedder(model, url=url, batch_size=batch)
