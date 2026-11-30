"""Frozen text encoders (SPECTER2, bge) and cached, resumable extraction of embeddings.

Extraction runs in blocks of papers; every block is written to disk (Google Drive) as soon as it is done,
so a stopped session (or another Google account) resumes from the first missing block.
"""
import hashlib
import json
import os
import time

import numpy as np

import preprocessing as pp

# hf_id: model on the Hugging Face hub; adapter: task-specific module loaded on top (needs the `adapters` library);
# pooling: CLS token for both; normalize: L2-normalize the output (as recommended by the bge model card).
ENCODERS = {
    "specter2": dict(hf_id="allenai/specter2_base", adapter="allenai/specter2_classification",
                     text="title_sep_abstract", normalize=False),
    "bge": dict(hf_id="BAAI/bge-base-en-v1.5", adapter=None, text="title_abstract", normalize=True),
}


def texts_for(df, encoder: str, sep_token: str = "[SEP]") -> list[str]:
    """Input text of an encoder, after the light cleaning shared by all models.
    SPECTER2 wants `title [SEP] abstract`; bge a plain text (`Title. Abstract`)."""
    if ENCODERS[encoder]["text"] == "title_sep_abstract":
        return [pp.clean_light(t) + sep_token + pp.clean_light(a) for t, a in zip(df["title"], df["abstract"])]
    return pp.build_texts(df)


def cache_name(encoder: str, split: str, ids, max_length: int, tag: str = "") -> str:
    """Name of the cache files: encoder, split, number of papers, a short hash of the paper ids, max length."""
    h = hashlib.md5(",".join(map(str, ids)).encode()).hexdigest()[:8]
    return f"{encoder}{tag}_{split}_n{len(ids)}_{h}_L{max_length}"


class HFEncoder:
    """A frozen Hugging Face encoder with CLS pooling. `encode(texts)` returns float16 embeddings in the input order.
    Not tested here on real models (no GPU/hub in the development sandbox): the notebook runs a smoke test first."""

    def __init__(self, name: str, batch_size: int = 64, max_length: int = 512, use_adapter: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        spec = ENCODERS[name]
        self.name, self.spec, self.max_length, self.batch_size = name, spec, max_length, batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(spec["hf_id"])
        self.sep_token = self.tokenizer.sep_token
        if spec["adapter"] and use_adapter:
            from adapters import AutoAdapterModel
            self.model = AutoAdapterModel.from_pretrained(spec["hf_id"])
            self.model.load_adapter(spec["adapter"], source="hf", load_as=name, set_active=True)
        else:
            self.model = AutoModel.from_pretrained(spec["hf_id"])
        self.model.to(self.device).eval()
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))
        self.gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else None

    def reset_stats(self):
        if self.device == "cuda":
            self.torch.cuda.reset_peak_memory_stats()

    def stats(self) -> dict:
        peak = round(self.torch.cuda.max_memory_allocated() / 1e6) if self.device == "cuda" else None
        return {"peak_vram_mb": peak, "gpu": self.gpu, "batch_size": self.batch_size}

    def _batch(self, texts):
        torch = self.torch
        tok = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt", return_token_type_ids=False).to(self.device)
        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            h = self.model(**tok).last_hidden_state[:, 0]
        h = h.float()
        if self.spec["normalize"]:
            h = torch.nn.functional.normalize(h, p=2, dim=1)
        return h.cpu().numpy().astype(np.float16)

    def encode(self, texts) -> np.ndarray:
        order = np.argsort([len(t) for t in texts], kind="stable")      # similar lengths together: less padding
        out, pos = None, 0
        while pos < len(texts):
            idx = order[pos:pos + self.batch_size]
            try:
                emb = self._batch([texts[i] for i in idx])
            except self.torch.cuda.OutOfMemoryError:                    # smaller batches and try again
                self.torch.cuda.empty_cache()
                if self.batch_size == 1:
                    raise
                self.batch_size = max(1, self.batch_size // 2)
                print("out of GPU memory: batch size is now", self.batch_size)
                continue
            if out is None:
                out = np.empty((len(texts), emb.shape[1]), dtype=np.float16)
            out[idx] = emb
            pos += len(idx)
        return out


def extract_embeddings(texts, encoder, cache_dir: str, name: str, block_size: int = 20000, log=print) -> np.ndarray:
    """Embeddings of `texts` (float16, same order), computed block by block and cached in `cache_dir`.
    A block already on disk is not computed again. `encoder` needs `.encode(list) -> array`; optional
    `.reset_stats()` and `.stats()` (dict, saved with every block: seconds, GPU, peak GPU memory)."""
    os.makedirs(cache_dir, exist_ok=True)
    n_blocks = (len(texts) + block_size - 1) // block_size
    t_start, done_now = time.time(), 0
    for b in range(n_blocks):
        path = f"{cache_dir}/{name}_block{b:04d}.npy"
        if os.path.exists(path):
            continue
        part = texts[b * block_size:(b + 1) * block_size]
        if hasattr(encoder, "reset_stats"):
            encoder.reset_stats()
        t0 = time.time()
        emb = np.asarray(encoder.encode(part), dtype=np.float16)
        secs = time.time() - t0
        meta = {"block": b, "papers": len(part), "seconds": round(secs, 1), **(encoder.stats() if hasattr(encoder, "stats") else {})}
        tmp = path + ".tmp.npy"
        np.save(tmp, emb)
        os.replace(tmp, path)                                            # the block exists only if complete
        json.dump(meta, open(path.replace(".npy", ".json"), "w"))
        done_now += len(part)
        left = len(texts) - (b + 1) * block_size
        rate = done_now / max(time.time() - t_start, 1e-9)
        log(f"{name}: block {b + 1}/{n_blocks} done in {secs / 60:.1f} min ({len(part) / secs:.0f} papers/s)"
            + (f", about {left / rate / 60:.0f} min left" if left > 0 else ""))
    return np.concatenate([np.load(f"{cache_dir}/{name}_block{b:04d}.npy") for b in range(n_blocks)])

def load_cached(cache_dir: str, name: str, n_papers: int, block_size: int = 20000):
    """The embeddings from the cache if all the blocks are there, else None."""
    n_blocks = (n_papers + block_size - 1) // block_size
    paths = [f"{cache_dir}/{name}_block{b:04d}.npy" for b in range(n_blocks)]
    if not all(os.path.exists(p) for p in paths):
        return None
    return np.concatenate([np.load(p) for p in paths])


def block_costs(cache_dir: str, name: str) -> dict:
    """Total cost of an extraction from the files of its blocks (also when it ran in several sessions)."""
    metas = [json.load(open(os.path.join(cache_dir, f))) for f in sorted(os.listdir(cache_dir))
             if f.startswith(name + "_block") and f.endswith(".json")]
    if not metas:
        return {}
    papers, secs = sum(m["papers"] for m in metas), sum(m["seconds"] for m in metas)
    vram = [m["peak_vram_mb"] for m in metas if m.get("peak_vram_mb") is not None]
    return {"papers": papers, "seconds": round(secs, 1), "papers_per_second": round(papers / max(secs, 1e-9), 1),
            "peak_vram_mb": max(vram) if vram else None, "gpus": sorted({m["gpu"] for m in metas if m.get("gpu")})}
