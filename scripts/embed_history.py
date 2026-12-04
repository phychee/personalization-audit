"""embed_history: cache the fixed Qwen embeddings that VPL's encoder reads (GPU).

    python scripts/embed_history.py --dataset pets

Reads:   data/processed/<dataset>/embed_texts.jsonl
Writes:  outputs/embed_history/<dataset>/vpl/seed0/
           embeddings.npy      (n_texts, 896) float32, row i <-> texts.jsonl line i
           texts.jsonl         the texts, copied so the cache is self-describing

As in VPL's code: the untrained backbone's last hidden state at each text's last token.
"""
import argparse
import json
import shutil

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from zaudit.config import compose
from zaudit.run import REPO_ROOT, start_run


@torch.no_grad()
def last_token_embeddings(model, tokenizer, texts: list[str], max_length: int = 1024) -> np.ndarray:
    """One text at a time, so there is no padding to get wrong."""
    out = []
    for text in texts:
        ids = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")["input_ids"]
        hidden = model(input_ids=ids.to(model.device)).last_hidden_state
        out.append(hidden[0, -1].float().cpu().numpy())
    return np.stack(out)


def main(cfg: dict) -> None:
    """Embed every unique history text with the untrained backbone and cache the result."""
    src = REPO_ROOT / "data/processed" / cfg["dataset"]["name"] / "embed_texts.jsonl"
    with open(src, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f]

    run = start_run("embed_history", cfg)
    name = cfg["model"]["reward_model"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
    emb = last_token_embeddings(model, tokenizer, texts)
    np.save(run.path("embeddings.npy"), emb)
    shutil.copyfile(src, run.path("texts.jsonl"))
    run.finish({"n_texts": len(texts), "dim": int(emb.shape[1])})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["pets", "uf_p2", "prism"])
    main(compose(ap.parse_args().dataset, "vpl", seed=0))
