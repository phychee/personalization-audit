"""prepare_data: turn PLUS's released Pets / UF-P2 / PRISM files into what every method reads. CPU.

Reads:   data/raw/plus/<dataset>/{train,test}.jsonl        (bash infra/get_data.sh [prism])
         data/raw/prism/survey.jsonl                         (PRISM only: user attributes)
Writes:  data/processed/<dataset>/
           examples.parquet      one row per target pair (columns: zaudit.data.build_examples;
                                 PRISM adds gender, age_group, region, sp_*, topic)
           llm_prompts.jsonl     for summarize: summary prompts, plus the UF-P2 type question
           embed_texts.jsonl     for embed_history: the unique history responses VPL's encoder reads
           topics.json           PRISM only: each topic's top terms, to name them in the paper
prism_planted, prism_planted_short: processed PRISM with one group's scored pairs relabelled
(zaudit.data.plant); examples.parquet only. Run after prism.
"""
import argparse
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from zaudit.config import compose
from zaudit.data import (
    build_examples,
    history_topics,
    plant,
    prism_attributes,
    type_question,
    vpl_text,
)
from zaudit.pipeline import load_examples
from zaudit.run import REPO_ROOT

# Sentence embeddings for PRISM's topics: small enough for CPU, pinned so topics are reproducible.
TOPIC_MODEL = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")


@torch.no_grad()
def embed_prompts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Mean-pooled MiniLM states, as its model card prescribes."""
    name, revision = TOPIC_MODEL
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision).eval()
    out = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start : start + batch_size], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
        mask = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((model(**enc).last_hidden_state * mask).sum(1) / mask.sum(1)).numpy())
    return np.concatenate(out)


def write_jsonl(path, rows) -> None:
    """Write `rows` to `path`, one JSON object per line."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def prepare(dataset: str) -> None:
    """Build data/processed/<dataset>/ from the raw files (planted variants: from processed PRISM)."""
    if dataset.startswith("prism_planted"):
        spec = compose(dataset, "shared_bt", 0)["dataset"]["planted"]
        prism = load_examples("prism")
        df = plant(prism, spec["column"], spec["group"], spec.get("mode", "reverse"))
        out = REPO_ROOT / "data/processed" / dataset
        out.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / "examples.parquet")
        print(f"[zaudit] {dataset}: {len(df)} rows, {(df.chosen != prism.chosen).sum()} relabelled -> {out}")
        return
    raw = REPO_ROOT / "data/raw/plus" / dataset
    splits = {}
    for split in ("train", "test"):
        with open(raw / f"{split}.jsonl", encoding="utf-8") as f:
            splits[split] = [json.loads(line) for line in f]
    df = build_examples(dataset, splits)

    out = REPO_ROOT / "data/processed" / dataset
    out.mkdir(parents=True, exist_ok=True)
    if dataset == "prism":
        spec = compose("prism", "shared_bt", 0)["dataset"]
        with open(REPO_ROOT / "data/raw/prism/survey.jsonl", encoding="utf-8") as f:
            survey = [json.loads(line) for line in f]
        attributes = prism_attributes(survey, sorted(df.user_id.unique()), spec["min_group_frac"])
        df = df.merge(attributes, on="user_id", how="left", validate="many_to_one")
        df["topic"], terms = history_topics(df.past, spec["topics"]["k"], spec["min_group_frac"], embed_prompts)
        with open(out / "topics.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(terms, f, indent=1)
    df.to_parquet(out / "examples.parquet")

    histories = df.drop_duplicates("history_id")
    prompts = [{"id": h, "task": "summary", "content": c}
               for h, c in zip(histories.history_id, histories.context)]
    if dataset == "uf_p2":
        test = df[df.split == "test"].drop_duplicates("history_id")
        prompts += [{"id": h, "task": "type", "content": type_question(t)}
                    for h, t in zip(test.history_id, test.history)]
    write_jsonl(out / "llm_prompts.jsonl", prompts)

    texts = {vpl_text(p["prompt"], p[side])
             for past in df.past for p in past for side in ("chosen", "rejected")}
    write_jsonl(out / "embed_texts.jsonl", [{"text": t} for t in sorted(texts)])

    print(f"[zaudit] {dataset}: {len(df)} rows, {len(prompts)} LLM prompts, {len(texts)} texts -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", nargs="+", default=["pets", "uf_p2"],
                    choices=["pets", "uf_p2", "prism", "prism_planted", "prism_planted_short"])
    for name in ap.parse_args().dataset:
        prepare(name)
