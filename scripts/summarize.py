"""summarize: the frozen 3B pass (GPU). Runs in the PLUS environment, which has vLLM:

    third_party/plus/.venv/bin/python scripts/summarize.py --dataset pets

Reads:   data/processed/<dataset>/llm_prompts.jsonl
Writes:  outputs/summarize/<dataset>/plus_untrained/seed0/generations.jsonl
           id, task, text      task=summary (z of PLUS-untrained)
                               task=type    (raw-history reference, UF-P2 only)

One pass, shared by every reward-model seed: the summarizer is frozen.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # zaudit is not installed in the PLUS environment

from zaudit.config import compose
from zaudit.run import start_run

# Summaries follow PLUS's README (max_tokens=1024, vLLM's default temperature of 1.0).
# The type question is a measurement, so it is greedy.
SAMPLING = {
    "summary": {"max_tokens": 1024},
    "type": {"max_tokens": 8, "temperature": 0.0},
}


def main(cfg: dict) -> None:
    """Generate one summary per history (and UF-P2 type answers) with the frozen summarizer."""
    from vllm import LLM, SamplingParams

    with open(ROOT / "data/processed" / cfg["dataset"]["name"] / "llm_prompts.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    run = start_run("summarize", cfg)
    llm = LLM(model=cfg["model"]["summarizer"], task="generate", max_model_len=16384, seed=cfg["seed"])
    tokenizer = llm.get_tokenizer()
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": r["content"]}],
                                             tokenize=False, add_generation_prompt=True)
               for r in rows]
    outputs = llm.generate(prompts, [SamplingParams(**SAMPLING[r["task"]]) for r in rows])

    with open(run.path("generations.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": r["id"], "task": r["task"], "text": out.outputs[0].text}) + "\n"
                     for r, out in zip(rows, outputs))
    run.finish({"n": len(rows),
                "n_empty": sum(not out.outputs[0].text.strip() for out in outputs)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["pets", "uf_p2", "prism"])
    main(compose(ap.parse_args().dataset, "plus_untrained", seed=0))
