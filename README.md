# z-audit: What do personalized reward models learn about their users?

Personalized reward models score which of two responses a user prefers, using some
representation of that user, called `z` (a history in the prompt, a written summary, or a
learned vector). This repo audits `z` in three such models (ICL, PLUS-untrained, VPL) on three
datasets (Pets, UltraFeedback-P2, PRISM). The research question, from the paper:

> Does the history contain information about the user, does $z$ encode it, and does the reward
> model use it?

The paper is [paper/main.tex](paper/main.tex). Section numbers below refer to it.

## Reproduce the paper without a GPU

Every number in the paper comes from the small CSVs in [results/](results/), which are
committed. Rebuilding the figures and tables from them, and checking the audit code, takes
a few minutes on a CPU. All three systems need [uv](https://docs.astral.sh/uv/).

**Linux** (all GPU runs used Linux):

```bash
uv sync --extra dev        # exact package versions from uv.lock (or: pip install -r requirements.txt)
make figures               # paper/figures/* and paper/tables/generated/* from results/*.csv
make test                  # unit tests
make smoke                 # full audit on a synthetic world with a known answer
```

**macOS** (not tested): the same commands as Linux. `make` comes with the Xcode command line
tools (`xcode-select --install`).

**Windows** (PowerShell, tested; Windows has no `make`):

```powershell
uv sync --extra dev
Get-ChildItem scripts/figures/*.py | ForEach-Object { uv run python $_.FullName }
uv run --extra dev pytest -q
$env:WANDB_MODE = "disabled"; uv run python scripts/smoke.py
```

The smoke run should print eight `PASS` lines. Its synthetic users have one trait that drives
their preferences and one that does not, and the audit must tell the two apart.

The GPU experiments below took about 170 GPU-hours (see [Compute](#compute)).

## Setup for GPU runs

Hardware: one RTX 4090 (24 GB) on RunPod, with a network volume, a container disk of at
least 50 GB, and CUDA 13.0 or newer. Put `WANDB_API_KEY` and `HF_TOKEN` in RunPod Secrets, or
in a `.env` file in the repo root (gitignored).

```bash
git config --global core.fileMode false   # the RunPod volume refuses chmod
git clone https://github.com/phychee/personalization-audit.git /root/z-audit && cd /root/z-audit
bash infra/runpod_setup.sh && exec bash   # main environment (uv)
bash infra/setup_upstream_envs.sh         # separate environments for PLUS and VPL code
WANDB_MODE=disabled python scripts/smoke.py

# Data: download, preprocess, and cache the frozen inputs every method reads
bash infra/get_data.sh prism              # Pets, UF-P2 and PRISM
for d in pets uf_p2 prism; do
  python scripts/prepare_data.py --dataset $d
  third_party/plus/.venv/bin/python scripts/summarize.py --dataset $d   # 3B user summaries (PLUS)
  python scripts/embed_history.py --dataset $d                          # history embeddings (VPL)
done
```

**How runs work.**
- Each step is one script, run per `(dataset, method, seed)`. `infra/sweep.sh <step> <dataset>
  "<methods>" "<seeds>"` runs a grid of them in order and skips runs that already finished.
- Results go to `outputs/<step>/<dataset>/<method>/seed<k>/`, next to the exact config, git
  commit, and metrics. Runs refuse uncommitted code, so commit before running.
- Epochs and learning rates are already tuned on validation data and stored under
  `dataset.tuned` in `configs/dataset/<dataset>.yaml` (paper App. F). Training reads them; no
  tuning is needed. The tuning command is under [Reference: choosing epochs](#reference-choosing-epochs).
- `infra/launch.sh <name> <command>` runs a long command in tmux with a log file;
  `make status` lists finished runs.

## Experiments

Run them in this order: later experiments read earlier outputs. Seeds follow the paper: Pets
and the planted checks use seed 0; UF-P2 and PRISM use seeds 0-2.

### 1. Train the reward models (Sec. 3.1, 4.1; App. C)

Train shared BT (one reward model for everyone, the baseline), the three personalized
methods, and, on PRISM, a profile-only reference that reads the user's survey answers. Each run
also saves one prediction per test pair, which all later experiments compare against.

```bash
bash infra/sweep.sh train pets  "shared_bt icl plus_untrained vpl" 0
bash infra/sweep.sh train uf_p2 "shared_bt icl plus_untrained vpl" "0 1 2"
bash infra/sweep.sh train prism "shared_bt icl plus_untrained vpl profile" "0 1 2"
```

Paper output: reproduction table (Sec. 4.1), comparison with published numbers (App. C).

### 2. Check the audit on Pets (Sec. 4.2)

Pets has a known answer: each user is a "dog" or "cat" person, and that type decides every
preference. A correct audit must find that the models encode the type and that swapping it
removes the personalization gain. This check comes first because it shows the audit works
before it is trusted on real data.

```bash
for s in extract_z probe resample; do bash infra/sweep.sh $s pets "icl plus_untrained vpl" 0; done
python scripts/make_tables.py   # results/resample_shares.csv: passes_check is True for every method
```

### 3. What `z` encodes: probes (Sec. 3.2, 4.3)

For each trait family (user type; on PRISM: gender, age, region, stated preferences, topic),
fit a linear classifier from `z` to the trait on some users and score it on others. Scores
are reported above a shuffled-label baseline, so a probe that only memorizes scores 0.

```bash
for s in extract_z probe; do
  bash infra/sweep.sh $s uf_p2 "icl plus_untrained vpl" "0 1 2"
  bash infra/sweep.sh $s prism "icl plus_untrained vpl" "0 1 2"
done
```

### 4. What the reward model uses: resample ablation (Sec. 3.3, 4.4)

Score each test pair again with another user's `z`: a donor who differs from the user in one
trait and matches them on the rest. If the predictions change, the model uses that trait. A
control swap with a donor who shares the trait measures the noise of swapping itself. The
profile-only reference gets the same test with donors' survey answers.

```bash
bash infra/sweep.sh resample uf_p2 "icl plus_untrained vpl" "0 1 2"
bash infra/sweep.sh resample prism "icl plus_untrained vpl profile" "0 1 2"
```

PRISM resample scores 10k-24k donor rows per family and method. Time one family first, and
lower `audit.resample_donors` in `configs/dataset/prism.yaml` if needed.

### 5. Can a reward model use a stated trait at all? Planted signal (Sec. 3.4, 4.5)

On PRISM nothing is used, so this asks whether the data or the model is to blame. Relabel
PRISM so that one gender prefers the shorter response (`prism_planted_short`, the main check),
or reverse all of that gender's labels (`prism_planted`). If the profile-only model learns this, the model
can use a stated trait, and PRISM's null result comes from the data.

```bash
for d in prism_planted_short prism_planted; do
  python scripts/prepare_data.py --dataset $d    # needs prism prepared first; CPU, seconds
  bash infra/sweep.sh train $d "shared_bt profile" 0
done
```

Result: `results/gains.csv`, method `profile`: its gain over shared BT on the planted data.

### 6. Concept erasure with LEACE (App. B)

An alternative to experiment 4: remove a trait from `z` mathematically and re-score. It passes
the Pets check only for VPL, whose `z` is a single vector, so it is a secondary result.

```bash
for s in extract_z erase; do bash infra/sweep.sh $s pets "icl plus_untrained vpl" 0; done
bash infra/sweep.sh erase uf_p2 vpl 0
bash infra/sweep.sh erase prism vpl 0
```

### 7. Use versus memorization, with a type oracle (App. E)

Compares training and test accuracy to see whether a model memorized its training users
rather than learning to read `z`. The type oracle is told each user's true type directly: an
upper bound on what reading the type can gain. Training accuracy comes from experiment 1.

```bash
for s in train resample; do bash infra/sweep.sh $s uf_p2 type_oracle "0 1 2"; done
```

### 8. Applying the audit: a factor-model reward (App. D)

A new method designed from the audit's findings: one shared reward plus a few per-user weights
fit to the user's history (`src/zaudit/axes.py`). Its `z` is those weights, so it goes
through the same audit.

```bash
for s in train extract_z probe resample; do
  for d in pets uf_p2; do bash infra/sweep.sh $s $d axes 0; done
done
```

### 9. Tables and figures

Collect every run into `results/*.csv`, then draw the paper's figures and generated tables.

```bash
python scripts/make_tables.py
make figures
```

| Paper item | Script | Reads |
|---|---|---|
| Reproduction table (Sec. 4.1) | `scripts/figures/tab_reproduction.py` | `results/accuracy.csv` |
| Accuracy vs. shared BT (App. G) | `scripts/figures/fig_accuracy.py` | `results/accuracy.csv` |
| Probe selectivity (Sec. 4.3) | `scripts/figures/fig_probes.py` | `results/probes.csv` |
| Accuracy change per swapped trait (Sec. 4.2, 4.4) | `scripts/figures/fig_accuracy_change.py` | `results/resample_shares.csv`, `results/residual.csv` |
| Predictions each swap flips (Sec. 4.2, 4.4) | `scripts/figures/fig_flips.py` | `results/resample_shares.csv` |
| Encoded vs. used (App. G) | `scripts/figures/fig_encoded_vs_used.py` | `results/probes.csv`, `results/resample_shares.csv` |
| Use vs. memorization (App. E) | `scripts/figures/fig_memorization.py` | `results/resample_shares.csv`, `results/train_accuracy.csv` |
| Planted-signal table (Sec. 4.5) | `scripts/figures/tab_planted.py` | `results/accuracy.csv`, `results/gains.csv` |

The other tables in `paper/tables/` are written by hand. Every number in them comes from the
CSVs below or from the cited papers, so `make_tables.py` regenerates all of it:

| Paper table | Numbers from |
|---|---|
| Methods audited (Sec. 2) | No results: describes each method |
| Diagnosis per family (Sec. 4.6) | `results/probes.csv` (encoded), `results/resample_shares.csv` (flips), `results/residual.csv` |
| Evaluation subsets (App. A) | `results/accuracy.csv`, column `n_pairs` |
| Ours vs. published (App. C) | `results/accuracy.csv`; published numbers from Nam et al. (2026) |
| PRISM gains in other papers (App. C) | Our row: `results/accuracy.csv` (shared BT), `results/gains.csv`; other rows from the cited papers |
| Factor-model reward (App. D) | `results/accuracy.csv`, `results/train_accuracy.csv`, `results/resample_shares.csv` (flips), `results/probes.csv` |
| Label reversal vs. resample ablation (App. E) | `results/resample_shares.csv` (`flip_resampled`, `flip_full_use`), `results/probes.csv`; P-TTT's numbers from Wang et al. (2026) |
| Hyperparameters (App. F) | `configs/base.yaml`, `configs/dataset/*.yaml`, `configs/method/*.yaml` |

LEACE gain shares (`results/gain_shares.csv`) are reported in App. B text, with no figure.

### Reference: choosing epochs

Not needed to reproduce the paper: the chosen values are already in the configs. This is how
they were chosen, on validation data only (test is never scored). Repeat per dataset; on PRISM
add `profile` to the methods and `train.batch_size=128` to ICL (PLUS's setting).

```bash
d=pets
for e in 1 2 4 8 16; do
  for m in shared_bt icl plus_untrained vpl; do
    python scripts/train.py --dataset $d --method $m tune=true train.epochs=$e
  done
  python scripts/train.py --dataset $d --method vpl tune=true train.epochs=$e train.lr=3e-4
done
grep -H acc_val outputs/tune_*/$d/*/seed0/metrics.json
```

## Repository layout

```
configs/      base.yaml, dataset/*.yaml (incl. tuned epochs), method/*.yaml, exp/smoke.yaml
src/zaudit/   library: data, reward model, probes, resample, erasure, axes, stats, run bookkeeping
scripts/      one script per step, plus figures/
infra/        RunPod setup, data download, tmux launcher, resumable sweeps
third_party/  copied-in PLUS and VPL code (see below)
results/      aggregated CSVs: committed; the single source of the paper's numbers
outputs/      per-run outputs: not committed
docs/         pre-analysis plan; DECISIONS.md lists the major changes from it and why
paper/        LaTeX source, generated figures and table bodies
tests/        unit tests
```

## Compute

Two RunPod RTX 4090 pods (24 GB each), about 170 GPU-hours in total. The 3B summarizer pass
for PLUS-untrained is the most expensive step. Tests, the smoke run, `make_tables.py` and
figures run on a CPU.

| Step | Hardware | Time |
|---|---|---|
| `make test` | CPU | about 20 s |
| `make smoke` | CPU | about 1 min |
| UF-P2 training, 1 epoch (9k pairs), per method | RTX 4090 | shared BT 15 min, PLUS-untrained 16 min, VPL 32-35 min, ICL 38 min |

Training time grows about linearly with epochs. PRISM has twice UF-P2's training pairs and
longer histories.

## Data, models and external code

`infra/get_data.sh` downloads and checksums every data file; the models download on first use.

| Component | Source |
|---|---|
| PLUS, ICL, data processing | [github.com/nam630/pluralistic_user_summary_public](https://github.com/nam630/pluralistic_user_summary_public) |
| VPL, Pets and UF-P2 generation | [github.com/WEIRDLabUW/vpl_llm](https://github.com/WEIRDLabUW/vpl_llm) |
| LEACE | [github.com/EleutherAI/concept-erasure](https://github.com/EleutherAI/concept-erasure) |
| Pets, UF-P2, PRISM pairs | PLUS's released files: [Google Drive folder](https://drive.google.com/drive/folders/17j7tCqWtvOS_4jx9K8ZaoT2cM3mEjk4E) |
| PRISM survey (user attributes) | [huggingface.co/datasets/HannahRoseKirk/prism-alignment](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment) |
| Reward-model backbone | [huggingface.co/Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| Summarizer (PLUS-untrained) | [huggingface.co/Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| PRISM topic embeddings | [huggingface.co/sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

- **Pets, UF-P2:** only each row's target pair is scored; the other pairs in those files would
  be unfair tests (`docs/DECISIONS.md`).
- **PRISM:** known users only: 1000 people, 20 training rows and 1 test row each.

## License

Our code is under the Apache License 2.0 ([LICENSE](LICENSE)). Code in `third_party/` keeps
its upstream license (see below).

## Attribution and changes to third-party code

`third_party/plus` ([github.com/nam630/pluralistic_user_summary_public](https://github.com/nam630/pluralistic_user_summary_public),
commit `0f99332`, Apache-2.0) and `third_party/vpl` ([github.com/WEIRDLabUW/vpl_llm](https://github.com/WEIRDLabUW/vpl_llm),
commit `fdfdfa7`, no license file) are copied in at those commits. LEACE comes from the
`concept-erasure` package (EleutherAI). Every change we made to the copied code is listed here.

**PLUS: no code changes.** The executable bit was removed from the 24 shell scripts in
`examples/scripts/` (no content change). This was not deliberate, and the pipeline never runs
those scripts.

**VPL: six code changes**, all in `hidden_context/`. Together they adapt VPL from GPT-2 to
Qwen2.5-0.5B and PLUS's data (`docs/DECISIONS.md`, Methods).

| File | Change | Why |
|---|---|---|
| `vae_utils.py` | Drop the `mask_chosen` / `mask_rejected` arguments from the `forward()` call in `compute_loss` | `forward()` does not accept them, so upstream training crashes with a `TypeError` |
| `train_llm_vae_preference_model.py` | Read the embedding size from the model config (`hidden_size`) | Upstream hardcodes sizes for GPT-2 and Llama, which are wrong for Qwen |
| `train_llm_vae_preference_model.py` | Use eos as the pad token only when the tokenizer has none | On Qwen, eos is `<\|im_end\|>`; pooling stops at the first pad id, so it would read the wrong token whenever a text contains eos |
| `train_llm_vae_preference_model.py` | Pass `seed` to `TrainingArguments` | Upstream never passes it, so every seed shared the Trainer's default seed |
| `train_llm_vae_preference_model.py` | Remove `use_auth_token=True` | It fails without a Hugging Face token, although Qwen is public |
| both files | Add `--export_path`: write `z`, response embeddings, rewards and decoder weights per pair, for both training and test pairs; skip in-training evaluation and checkpoint saves | The audit must read and swap `z` and re-score pairs; upstream saves only a multi-GB pickle that needs VPL's environment. Without the flag, behavior is unchanged |

Each VPL change was tested by CPU training on a small Qwen model; the export was checked to
re-score pairs exactly.
