# Decisions and deviations from the pre-analysis plan

The plan (`docs/pre_analysis_plan.pdf`) was written before the experiments. This file lists
the major changes made since, with the reason and the effect on results. Minor
implementation choices (tuning grids, scoring precision, file formats) are documented in the
configs and code instead. Paper sections refer to `paper/main.tex`.

## Data

| What changed | Plan said | Why | Effect on results |
|---|---|---|---|
| Pets and UF-P2 are PLUS's released files (checksums in `infra/get_data.sh`), and only each row's target pair (`reward_prompt`, `chosen`, `rejected`) is scored | PLUS's released preprocessing; scored pairs not specified | The row counts match PLUS's paper, so accuracies are comparable. The files' other pairs are unfair tests: on Pets each is one of the user's own past comparisons, so the answer is in the prompt; on UF-P2 they come from fewer than 100 pairs reused across rows, most of which appear in training histories | Yes: keeps the reproduction comparable |
| A UF-P2 user is a (history, type) pair. Probes fit only on question sets unseen in test | Each user's type is known; no history seen at both fit and test time | Discovery: in 11.7% of UF-P2 test rows both types have the same labeled history, so no method can read the type from it (best possible type probe: 94.2%). 1422 of 1881 test histories also occur in training, so UF-P2 test users are not new users | Yes: caps the type probe; sets the perfect-use flip rate to 24.0% of pairs, not 27% |
| UF-P2 accuracy is also reported on the disagree subset (1082 of 2000 test pairs, where the two types prefer different responses) | Not specified | Discovery: PLUS describes a "controversial subset", but the released test file keeps 918 pairs where both types agree. Shared BT scores exactly 50% on disagree pairs, and its pooled 59.1% matches PLUS's 58.1%, so published UF-P2 gains mix in pairs where personalization cannot matter | Yes: how UF-P2 gains are read (paper Sec. 4.1, App. A) |
| PRISM: known users only (1000 people, 20 training rows and 1 test row each) | Known users and new users | PLUS's release has no new-user split, and a split of our own would not match PLUS's unreleased one | Yes: no new-user results |
| PRISM families: gender, age group, region (categories under 10% merged; non-binary, 1.6%, left out), the 8 stated-preference ratings as one family, and topic (k-means on MiniLM embeddings of each history's prompts). Probes fit on half of the people and test on the other half | Gender, age, region, stated preferences, prompt topic; merge small categories | Small groups make probes noisy, and a 16-person non-binary class cannot be merged into another gender. Every test person is also a training person, so the UF-P2 split rule would keep almost everyone on both sides | Yes: findings may not hold for merged or dropped groups (paper Sec. 3.2) |

## Methods

| What changed | Plan said | Why | Effect on results |
|---|---|---|---|
| VPL runs on Qwen2.5-0.5B through a patched copy of its code (six changes, listed in the README), at its own learning rate 3e-4 | Same backbone for every method; PLUS's hyperparameters | PLUS released no VPL code. Upstream VPL crashed in training, knew only GPT-2 and Llama sizes, padded with eos and never passed the seed. At PLUS's 9e-6, VPL stayed near chance on Pets validation (0.57); at 3e-4 it reached 1.0. PLUS's own sweep includes 3e-4 | Yes: VPL is not an exact reproduction |
| The use test is resample ablation for every method: each test user's history (ICL), summary (PLUS) or z (VPL) is swapped for a donor's, with a same-class control donor. LEACE is kept as a secondary check for VPL only | LEACE erasure of each family, for every method | Hidden-state LEACE failed the Pets check for ICL and PLUS (gain share 0.01 and 0.00; VPL 1.08), even with one eraser per token id. The Pets type is carried by which tokens appear where, which no linear eraser on a single hidden state can remove. Resampling removes a family completely by construction | Yes: the main use test (paper Sec. 3.3, App. B) |
| Headline of the use test: accuracy change and the share of predictions each swap flips (resampled minus control). The gain share is reported only when the gain is at least 0.5 points. The residual uses a lookalike swap (donors that match the user on every family) | Gain share of each family as the headline; residual = 1 − share of all families | Decided before any PRISM test result: PRISM validation showed no gain, and a ratio over a near-zero or negative gain is meaningless. Flips separate "ignores the family" from "reads it to no net benefit". Per-family shares overlap, so they cannot be summed into a residual | Yes: how null results are read on PRISM and UF-P2 |
| ICL prompt closes with "In the following conversation, keep this in mind to personalize your response." | Not specified | PLUS's ICL prompts (ICLR version, App. K) were found after the runs; only the closing sentence differs, and ICL on UF-P2 matches its published accuracy within noise | Small |

## Further checks added after first results

| What changed | Plan said | Why | Effect on results |
|---|---|---|---|
| Profile-only reference on PRISM: the reward model reads the person's survey answers as text instead of a history; trained, scored and resampled | Fallback in the plan's risk table if the PRISM gain is near zero | Added before any PRISM test result. If it beats the history methods, the signal exists and the encoders miss it; if it ties shared BT, the data limits personalization | Yes: separates data from model failures (paper Sec. 3.4) |
| Planted-signal check `prism_planted`: every woman's scored pair reversed. Shared BT and profile only, seed 0. Pre-set reading: the model can use a stated trait if profile beats shared BT by 5 points or more with a CI above 0 | Not in the plan | Swapping a whole survey flipped only about 1.3% of the profile model's predictions. That fits "survey traits do not predict preferences" and "the model cannot condition on them"; a planted signal separates the two | Reported with a caveat: no gain (−2.0 [−5.6, 1.6]), but the design was too hard to read (next row) |
| Planted-signal check `prism_planted_short`: every woman prefers the shorter response; men keep their real labels. Same pre-set reading | The reversal check (row above) | A full reversal cancels the shared quality signal and asks for a gated reversal in 78 updates. Response length is a simple feature, and men's labels keep the quality signal | Yes: profile gains 10.0 points, so PRISM's null is a data limit (paper Sec. 4.5) |
| Training accuracy is recorded for every final run (`results/train_accuracy.csv`) | Not in the plan | Prompted by P-TTT, whose ICL fits UF-P-2 training data but not test. Tells memorization of training users apart from failing to use the type | Discovery: every method is at 50% on UF-P2 disagree pairs even on training users, so the failure is underfitting the type, not memorization (paper App. E) |
| UF-P2 type oracle: the user's true type stated in the prompt | Not in the plan | Tells "the model can use the type when given it plainly" apart from "the data leaves no headroom" | Yes: an upper reference on UF-P2 (paper App. E) |
| New method `axes`: a shared reward plus 4 per-user weights fit to the history, audited the same way. Pets and UF-P2, seed 0 | Not in the plan | Designed from the audit's UF-P2 finding (type encoded but unused), as an example of using the audit to guide a method | Adds rows only (paper App. D) |

## Scale

| What changed | Plan said | Why | Effect on results |
|---|---|---|---|
| Seeds: 3 for UF-P2 and PRISM, every method and stage; 1 for Pets, the planted checks, LEACE and `axes`. Probe CIs are t-intervals over seeds | 5 seeds per dataset and method; user-level bootstrap CIs | GPU budget. The plan's own fallback is 3 PRISM seeds. Every Pets method scores 100% and passes the check at seed 0. Per-pair results use the user bootstrap; probe scores are per seed, so their CIs are over seeds | Yes: CIs wider than planned; 1-seed rows carry no seed variation |
| Epochs (and VPL's learning rate) chosen on held-out validation users; ties go to the fewest epochs; grids cut where the choice could no longer change. Chosen values: `dataset.tuned` in `configs/dataset/*.yaml` | Not specified | PLUS reports no epoch counts | Yes: paper App. F |
| Compute: two RTX 4090 pods, about 170 GPU-hours | About 100 GPU-hours on one RTX 4090 | Actual use | No |
| Raw-history reference (the 3B model asked to state the user's attribute from the raw history) built for UF-P2's type only | For every dataset and family | Not built for PRISM; there the profile-only reference tests whether the attributes matter at all | No PRISM raw-history row |
