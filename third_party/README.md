# Vendored upstream code

We copy upstream repos in (vendor) rather than using git submodules: one `git clone`
gets everything on a fresh RunPod pod, and our changes show up as normal diffs.

Run `bash infra/get_upstream.sh` (does the steps below for both repos at pinned commits). Manual version:

```bash
git clone https://github.com/nam630/pluralistic_user_summary_public /tmp/plus
(cd /tmp/plus && git rev-parse HEAD)          # record below
rm -rf /tmp/plus/.git && cp -r /tmp/plus third_party/plus
git add third_party/plus && git commit -m "vendor: PLUS upstream @ <sha>, unmodified"
```

Every change we made to the copied code is listed, with its reason, in the main
README's "Attribution and changes to third-party code" section.

| Dir | Upstream | Commit | License | What it gives us |
|---|---|---|---|---|
| `plus/` | github.com/nam630/pluralistic_user_summary_public | `0f99332` | Apache-2.0 (LICENSE included) | OpenRLHF fork: `train_rm` for shared BT, ICL, PLUS-untrained; `personalized_dataset.py`; summaries via vLLM |
| `vpl/`  | github.com/WEIRDLabUW/vpl_llm | `fdfdfa7` | **none in repo**: we cite the paper | VPL encoder + reward model (`hidden_context/`), Pets / UF-P2 generation |

Notes:
- The PLUS repo has no VPL implementation, and VPL's code defaults to GPT-2. Our VPL runs a
  patched copy adapted to Qwen2.5-0.5B and PLUS's data; the main README lists each change,
  and `docs/DECISIONS.md` (Methods) gives the reasons.
- PLUS's README trains reward models with Llama-3.2-1B; its paper's numbers use
  Qwen2.5-0.5B-Instruct, which we use.
- Both repos keep data on Google Drive (`infra/get_data.sh`).
- Their pins conflict, so each has its own environment (`third_party/<repo>/.venv`: PLUS on
  Python 3.11, VPL on 3.10), built by `infra/setup_upstream_envs.sh`. `scripts/train.py` calls
  them by path; `scripts/summarize.py` runs inside the PLUS environment.
