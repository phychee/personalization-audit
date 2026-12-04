#!/usr/bin/env bash
# Download and verify raw data. Safe to re-run. Run from the repo root (laptop or pod).
# data/ is gitignored. Everything lands in data/raw/<source>/ untouched; never edit raw files.
#
#   bash infra/get_data.sh          # PLUS's Pets and UF-P2 files (383 MB)
#   bash infra/get_data.sh prism    # also PLUS's PRISM files (347 MB) and PRISM's survey (5 MB)
#
# We use PLUS's released files, not VPL's generator: their row counts match the paper
# (Pets 1970/194, UF-P2 10000/2000), so accuracies are comparable to published ones (paper Sec. 4.1, App. C).
set -euo pipefail

fetch () {  # fetch <path> <google drive id> <sha256>
  local out="data/raw/plus/$1"
  mkdir -p "$(dirname "$out")"
  if [ ! -f "$out" ]; then
    curl -fsSL --retry 3 -o "$out.part" "https://drive.usercontent.google.com/download?id=$2&export=download&confirm=t"
    mv "$out.part" "$out"
  fi
  echo "$3  $out" | sha256sum -c -
}
fetch pets/train.jsonl  14qkTH3CNfi2NacHt7yvGlUoInTjs1G5-  84a102f111df67ceae97f470d4c11e42c7273d7f68026733079d4dbb7540ffc4
fetch pets/test.jsonl   1Y30UoYKP5imjx0AwKnBS-KCPQ3D1R1g_  efbbe1ac3aa7bc375d32514b101ff9a55186e4c887ba8f7cf46b282fbbd2078a
fetch uf_p2/train.jsonl 1YvDr9rCFV0fGfA7mavGnC7uDT1MnO2ff  26c3ce0f5d41456d6975ea0fd32695ef19aa1935184dfdc75e95b5dc39dc55ef
fetch uf_p2/test.jsonl  1S7nHXfe3oTVNz8GTjXPiVi-x-XGUXkQG  4f0ab1a67163f68be1ac7ebaa630f2479223167cd65c228c2e82cf66d999a2a3

if [ "${1:-}" = "prism" ]; then
  fetch prism/train.jsonl 1FhhvVjEGz3QtzOXzeu6w_W8Qwl64YW5D 99b2c2a1e73daf93bebda69e452dfc0e25d6eff5fedae39c23e2de549ecba788
  fetch prism/test.jsonl  1XwBkXwH3tNtaBN4TgZNskTc9gHk__Tbi aea201fa3035f5054e354ef95b15fbcf33d1ee078c80478174c145506896b9dd
  # user attributes; PLUS's user_id is PRISM's
  survey="data/raw/prism/survey.jsonl"
  mkdir -p data/raw/prism
  [ -f "$survey" ] || curl -fsSL --retry 3 -o "$survey" \
    "https://huggingface.co/datasets/HannahRoseKirk/prism-alignment/resolve/18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6/survey.jsonl"
  echo "076f2c9492ead60c1268a30c00f049f20a798528d62ca877eee600b12245f513  $survey" | sha256sum -c -
fi
