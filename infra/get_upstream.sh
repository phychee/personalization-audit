#!/usr/bin/env bash
# Copy PLUS and VPL code into third_party/ at pinned commits. Run once, from repo root.
# CPU only; no GPU needed. Then: git add third_party && git commit.
set -euo pipefail
PLUS_SHA=0f99332fe66b8dea9b0b08ad20ca2562ffcf06e5   # checked 2026-11-14
VPL_SHA=fdfdfa767752b5af7f89f2e6ab6989c1953062c9    # checked 2026-11-14

vendor () {  # vendor <url> <sha> <dest>
  tmp=$(mktemp -d)
  git clone -q "$1" "$tmp"
  git -C "$tmp" checkout -q "$2"
  rm -rf "$tmp/.git" "$3"
  mv "$tmp" "$3"
  echo "vendored $1 @ $2 -> $3"
}
vendor https://github.com/nam630/pluralistic_user_summary_public "$PLUS_SHA" third_party/plus
vendor https://github.com/WEIRDLabUW/vpl_llm "$VPL_SHA" third_party/vpl
echo "next: git add third_party && git commit -m 'vendor: PLUS @ ${PLUS_SHA:0:7}, VPL @ ${VPL_SHA:0:7}, unmodified'"
