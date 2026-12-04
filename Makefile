.PHONY: help setup smoke test lint figures status

help:          ## list commands
	@grep -E '^[a-z]+:.*##' Makefile | sed 's/:.*## /\t/'

setup:         ## install exact env (uv.lock) incl. dev tools
	uv sync --extra dev

smoke:         ## 1-min CPU end-to-end audit on synthetic data with known answer
	WANDB_MODE=disabled uv run python scripts/smoke.py

test:          ## unit tests
	uv run --extra dev pytest -q

lint:          ## style check
	uv run --extra dev ruff check src scripts tests

figures:       ## regenerate every paper figure/table from results/*.csv
	@for f in scripts/figures/*.py; do [ -e "$$f" ] || continue; echo "$$f"; uv run python $$f || exit 1; done

status:        ## which runs exist and finished
	@find outputs -name meta.json 2>/dev/null | sort | while read f; do \
	  printf "%-60s %s\n" "$$(dirname $$f)" "$$(grep -o '"status": "[a-z]*"' $$f | cut -d'"' -f4)"; done
