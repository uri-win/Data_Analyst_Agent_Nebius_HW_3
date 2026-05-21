.DEFAULT_GOAL := help

UV     ?= uv
PYTHON ?= $(UV) run python

SESSION ?= default
USER    ?= default
HOST    ?= 127.0.0.1
PORT    ?= 8000

.PHONY: help install env run mcp mcp-http ui clean clean-cache clean-memory reset

## help: show this list of targets
help:
	@awk 'BEGIN {FS = ":.*## "; printf "Targets:\n"} /^##/ {sub(/^## /, ""); print "  " $$0}' $(MAKEFILE_LIST)

## install: install dependencies via uv sync
install:
	$(UV) sync

## env: copy .env.example to .env if missing
env:
	@test -f .env || (cp .env.example .env && echo "Created .env — fill in NEBIUS_API_KEY")

## run: launch the CLI (override SESSION=<id> and/or USER=<id>; defaults: 'default')
run:
	$(PYTHON) main.py --session $(SESSION) --user $(USER)

## mcp: run the FastMCP server over stdio (for Claude Desktop / inspector)
mcp:
	$(PYTHON) -m data_analyst_agent.mcp_server

## mcp-http: run the FastMCP server over HTTP on $(HOST):$(PORT)
mcp-http:
	$(PYTHON) -m data_analyst_agent.mcp_server --http --host $(HOST) --port $(PORT)

## ui: launch the Streamlit chat UI
ui:
	$(UV) run streamlit run streamlit_app.py

## clean-cache: remove the local parquet dataset cache
clean-cache:
	rm -rf .cache

## clean-memory: remove the SQLite conversation checkpoint database
clean-memory:
	rm -f agent_memory.db agent_memory.db-shm agent_memory.db-wal

## clean-profiles: remove all per-user profile files
clean-profiles:
	rm -rf profiles

## clean: remove caches and __pycache__ dirs
clean: clean-cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +

## reset: full reset — caches + memory db + profiles
reset: clean clean-memory clean-profiles
