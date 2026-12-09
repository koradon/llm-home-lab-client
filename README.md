# llm-home-lab-client

Node-side client for the llm-home-lab OpenAPI v1 contract.

- `contract/openapi-v1.json` is the only contract source for `contract_version` `"1"`. Nothing here edits it.
- `src/llm_home_lab_client` loads the contract and runs the node service:
  - supervisor: starts the default llama.cpp engine, switches models through `POST /v1/node/switch`, and stops child engines by killing their process group;
  - proxy on `0.0.0.0:8081`: public `/health`, and the node operations and engine passthrough behind one shared bearer token;
  - catalog and passive telemetry: scans `models.ini`, the GGUF cache, the Hugging Face cache, and splash's `/ready` and `/status`; reads memory pressure, swap, and slot counts without blocking requests;
  - announce client: `POST /v1/nodes/announce` to the gateway at start and on each catalog change;
  - a bounded `brew update && brew upgrade` at service start.
- `node.toml` is a documentation example. Every host, path and command in it is a placeholder. The bearer token is not stored in it: `node.token_env` names the environment variable that holds it.

Run the service on a node, with the token in the environment:

    LLM_HOME_LAB_TOKEN=... uv run llm-home-lab-node --config /path/to/node.toml

Checks:

    uv run pytest
    uv run ruff check .
    uv run mypy

Tests use process fakes (`tests/fakes/fake_engine.py`) in place of llama-server and splash. They never launch a real engine, splash, brew, or the production orchestrator.
