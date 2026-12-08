# llm-home-lab-client

Node-side client skeleton for the llm-home-lab OpenAPI v1 contract.

- `contract/openapi-v1.json` is the source of truth for `contract_version` `"1"`.
- `node.toml` holds documentation examples only; all hosts are generic placeholders.
- `src/llm_home_lab_client` loads the contract. It implements no server, proxy, or supervisor.

Checks:

    uv run pytest
    uv run ruff check .
    uv run mypy
