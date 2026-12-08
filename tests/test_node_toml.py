import tomllib
from pathlib import Path
from typing import Any

from llm_home_lab_client import load_contract

NODE_TOML = Path(__file__).resolve().parents[1] / "node.toml"


def _load_node_toml() -> dict[str, Any]:
    with NODE_TOML.open("rb") as handle:
        data: dict[str, Any] = tomllib.load(handle)
    return data


def test_node_toml_policy_matches_contract_defaults() -> None:
    config = _load_node_toml()
    contract = load_contract()
    defaults = {
        name: schema["default"]
        for name, schema in contract["components"]["schemas"]["Policy"]["properties"].items()
    }

    policy = config["policy"]

    assert policy == defaults


def test_node_toml_declares_contract_version_one() -> None:
    config = _load_node_toml()

    assert config["node"]["contract_version"] == "1"


def test_node_toml_uses_only_generic_hosts() -> None:
    config = _load_node_toml()

    base_url = config["node"]["base_url"]
    listens = [engine["listen"] for engine in config["engines"].values()]

    assert base_url.startswith("http://node-a.example:")
    assert all(listen.startswith("http://node-a.example:") for listen in listens)
