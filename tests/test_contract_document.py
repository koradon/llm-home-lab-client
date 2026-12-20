from typing import Any

import pytest
from openapi_spec_validator import validate

from llm_home_lab_client import load_contract
from llm_home_lab_client.contract import HTTP_METHODS

EXPECTED_OPERATIONS = {
    ("get", "/health"),
    ("get", "/v1/node/capabilities"),
    ("get", "/v1/node/status"),
    ("post", "/v1/node/switch"),
    ("post", "/v1/node/vacate"),
    ("post", "/v1/node/release"),
    ("post", "/v1/nodes/announce"),
    ("post", "/v1/chat/completions"),
    ("get", "/props"),
    ("get", "/models"),
    ("get", "/slots"),
    ("post", "/tokenize"),
    ("post", "/apply-template"),
}

PASSTHROUGH_PATHS = {
    "/v1/chat/completions",
    "/props",
    "/models",
    "/slots",
    "/tokenize",
    "/apply-template",
}

NODE_PATHS = {
    "/v1/node/capabilities",
    "/v1/node/status",
    "/v1/node/switch",
    "/v1/node/vacate",
    "/v1/node/release",
    "/v1/nodes/announce",
}


@pytest.fixture(scope="module")
def document() -> dict[str, Any]:
    return load_contract()


def _operations(document: dict[str, Any]) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path, item in document["paths"].items():
        for method in HTTP_METHODS:
            if method in item:
                found.add((method, path))
    return found


def test_document_is_valid_openapi_31(document: dict[str, Any]) -> None:
    assert document["openapi"] == "3.1.0"

    validate(document)


def test_contract_version_is_one(document: dict[str, Any]) -> None:
    assert document["info"]["version"] == "1"

    version_schema = document["components"]["schemas"]["ContractVersion"]

    assert version_schema == {"type": "string", "const": "1"}


def test_document_covers_exactly_the_named_operations(document: dict[str, Any]) -> None:
    operations = _operations(document)

    assert operations == EXPECTED_OPERATIONS


def test_health_is_public_and_node_operations_require_bearer(document: dict[str, Any]) -> None:
    health = document["paths"]["/health"]["get"]

    assert health["security"] == []
    for path, method in [(p, m) for m, p in EXPECTED_OPERATIONS if p != "/health"]:
        operation = document["paths"][path][method]
        assert "security" not in operation, f"{method} {path} must inherit the bearer default"
    assert document["security"] == [{"bearerAuth": []}]
    assert document["components"]["securitySchemes"]["bearerAuth"]["scheme"] == "bearer"


def test_passthrough_operations_are_tagged(document: dict[str, Any]) -> None:
    tagged = {
        path
        for path, item in document["paths"].items()
        for method in HTTP_METHODS
        if method in item and "passthrough" in item[method].get("tags", [])
    }

    assert tagged == PASSTHROUGH_PATHS


def test_node_operations_are_not_tagged_passthrough(document: dict[str, Any]) -> None:
    tagged = {
        path
        for path, item in document["paths"].items()
        for method in HTTP_METHODS
        if method in item and "passthrough" in item[method].get("tags", [])
    }

    assert tagged.isdisjoint(NODE_PATHS)


@pytest.mark.parametrize(
    ("method", "path", "statuses"),
    [
        ("post", "/v1/node/switch", {"202", "200", "400", "404", "409", "412", "413"}),
        ("post", "/v1/node/vacate", {"200", "202", "400", "403", "409", "413"}),
        ("post", "/v1/node/release", {"202", "204", "400", "403", "413"}),
    ],
)
def test_node_moves_declare_their_statuses(
    document: dict[str, Any], method: str, path: str, statuses: set[str]
) -> None:
    responses = set(document["paths"][path][method]["responses"])

    assert responses >= statuses


@pytest.mark.parametrize("path", sorted(PASSTHROUGH_PATHS))
def test_passthrough_operations_declare_the_engine_failure_statuses(
    document: dict[str, Any], path: str
) -> None:
    item = document["paths"][path]
    responses = set(next(item[m]["responses"] for m in HTTP_METHODS if m in item))

    assert responses >= {"200", "403", "502", "503"}


def test_policy_records_approved_numbers(document: dict[str, Any]) -> None:
    policy = document["components"]["schemas"]["Policy"]["properties"]

    defaults = {name: schema["default"] for name, schema in policy.items()}

    assert defaults == {
        "default_engine": "llama-cpp",
        "default_model": "gemma-4-e4b",
        "default_holder_ttl_s": 180,
        "drain_timeout_s": 180,
        "warm_switch_timeout_s": 300,
        "cold_warmup_timeout_s": 1200,
    }


def test_servers_use_generic_example_hosts(document: dict[str, Any]) -> None:
    urls = [server["url"] for server in document["servers"]]

    assert urls == ["http://node-a.example:8081"]


def test_policy_timings_share_the_maximum_of_the_request_field_they_fill(
    document: dict[str, Any],
) -> None:
    # The node reads its ceilings from SwitchRequest alone, and the gateway sends the policy
    # timings back as switch and vacate fields, so every copy of a maximum has to agree.
    schemas = document["components"]["schemas"]
    switch = schemas["SwitchRequest"]["properties"]
    vacate = schemas["VacateRequest"]["properties"]
    policy = schemas["Policy"]["properties"]
    copies = {
        "VacateRequest.ttl_s": (vacate["ttl_s"], switch["ttl_s"]),
        "VacateRequest.drain_timeout_s": (vacate["drain_timeout_s"], switch["drain_timeout_s"]),
        "Policy.default_holder_ttl_s": (policy["default_holder_ttl_s"], switch["ttl_s"]),
        "Policy.drain_timeout_s": (policy["drain_timeout_s"], switch["drain_timeout_s"]),
        "Policy.warm_switch_timeout_s": (
            policy["warm_switch_timeout_s"],
            switch["warmup_timeout_s"],
        ),
        "Policy.cold_warmup_timeout_s": (
            policy["cold_warmup_timeout_s"],
            switch["warmup_timeout_s"],
        ),
    }

    disagreeing = {
        name: (copy.get("maximum"), source["maximum"])
        for name, (copy, source) in copies.items()
        if copy.get("maximum") != source["maximum"]
    }

    assert disagreeing == {}


def test_switch_vacate_and_release_bound_the_holder_alike(document: dict[str, Any]) -> None:
    # A holder that took the node on a switch has to be accepted again when it vacates or
    # releases, so the three request bodies keep one length range.
    schemas = document["components"]["schemas"]
    ranges = {
        name: (holder.get("minLength"), holder.get("maxLength"))
        for name in ("SwitchRequest", "VacateRequest", "ReleaseRequest")
        for holder in [schemas[name]["properties"]["holder"]]
    }

    assert len(set(ranges.values())) == 1
    assert None not in ranges["SwitchRequest"]
