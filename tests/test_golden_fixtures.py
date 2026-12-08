import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import ValidationError

from llm_home_lab_client import load_contract
from llm_home_lab_client.contract import (
    get_operation,
    get_response,
    validate_request_body,
    validate_response_body,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures"
FIXTURE_PATHS = sorted(FIXTURE_DIR.glob("*.json"))


@pytest.fixture(scope="module")
def document() -> dict[str, Any]:
    return load_contract()


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        fixture: dict[str, Any] = json.load(handle)
    return fixture


def _fixture_ids() -> list[str]:
    return [path.stem for path in FIXTURE_PATHS]


def test_every_operation_has_a_golden_fixture(document: dict[str, Any]) -> None:
    covered = set()
    for path in FIXTURE_PATHS:
        operation = _load(path)["operation"]
        covered.add((operation["method"].lower(), operation["path"]))

    expected = {(method, path) for path, item in document["paths"].items() for method in item}

    assert covered == expected


@pytest.mark.parametrize("fixture_path", FIXTURE_PATHS, ids=_fixture_ids())
def test_golden_fixture_matches_contract(document: dict[str, Any], fixture_path: Path) -> None:
    fixture = _load(fixture_path)
    method = fixture["operation"]["method"].lower()
    path = fixture["operation"]["path"]
    status = fixture["status"]

    operation = get_operation(document, path, method)

    assert status in operation["responses"]

    if "request_body" in fixture and fixture.get("request_valid", True) is False:
        with pytest.raises(ValidationError):
            validate_request_body(document, path, method, fixture["request_body"])
    elif "request_body" in fixture:
        validate_request_body(document, path, method, fixture["request_body"])
    else:
        assert "requestBody" not in operation

    if "response_body" in fixture:
        validate_response_body(document, path, method, status, fixture["response_body"])
    else:
        assert "content" not in get_response(document, path, method, status)


def test_invalid_switch_request_is_rejected(document: dict[str, Any]) -> None:
    fixture = _load(FIXTURE_DIR / "node_switch.202.json")
    body = {**fixture["request_body"]}
    del body["holder"]

    with pytest.raises(ValidationError):
        validate_request_body(document, "/v1/node/switch", "post", body)


def test_unknown_status_field_is_rejected(document: dict[str, Any]) -> None:
    fixture = _load(FIXTURE_DIR / "node_status.200.json")
    body = {**fixture["response_body"], "unexpected": True}

    with pytest.raises(ValidationError):
        validate_response_body(document, "/v1/node/status", "get", "200", body)


def test_passthrough_body_is_not_validated_locally(document: dict[str, Any]) -> None:
    body = {"anything": ["goes", 1, None]}

    validate_response_body(document, "/props", "get", "200", body)


@pytest.mark.parametrize(
    ("base_url", "accepted"),
    [
        ("http://node-a.example:8081", True),
        ("https://node-a.example", True),
        ("http://node-a.example:8081/", True),
        ("node-a.example:8081", False),
        ("ftp://node-a.example", False),
        ("http://node-a.example:8081 ", False),
        ("http://node-a.example\t:8081", False),
        ("http://node-a.example:8081\n", False),
        ("http://:8081", False),
        ("http://node-a.example:65535", True),
        ("http://node-a.example:65536", False),
        ("http://node-a.example:99999", False),
        ("http://user@node-a.example:8081", False),
        ("http://node-a.example\\evil.example:8081", False),
    ],
)
def test_announce_base_url_must_be_absolute_http_url(
    document: dict[str, Any], base_url: str, accepted: bool
) -> None:
    fixture = _load(FIXTURE_DIR / "announce.202.json")
    body = {**fixture["request_body"], "base_url": base_url}

    if accepted:
        validate_request_body(document, "/v1/nodes/announce", "post", body)
    else:
        with pytest.raises(ValidationError):
            validate_request_body(document, "/v1/nodes/announce", "post", body)


@pytest.mark.parametrize(
    ("holder_expires_at", "accepted"),
    [
        ("2026-12-08T12:03:00Z", True),
        (None, True),
        ("2026-12-08T12:03:00+01:00", False),
        ("2026-12-08 12:03:00Z", False),
        ("2026-12-08T12:03:00Z\n", False),
        ("2026-13-45T99:99:99Z", False),
        ("2026-02-31T00:00:00Z", False),
        ("2026-04-31T00:00:00Z", False),
    ],
)
def test_status_holder_expires_at_is_utc_timestamp(
    document: dict[str, Any], holder_expires_at: str | None, accepted: bool
) -> None:
    fixture = _load(FIXTURE_DIR / "node_status.200.json")
    body = {**fixture["response_body"], "holder_expires_at": holder_expires_at}

    if accepted:
        validate_response_body(document, "/v1/node/status", "get", "200", body)
    else:
        with pytest.raises(ValidationError):
            validate_response_body(document, "/v1/node/status", "get", "200", body)
