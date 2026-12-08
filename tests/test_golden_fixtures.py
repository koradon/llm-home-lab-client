import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import ValidationError

from llm_home_lab_client import load_contract
from llm_home_lab_client.contract import (
    get_operation,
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
        assert "content" not in operation["responses"][status]


def test_no_content_response_has_no_body_fixture() -> None:
    fixture = _load(FIXTURE_DIR / "node_release.204.json")

    response_body = fixture.get("response_body")

    assert fixture["status"] == "204"
    assert response_body is None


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
