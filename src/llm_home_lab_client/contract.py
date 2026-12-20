"""Load and check the OpenAPI v1 contract that is the source of truth for this client."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

PACKAGED_CONTRACT_PATH = Path(str(files("llm_home_lab_client") / "openapi-v1.json"))
REPOSITORY_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contract" / "openapi-v1.json"
CONTRACT_PATH = (
    REPOSITORY_CONTRACT_PATH if REPOSITORY_CONTRACT_PATH.is_file() else PACKAGED_CONTRACT_PATH
)

HTTP_METHODS = ("get", "post", "put", "patch", "delete")


def load_contract(path: Path = CONTRACT_PATH) -> dict[str, Any]:
    """Return the parsed OpenAPI document at ``path``."""
    with path.open(encoding="utf-8") as handle:
        document: dict[str, Any] = json.load(handle)
    return document


@dataclass(frozen=True)
class TimingCeilings:
    """The contract's maximum, in seconds, for the holder TTL and the timeouts of a node move."""

    holder_ttl_s: int
    drain_timeout_s: int
    warmup_timeout_s: int


@cache
def timing_ceilings(path: Path = CONTRACT_PATH) -> TimingCeilings:
    """Read the maxima of the switch request's timing fields, the contract's only copy of them."""
    fields = load_contract(path)["components"]["schemas"]["SwitchRequest"]["properties"]
    return TimingCeilings(
        holder_ttl_s=int(fields["ttl_s"]["maximum"]),
        drain_timeout_s=int(fields["drain_timeout_s"]["maximum"]),
        warmup_timeout_s=int(fields["warmup_timeout_s"]["maximum"]),
    )


def get_operation(document: dict[str, Any], path: str, method: str) -> dict[str, Any]:
    """Return the operation object for ``method`` on ``path``."""
    operation: dict[str, Any] = document["paths"][path][method.lower()]
    return operation


def _json_pointer(*segments: str) -> str:
    escaped = [segment.replace("~", "~0").replace("/", "~1") for segment in segments]
    return "#/" + "/".join(escaped)


def _validate(document: dict[str, Any], schema_pointer: str, instance: Any) -> None:
    # Root the schema at the document so that every "#/components/..." reference resolves.
    root_schema: dict[str, Any] = {"$ref": schema_pointer, **document}
    Draft202012Validator(root_schema).validate(instance)


def validate_request_body(document: dict[str, Any], path: str, method: str, body: Any) -> None:
    """Raise ``jsonschema.ValidationError`` if ``body`` does not match the request schema."""
    pointer = _json_pointer(
        "paths", path, method.lower(), "requestBody", "content", "application/json", "schema"
    )
    _validate(document, pointer, body)


def _response_segments(document: dict[str, Any], path: str, method: str, status: str) -> list[str]:
    """Return the JSON-pointer segments of a response, following a local ``$ref`` if present."""
    segments = ["paths", path, method.lower(), "responses", status]
    response: dict[str, Any] = document
    for segment in segments:
        response = response[segment]
    while "$ref" in response:
        target = str(response["$ref"])
        if not target.startswith("#/"):
            raise ValueError(f"only local references are supported: {target}")
        segments = [part.replace("~1", "/").replace("~0", "~") for part in target[2:].split("/")]
        response = document
        for segment in segments:
            response = response[segment]
    return segments


def get_response(document: dict[str, Any], path: str, method: str, status: str) -> dict[str, Any]:
    """Return the response object for ``status``, following a local ``$ref`` if present."""
    response: dict[str, Any] = document
    for segment in _response_segments(document, path, method, status):
        response = response[segment]
    return response


def validate_response_body(
    document: dict[str, Any], path: str, method: str, status: str, body: Any
) -> None:
    """Raise ``jsonschema.ValidationError`` if ``body`` does not match the response schema."""
    segments = _response_segments(document, path, method, status)
    pointer = _json_pointer(*segments, "content", "application/json", "schema")
    _validate(document, pointer, body)
