"""Context window of a llama.cpp model: explicit value, or trained window times slots."""

import struct
from pathlib import Path

from llm_home_lab_client.catalog import (
    Model,
    TrainedContextReader,
    read_trained_context,
    scan_llama_cpp,
)
from llm_home_lab_client.config import Paths

TRAINED_PER_SLOT = 131072


def _paths(tmp_path: Path, body: str) -> Paths:
    ini = tmp_path / "models.ini"
    ini.write_text(body, encoding="utf-8")
    return Paths(models_ini=ini, gguf_cache=tmp_path / "cache", hf_cache=tmp_path / "hf")


def _trained(_path: Path) -> int | None:
    return TRAINED_PER_SLOT


def _models(paths: Paths, trained: TrainedContextReader) -> dict[str, Model]:
    return {m.id: m for m in scan_llama_cpp(paths, None, trained)}


def test_missing_ctx_size_and_c_uses_trained_window_times_slots(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "[gemma]\nmodel = /nowhere/gemma.gguf\nnp = 8\n")

    models = _models(paths, _trained)

    assert models["gemma"].context_window == 1048576


def test_zero_c_uses_trained_window_times_slots(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "[gemma]\nmodel = /nowhere/gemma.gguf\nnp = 8\nc = 0\n")

    models = _models(paths, _trained)

    assert models["gemma"].context_window == 1048576


def test_negative_c_uses_trained_window_times_slots(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "[gemma]\nmodel = /nowhere/gemma.gguf\nnp = 8\nc = -5\n")

    models = _models(paths, _trained)

    assert models["gemma"].context_window == 1048576


def test_explicit_positive_ctx_size_is_used_as_written_and_not_multiplied(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "[gemma]\nmodel = /nowhere/gemma.gguf\nnp = 8\nctx-size = 32768\n")

    models = _models(paths, _trained)

    assert models["gemma"].context_window == 32768


def test_the_product_follows_the_slot_count_and_the_supplied_trained_window(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "[small]\nmodel = /nowhere/small.gguf\nnp = 2\n")

    models = _models(paths, lambda _path: 8192)

    assert models["small"].context_window == 16384
    assert models["small"].parallel == 2


def test_an_unreadable_trained_window_leaves_only_that_section_out(tmp_path: Path) -> None:
    paths = _paths(
        tmp_path,
        "[no-window]\nmodel = /nowhere/a.gguf\nnp = 4\n"
        "[explicit]\nmodel = /nowhere/b.gguf\nnp = 4\nc = 8192\n",
    )

    models = _models(paths, lambda _path: None)

    assert "no-window" not in models
    assert models["explicit"].context_window == 8192


def test_a_missing_slot_count_uses_one_slot(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "[gemma]\nmodel = /nowhere/gemma.gguf\n")

    models = _models(paths, _trained)

    assert models["gemma"].parallel == 1
    assert models["gemma"].context_window == TRAINED_PER_SLOT


def test_a_present_slot_count_below_one_skips_the_section(tmp_path: Path) -> None:
    paths = _paths(tmp_path, "[gemma]\nmodel = /nowhere/gemma.gguf\nnp = 0\nc = 8192\n")

    models = _models(paths, _trained)

    assert "gemma" not in models


def _gguf_string(text: str) -> bytes:
    encoded = text.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def _gguf_file(path: Path, entries: list[bytes]) -> Path:
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(entries))
    path.write_bytes(header + b"".join(entries))
    return path


def test_gguf_header_reader_returns_the_trained_context_length(tmp_path: Path) -> None:
    entries = [
        _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("gemma4"),
        _gguf_string("gemma4.context_length") + struct.pack("<I", 4) + struct.pack("<I", 131072),
        _gguf_string("general.name") + struct.pack("<I", 8) + _gguf_string("synthetic"),
    ]
    model = _gguf_file(tmp_path / "synthetic.gguf", entries)

    assert read_trained_context(model) == 131072


def test_gguf_header_reader_returns_none_without_the_key_or_for_non_gguf(tmp_path: Path) -> None:
    without_key = _gguf_file(
        tmp_path / "no-key.gguf",
        [_gguf_string("general.name") + struct.pack("<I", 8) + _gguf_string("synthetic")],
    )
    not_gguf = tmp_path / "plain.bin"
    not_gguf.write_bytes(b"not a model")

    assert read_trained_context(without_key) is None
    assert read_trained_context(not_gguf) is None
    assert read_trained_context(tmp_path / "missing.gguf") is None
