"""Tests for local data commands and bounded CSV source reading."""

import csv
import sys
from pathlib import Path

import pytest

from nudgeiq.data import cli
from nudgeiq.data.sources import read_csv_chunks


def test_read_csv_chunks_uses_requested_chunk_size(tmp_path: Path) -> None:
    source = tmp_path / "events.csv"
    with source.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["timestamp", "visitorid", "event", "itemid"])
        writer.writeheader()
        writer.writerows(
            [
                {"timestamp": "1", "visitorid": "1", "event": "view", "itemid": "1"},
                {"timestamp": "2", "visitorid": "2", "event": "view", "itemid": "2"},
                {"timestamp": "3", "visitorid": "3", "event": "view", "itemid": "3"},
            ]
        )
    assert [len(chunk) for chunk in read_csv_chunks(source, chunk_size=2)] == [2, 1]


def test_cli_validate_and_summarize_fixture(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["data", "validate", "--fixture"])
    cli.main()
    assert "interaction_count" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["data", "summarize", "--fixture"])
    cli.main()
    assert "summary_scope" in capsys.readouterr().out


def test_cli_fails_without_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["data", "validate"])
    with pytest.raises(SystemExit, match="1"):
        cli.main()
    assert "--input is required" in capsys.readouterr().err
