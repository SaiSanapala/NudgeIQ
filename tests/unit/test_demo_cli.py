from pathlib import Path

import pytest

from nudgeiq.demo.cli import reset_demo
from nudgeiq.settings import Settings


def _settings(database: str, *, demo_mode: bool = True) -> Settings:
    return Settings(
        postgres_db=database,
        postgres_password="test-only",
        demo_mode=demo_mode,
    )


def test_demo_reset_removes_only_validated_demo_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    artifact = tmp_path / "artifacts" / "demo" / "model" / "manifest.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("test artifact", encoding="utf-8")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "nudgeiq.demo.cli.command.downgrade",
        lambda _configuration, revision: calls.append(("downgrade", revision)),
    )
    monkeypatch.setattr(
        "nudgeiq.demo.cli.command.upgrade",
        lambda _configuration, revision: calls.append(("upgrade", revision)),
    )

    result = reset_demo(_settings("release_audit_demo"), confirmed=True)

    assert result["artifacts"] == "removed"
    assert not (tmp_path / "artifacts" / "demo").exists()
    assert calls == [("downgrade", "base"), ("upgrade", "head")]


def test_demo_reset_rejects_non_demo_database() -> None:
    with pytest.raises(RuntimeError, match="database ending in _demo"):
        reset_demo(_settings("nudgeiq"), confirmed=True)
