import pytest


@pytest.fixture(autouse=True)
def plain_cli_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Typer/Rich help text free of ANSI styling.

    Rich forces terminal styling when it detects CI (e.g. GITHUB_ACTIONS) or
    FORCE_COLOR, which splits option names like ``--dry-run`` with escape codes
    and breaks substring checks on CLI output.
    """
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
