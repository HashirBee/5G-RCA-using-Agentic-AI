from __future__ import annotations

from RAG.env import load_project_env


def test_load_project_env_sets_missing_variables_without_overriding(monkeypatch, tmp_path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "# comment",
                "GEMINI_API_KEY=test-key",
                "GOOGLE_API_KEY=secondary-key",
                "QUOTED_VALUE=\"quoted-text\"",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "already-present")

    load_project_env(tmp_path)

    assert __import__("os").environ["GEMINI_API_KEY"] == "test-key"
    assert __import__("os").environ["GOOGLE_API_KEY"] == "already-present"
    assert __import__("os").environ["QUOTED_VALUE"] == "quoted-text"
