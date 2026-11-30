"""配置单测：用 monkeypatch 隔离环境变量。"""

from mini_agent.config import Settings


def test_default_settings(monkeypatch):
    monkeypatch.delenv("MINI_AGENT_MAX_ITERATIONS", raising=False)
    settings = Settings.from_env()
    assert settings.max_iterations == 5
    assert settings.log_level == "INFO"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MINI_AGENT_MAX_ITERATIONS", "8")
    monkeypatch.setenv("MINI_AGENT_LOG_LEVEL", "DEBUG")
    settings = Settings.from_env()
    assert settings.max_iterations == 8
    assert settings.log_level == "DEBUG"


def test_invalid_iteration_falls_back(monkeypatch):
    monkeypatch.setenv("MINI_AGENT_MAX_ITERATIONS", "not-a-number")
    assert Settings.from_env().max_iterations == 5


def test_iteration_floored_at_one(monkeypatch):
    monkeypatch.setenv("MINI_AGENT_MAX_ITERATIONS", "0")
    assert Settings.from_env().max_iterations >= 1
