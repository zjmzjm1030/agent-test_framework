"""配置：从环境变量读取运行参数，单测可通过 monkeypatch 覆盖。"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    max_iterations: int = 5
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        try:
            max_iter = int(os.getenv("MINI_AGENT_MAX_ITERATIONS", "5"))
        except ValueError:
            max_iter = 5
        return cls(
            max_iterations=max(1, max_iter),
            log_level=os.getenv("MINI_AGENT_LOG_LEVEL", "INFO"),
        )
