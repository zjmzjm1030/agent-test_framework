"""工具层：Agent 可调用的能力，全部是普通可单测函数。"""

from mini_agent.tools.base import Tool, ToolRegistry, registry
from mini_agent.tools.math import calculator
from mini_agent.tools.text import word_count
from mini_agent.tools.weather import get_weather

# 默认工具集，Agent 启动时注册
DEFAULT_TOOLS: list[Tool] = [calculator, get_weather, word_count]

__all__ = [
    "Tool",
    "ToolRegistry",
    "registry",
    "calculator",
    "get_weather",
    "word_count",
    "DEFAULT_TOOLS",
]
