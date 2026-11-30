"""工具基类与注册表。

把工具抽象成带 name/description/run 的对象，Agent 通过名字查找，
这样单测可以只注册假工具、或断言注册表行为，而不依赖真实 LLM。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ToolError(Exception):
    """工具执行期的受控异常（参数非法、工具未注册等）。"""


class ToolNotFoundError(ToolError):
    """请求了一个未注册的工具。"""


@dataclass
class Tool:
    """一个可被 Agent 调用的工具。

    name: 唯一名称，对应模型 ToolCall.name
    description: 给 LLM 看的用途说明（真实项目里会进 system prompt / schema）
    func: 实际执行函数，接收关键字参数
    """

    name: str
    description: str
    func: Callable[..., Any]

    def run(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


class ToolRegistry:
    """名字 -> Tool 的注册表，附带最小校验。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicated tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolNotFoundError(f"tool not registered: {name}")
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def schemas(self) -> list[dict[str, str]]:
        """生成喂给 LLM 的工具说明清单。"""
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]


# 进程级默认注册表
registry = ToolRegistry()
