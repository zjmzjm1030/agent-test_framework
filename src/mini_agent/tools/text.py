"""文本工具：最简单的纯函数工具，演示无外部依赖时的测试形态。"""

from __future__ import annotations

from mini_agent.tools.base import Tool, ToolError


def word_count(text: str) -> dict:
    if not isinstance(text, str):
        raise ToolError("text must be a string")
    words = text.split()
    return {"words": len(words), "chars": len(text)}


word_count = Tool(
    name="word_count",
    description="Count words and characters in a text. Args: text (str).",
    func=word_count,
)
