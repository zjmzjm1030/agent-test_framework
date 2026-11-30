"""命令行演示入口。

默认使用 ScriptedLLM（无需任何 API key），跑一个「先调计算器再回答」的
完整 ReAct 流程，方便 clone 后立刻看到效果：

    python -m mini_agent.main "25 * 4 + 10"
"""

from __future__ import annotations

import sys

from mini_agent.agents import run_agent
from mini_agent.domain.models import AIMessage, ToolCall
from mini_agent.services.llm import ScriptedLLM
from mini_agent.tools import DEFAULT_TOOLS


def build_demo_llm(expression: str, answer: str) -> ScriptedLLM:
    """构造一个确定性演示剧本：先请求计算器，再给最终答案。"""
    return ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[ToolCall(name="calculator", args={"expression": expression})],
            ),
            AIMessage(content=answer),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    query = argv[0] if argv else "What is 25 * 4 + 10?"
    expression = "25 * 4 + 10"
    llm = build_demo_llm(expression, "The result of 25 * 4 + 10 is 110.")

    result = run_agent(query, llm=llm, tools=DEFAULT_TOOLS)

    print(f"query      : {query}")
    print(f"answer     : {result.response_text}")
    print(f"tools_used : {result.tools_used}")
    print(f"iterations : {result.iterations}")
    print(f"success    : {result.success}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
