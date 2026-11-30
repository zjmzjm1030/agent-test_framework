"""最小 ReAct 状态机的透明实现（不依赖 LangGraph）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mini_agent.domain.models import (
    AIMessage,
    AgentResult,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from mini_agent.services.llm import BaseLLM
from mini_agent.tools.base import ToolError, ToolRegistry


class AgentMaxIterationsError(Exception):
    """超过最大推理轮数仍未给出最终回答（防止工具调用死循环）。"""


@dataclass
class AgentState:
    """在节点之间流转的状态。

    messages: 完整消息历史（人类输入、AI 决策、工具结果都在这里累积）
    iterations: agent 节点（LLM）被调用的次数
    """

    messages: list[BaseMessage] = field(default_factory=list)
    iterations: int = 0


class AgentGraph:
    """编译后的 Agent 状态机。

    刻意写得直白：一个 while 循环 + 路由判断，
    让「条件边」「节点」这些框架概念在代码里看得见、可单测。
    """

    def __init__(
        self,
        llm: BaseLLM,
        registry: ToolRegistry,
        max_iterations: int = 5,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.max_iterations = max_iterations

    # ---- 节点 1：agent（推理 / 决策）----
    def _agent_node(self, state: AgentState) -> AIMessage:
        state.iterations += 1
        if state.iterations > self.max_iterations:
            raise AgentMaxIterationsError(
                f"exceeded max_iterations={self.max_iterations}"
            )
        ai_message = self.llm.invoke(state.messages)
        state.messages.append(ai_message)
        return ai_message

    # ---- 节点 2：tools（行动 / 执行）----
    def _tools_node(self, state: AgentState, ai_message: AIMessage) -> None:
        for call in ai_message.tool_calls:
            # 工具未注册属于受控错误：转成 ToolMessage 让 Agent 能观察并自我纠正，
            # 而不是让异常直接炸穿整个流程（真实框架的 ToolNode 也是这个思路）。
            if not self.registry.has(call.name):
                state.messages.append(
                    ToolMessage(
                        content=f"ERROR: tool '{call.name}' is not registered.",
                        tool_call_id=call.id,
                    )
                )
                continue
            tool = self.registry.get(call.name)
            try:
                result = tool.run(**call.args)
            except ToolError as exc:
                # 受控业务错误（参数非法等）
                state.messages.append(
                    ToolMessage(content=f"ERROR: {exc}", tool_call_id=call.id)
                )
            except Exception as exc:  # noqa: BLE001
                # 兜底：工具内部任意异常都转成可观察的 ToolMessage，
                # 保证单次工具失败不会炸穿整个 Agent 流程
                state.messages.append(
                    ToolMessage(
                        content=f"ERROR: {type(exc).__name__}: {exc}",
                        tool_call_id=call.id,
                    )
                )
            else:
                state.messages.append(
                    ToolMessage(content=str(result), tool_call_id=call.id)
                )

    # ---- 条件边：根据 AI 是否请求工具决定下一节点 ----
    @staticmethod
    def _route(ai_message: AIMessage) -> str:
        return "tools" if ai_message.tool_calls else "end"

    def invoke(self, query: str) -> AgentResult:
        state = AgentState(messages=[HumanMessage(content=query)])

        while True:
            ai_message = self._agent_node(state)  # Reason
            route = self._route(ai_message)       # 条件边
            if route == "end":
                return AgentResult(
                    response_text=ai_message.content,
                    success=True,
                    iterations=state.iterations,
                    messages=list(state.messages),
                )
            self._tools_node(state, ai_message)   # Act + Observe


def build_agent_graph(
    llm: BaseLLM,
    tools: list | None = None,
    max_iterations: int = 5,
) -> AgentGraph:
    """工厂函数：注册工具并编译出一个 AgentGraph（对标 create_math_graph）。"""
    reg = ToolRegistry()
    for tool in tools or []:
        reg.register(tool)
    return AgentGraph(llm=llm, registry=reg, max_iterations=max_iterations)


def run_agent(
    query: str,
    llm: BaseLLM,
    tools: list | None = None,
    max_iterations: int = 5,
) -> AgentResult:
    """便捷入口：一行跑完整个 Agent。"""
    graph = build_agent_graph(llm, tools=tools, max_iterations=max_iterations)
    return graph.invoke(query)
