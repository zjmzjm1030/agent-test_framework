"""LLM 抽象与测试替身（test double）。"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from mini_agent.domain.models import AIMessage, BaseMessage, HumanMessage, ToolCall


class LLMError(Exception):
    """LLM 调用失败的受控异常。"""


class BaseLLM:
    """所有 LLM 客户端的统一接口。

    真实实现（OpenAI/本地模型）只需实现 invoke：吃消息列表，吐一条 AIMessage。
    """

    name: str = "base"

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:  # pragma: no cover
        raise NotImplementedError


class ScriptedLLM(BaseLLM):
    """脚本化假模型：按顺序返回预置响应，耗尽后报错。

    对标 LangChain 的 GenericFakeChatModel / FakeListChatModel。
    支持两种喂剧本方式：
    1. 直接给 AIMessage（可带 tool_calls，模拟工具调用循环）；
    2. 给字符串，自动包装成无工具调用的 AIMessage。

    每次 invoke 弹出下一条响应，并记录调用历史，方便断言「被调了几次、收到什么」。
    """

    name = "scripted"

    def __init__(self, responses: Iterable):
        self._script: list[AIMessage] = [self._coerce(r) for r in responses]
        self.call_history: list[list[BaseMessage]] = []
        self._cursor = 0

    @staticmethod
    def _coerce(item) -> AIMessage:
        if isinstance(item, AIMessage):
            return item
        if isinstance(item, str):
            return AIMessage(content=item)
        if isinstance(item, ToolCall):
            return AIMessage(content="", tool_calls=[item])
        raise TypeError(f"unsupported scripted response: {type(item)!r}")

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        self.call_history.append(list(messages))
        if self._cursor >= len(self._script):
            raise LLMError(
                "scripted responses exhausted: "
                f"only {len(self._script)} response(s) were provided"
            )
        response = self._script[self._cursor]
        self._cursor += 1
        return response

    @property
    def call_count(self) -> int:
        return len(self.call_history)

    @property
    def exhausted(self) -> bool:
        return self._cursor >= len(self._script)


class EchoLLM(BaseLLM):
    """回声假模型：把最后一条人类消息原样回显，永远不调工具。

    用于只需要一个「能稳定返回」的 LLM、不关心内容的测试。
    """

    name = "echo"

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        human = [m for m in messages if isinstance(m, HumanMessage)]
        last = human[-1].content if human else ""
        return AIMessage(content=f"echo: {last}")
