"""核心数据模型。

对标 LangChain 的消息体系，但只用标准库 dataclass 实现，方便看清结构：
- BaseMessage / HumanMessage / AIMessage / ToolMessage
- ToolCall：模型发起的一次工具调用请求
- AgentResult：一次完整运行的结构化结果（单测主要断言它）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MessageRole(str, Enum):
    HUMAN = "human"
    AI = "ai"
    TOOL = "tool"
    SYSTEM = "system"


@dataclass
class ToolCall:
    """模型请求调用某个工具。

    name: 工具名（必须已注册）
    args: 传给工具的关键字参数
    id: 本次调用的唯一标识，用于把工具结果对应回请求
    """

    name: str
    args: dict[str, Any]
    id: str = "call_1"


@dataclass
class BaseMessage:
    content: str
    role: MessageRole

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role.value, "content": self.content}


@dataclass
class HumanMessage(BaseMessage):
    role: MessageRole = field(default=MessageRole.HUMAN, init=False)


@dataclass
class AIMessage(BaseMessage):
    """AI 消息。tool_calls 为空表示这是最终自然语言回答。"""

    tool_calls: list[ToolCall] = field(default_factory=list)
    role: MessageRole = field(default=MessageRole.AI, init=False)


@dataclass
class ToolMessage(BaseMessage):
    """工具执行结果消息。tool_call_id 对应发起调用的 ToolCall.id。"""

    tool_call_id: str = ""
    role: MessageRole = field(default=MessageRole.TOOL, init=False)


@dataclass
class AgentResult:
    """一次 Agent 运行的结构化结果。

    测试时优先断言这些确定性字段，而不是自然语言文案：
    - success / iterations：运行状态
    - tools_used：实际调用过的工具（去重、保序）
    - tool_calls：完整调用记录（含参数），用于断言「传了什么参数」
    """

    response_text: str
    success: bool
    iterations: int
    messages: list[BaseMessage] = field(default_factory=list)

    @property
    def tools_used(self) -> list[str]:
        used: list[str] = []
        for msg in self.messages:
            if isinstance(msg, AIMessage):
                for call in msg.tool_calls:
                    if call.name not in used:
                        used.append(call.name)
        return used

    @property
    def tool_calls(self) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for msg in self.messages:
            if isinstance(msg, AIMessage):
                calls.extend(msg.tool_calls)
        return calls
