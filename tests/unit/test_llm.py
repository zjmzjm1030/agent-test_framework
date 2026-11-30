"""LLM 测试替身单测：验证 ScriptedLLM 的剧本机制本身可靠。

这层很重要：如果假模型行为不正确，所有依赖它的 Agent 测试都不可信。
"""

import pytest

from mini_agent.domain.models import AIMessage, HumanMessage, ToolCall
from mini_agent.services.llm import EchoLLM, LLMError, ScriptedLLM


class TestScriptedLLM:
    def test_returns_responses_in_order(self):
        llm = ScriptedLLM(["first", "second"])
        first = llm.invoke([HumanMessage(content="q1")])
        second = llm.invoke([HumanMessage(content="q2")])
        assert first.content == "first"
        assert second.content == "second"

    def test_coerces_tool_call_object(self):
        llm = ScriptedLLM([ToolCall(name="calculator", args={"expression": "1+1"})])
        msg = llm.invoke([])
        assert isinstance(msg, AIMessage)
        assert msg.tool_calls[0].name == "calculator"

    def test_passes_through_ai_message(self):
        ai = AIMessage(content="done", tool_calls=[])
        llm = ScriptedLLM([ai])
        assert llm.invoke([]) is ai

    def test_records_call_history(self):
        llm = ScriptedLLM(["a", "b"])
        llm.invoke([HumanMessage(content="q1")])
        llm.invoke([HumanMessage(content="q2")])
        assert llm.call_count == 2
        assert llm.call_history[1][0].content == "q2"

    def test_exhausted_raises(self):
        llm = ScriptedLLM(["only-one"])
        llm.invoke([])
        assert llm.exhausted is True
        with pytest.raises(LLMError):
            llm.invoke([])

    def test_unsupported_script_item(self):
        with pytest.raises(TypeError):
            ScriptedLLM([123])


class TestEchoLLM:
    def test_echoes_last_human_message(self):
        llm = EchoLLM()
        out = llm.invoke([HumanMessage(content="hi")])
        assert isinstance(out, AIMessage)
        assert out.content == "echo: hi"
        assert out.tool_calls == []

    def test_echo_no_human_message(self):
        assert EchoLLM().invoke([]).content == "echo: "
