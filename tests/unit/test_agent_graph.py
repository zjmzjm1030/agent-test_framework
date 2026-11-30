"""Agent 状态机单测：本项目最核心的一组测试。

覆盖 ReAct 的关键结构行为，全部使用 ScriptedLLM，零 token、确定性：
- 单轮直接回答（不调工具）
- 工具调用循环（Reason→Act→Observe→Answer）
- 断言「调了哪个工具、传了什么参数、调了几次」而非文案
- 工具未注册 / 工具报错时的受控恢复
- 最大迭代保护
"""

import pytest

from mini_agent.agents import build_agent_graph, run_agent
from mini_agent.agents.graph import AgentMaxIterationsError
from mini_agent.domain.models import AIMessage, HumanMessage, ToolCall, ToolMessage
from mini_agent.services.llm import ScriptedLLM
from mini_agent.tools.base import Tool, ToolRegistry
from mini_agent.tools.math import calculator
from mini_agent.tools.text import word_count


class TestDirectAnswer:
    def test_answer_without_tool_call(self, make_scripted_llm, math_registry):
        llm = make_scripted_llm([AIMessage(content="I can answer directly.")])
        graph = build_agent_graph(llm, tools=[calculator])

        result = graph.invoke("hello")

        assert result.success is True
        assert result.iterations == 1
        assert result.tools_used == []          # 没调工具
        assert result.response_text == "I can answer directly."
        assert llm.call_count == 1


class TestToolCallingLoop:
    def test_calls_tool_then_answers(self, tool_call_llm):
        result = run_agent("calc", llm=tool_call_llm, tools=[calculator])

        # 核心断言：结构化行为，而不是自然语言
        assert result.success is True
        assert result.tools_used == ["calculator"]
        call = result.tool_calls[0]
        assert call.name == "calculator"
        assert call.args == {"expression": "25 * 4 + 10"}
        assert result.iterations == 2            # 决策 2 次：调工具 + 给答案

    def test_tool_result_is_observed_in_messages(self, tool_call_llm):
        result = run_agent("calc", llm=tool_call_llm, tools=[calculator])

        tool_messages = [m for m in result.messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert tool_messages[0].content == "110"  # 工具真实执行结果回流
        assert tool_messages[0].tool_call_id == "call_1"

    def test_multi_turn_multiple_tools(self, make_scripted_llm):
        llm = make_scripted_llm(
            [
                AIMessage("", tool_calls=[ToolCall("word_count", {"text": "a b c"})]),
                AIMessage(
                    "", tool_calls=[ToolCall("calculator", {"expression": "2*3"})]
                ),
                AIMessage(content="all done"),
            ]
        )
        result = run_agent("q", llm=llm, tools=[word_count, calculator])

        assert result.tools_used == ["word_count", "calculator"]
        assert result.iterations == 3
        assert result.response_text == "all done"

    def test_passes_stub_tool_arguments(self, make_scripted_llm, stub_tool):
        llm = make_scripted_llm(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        ToolCall("stub", {"city": "Tokyo", "n": 3}),
                    ],
                ),
                AIMessage(content="ok"),
            ]
        )
        run_agent("q", llm=llm, tools=[stub_tool])
        assert stub_tool.invocations == [{"city": "Tokyo", "n": 3}]


class TestToolFailureRecovery:
    def test_unknown_tool_returns_observable_error(self, make_scripted_llm):
        # 模型请求一个没注册的工具，随后根据错误信息自我纠正并收尾
        llm = make_scripted_llm(
            [
                AIMessage("", tool_calls=[ToolCall("ghost", {})]),
                AIMessage(content="recovered"),
            ]
        )
        result = run_agent("q", llm=llm, tools=[calculator])

        tool_msg = next(m for m in result.messages if isinstance(m, ToolMessage))
        assert "not registered" in tool_msg.content
        assert result.success is True            # 流程没有崩
        assert result.response_text == "recovered"

    def test_tool_runtime_error_is_contained(self, make_scripted_llm):
        def boom(**kwargs):
            raise ValueError("boom")

        bad_tool = Tool("bad", "always fails", boom)
        llm = make_scripted_llm(
            [
                AIMessage("", tool_calls=[ToolCall("bad", {})]),
                AIMessage(content="noted the error"),
            ]
        )
        result = run_agent("q", llm=llm, tools=[bad_tool])

        tool_msg = next(m for m in result.messages if isinstance(m, ToolMessage))
        assert "boom" in tool_msg.content
        assert result.success is True


class TestMaxIterations:
    def test_raises_when_never_stops(self, make_scripted_llm):
        # 模型每一轮都要调工具，永远不给最终答案 → 触发迭代上限
        llm = make_scripted_llm(
            [
                AIMessage("", tool_calls=[ToolCall("calculator", {"expression": "1+1"})])
                for _ in range(10)
            ]
        )
        graph = build_agent_graph(llm, tools=[calculator], max_iterations=3)

        with pytest.raises(AgentMaxIterationsError):
            graph.invoke("loop forever")

    def test_max_iterations_boundary_ok(self, make_scripted_llm):
        # 恰好第 3 轮给答案，max_iterations=3 应当通过
        llm = make_scripted_llm(
            [
                AIMessage("", tool_calls=[ToolCall("calculator", {"expression": "1+1"})]),
                AIMessage("", tool_calls=[ToolCall("calculator", {"expression": "1+1"})]),
                AIMessage(content="done at boundary"),
            ]
        )
        graph = build_agent_graph(llm, tools=[calculator], max_iterations=3)
        result = graph.invoke("q")
        assert result.iterations == 3
        assert result.response_text == "done at boundary"


class TestStateRouting:
    def test_route_decision(self):
        from mini_agent.agents.graph import AgentGraph

        assert AgentGraph._route(AIMessage(content="hi")) == "end"
        assert (
            AgentGraph._route(
                AIMessage("", tool_calls=[ToolCall("t", {})])
            )
            == "tools"
        )

    def test_initial_state_contains_human_message(self, make_scripted_llm, math_registry):
        llm = make_scripted_llm([AIMessage(content="ok")])
        graph = build_agent_graph(llm, tools=[calculator])
        result = graph.invoke("a question")

        first = result.messages[0]
        assert isinstance(first, HumanMessage)
        assert first.content == "a question"
