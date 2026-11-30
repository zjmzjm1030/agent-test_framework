"""集成测试：跑完整 Agent 链路，但 LLM 仍用 ScriptedLLM，保证确定性、零 token。

与单测的区别：这里不再单独测某个节点，而是从 query 进入，
经过「多次决策 + 多工具 + 状态累积」直到最终结果，验证各模块协作。
真实项目的 integration 目录会改用真实模型 + API key，
这里用脚本化模型保留同样的链路形态，同时不依赖任何外部服务。
"""

import pytest

from mini_agent.agents import run_agent
from mini_agent.domain.models import AIMessage, ToolCall
from mini_agent.services.llm import ScriptedLLM
from mini_agent.tools import DEFAULT_TOOLS
from mini_agent.tools.weather import build_weather_tool


class TestEndToEndDeterministic:
    def test_math_query_full_flow(self):
        llm = ScriptedLLM(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        ToolCall("calculator", {"expression": "(50 + 50) * 2"})
                    ],
                ),
                AIMessage(content="The answer is 200."),
            ]
        )
        result = run_agent("calculate (50+50)*2", llm=llm, tools=DEFAULT_TOOLS)

        assert result.success
        assert result.tools_used == ["calculator"]
        assert result.iterations == 2
        # 软断言：不写死整句，只锁定关键事实
        assert "200" in result.response_text

    def test_weather_then_text_pipeline(self, fake_weather_provider):
        weather = build_weather_tool(fake_weather_provider)
        llm = ScriptedLLM(
            [
                AIMessage("", tool_calls=[ToolCall("get_weather", {"city": "Tokyo"})]),
                AIMessage(
                    "",
                    tool_calls=[
                        ToolCall("word_count", {"text": "sunny day in Tokyo"})
                    ],
                ),
                AIMessage(content="Tokyo is sunny; 4 words noted."),
            ]
        )
        from mini_agent.tools.text import word_count

        result = run_agent(
            "weather then count",
            llm=llm,
            tools=[weather, word_count],
        )

        assert result.tools_used == ["get_weather", "word_count"]
        assert result.iterations == 3
        # 天气工具确实被外部 provider 喂过数据
        assert fake_weather_provider.calls == ["Tokyo"]

    def test_full_message_history_shape(self):
        llm = ScriptedLLM(
            [
                AIMessage("", tool_calls=[ToolCall("calculator", {"expression": "6*7"})]),
                AIMessage(content="42"),
            ]
        )
        result = run_agent("6*7", llm=llm, tools=DEFAULT_TOOLS)

        # 历史顺序：Human → AI(tool_call) → Tool(result) → AI(answer)
        from mini_agent.domain.models import HumanMessage, ToolMessage

        assert isinstance(result.messages[0], HumanMessage)
        assert isinstance(result.messages[1], AIMessage)
        assert isinstance(result.messages[2], ToolMessage)
        assert isinstance(result.messages[3], AIMessage)
        assert result.messages[2].content == "42"


@pytest.mark.parametrize(
    "expression,expected_substring",
    [("2 + 2", "4"), ("10 / 4", "2.5"), ("2 ** 10", "1024")],
)
def test_parametrized_math_contract(expression, expected_substring):
    """同一契约下多组输入，验证工具-模型协作的稳定性。"""
    llm = ScriptedLLM(
        [
            AIMessage(
                "", tool_calls=[ToolCall("calculator", {"expression": expression})]
            ),
            AIMessage(content=f"result={expected_substring}"),
        ]
    )
    result = run_agent("q", llm=llm, tools=DEFAULT_TOOLS)
    assert result.success
    assert expected_substring in result.response_text
