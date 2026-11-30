"""pytest 共享 fixtures。

真实项目里 conftest.py 负责集中提供可复用的测试替身，
让每个测试文件只关心「编排剧本 + 断言行为」。
"""

from __future__ import annotations

import pytest

from mini_agent.domain.models import AIMessage, ToolCall
from mini_agent.services.llm import EchoLLM, ScriptedLLM
from mini_agent.tools.base import Tool, ToolRegistry
from mini_agent.tools.math import calculator
from mini_agent.tools.text import word_count
from mini_agent.tools.weather import build_weather_tool


@pytest.fixture
def empty_registry() -> ToolRegistry:
    """干净的空注册表，每个测试独立，避免状态串用。"""
    return ToolRegistry()


@pytest.fixture
def math_registry() -> ToolRegistry:
    """只注册计算器的注册表。"""
    reg = ToolRegistry()
    reg.register(calculator)
    return reg


@pytest.fixture
def full_registry() -> ToolRegistry:
    """注册全部工具；天气用假 provider，保证零网络。"""
    reg = ToolRegistry()
    reg.register(calculator)
    reg.register(word_count)

    def fake_provider(city: str):
        table = {"Tokyo": (22.0, "sunny"), "London": (15.0, "rainy")}
        return table.get(city, (20.0, "cloudy"))

    reg.register(build_weather_tool(fake_provider))
    return reg


@pytest.fixture
def fake_weather_provider():
    """可在测试内自定义的天气数据源。"""
    calls: list[str] = []

    def provider(city: str):
        calls.append(city)
        return (26.5, "sunny")

    provider.calls = calls  # type: ignore[attr-defined]
    return provider


@pytest.fixture
def echo_llm() -> EchoLLM:
    return EchoLLM()


@pytest.fixture
def make_scripted_llm():
    """工厂 fixture：按需构造带剧本的假模型。"""

    def _factory(responses):
        return ScriptedLLM(responses)

    return _factory


@pytest.fixture
def tool_call_llm(make_scripted_llm):
    """经典「先调工具再回答」两回合剧本。"""
    return make_scripted_llm(
        [
            AIMessage(
                content="",
                tool_calls=[
                    ToolCall(
                        name="calculator",
                        args={"expression": "25 * 4 + 10"},
                        id="call_1",
                    )
                ],
            ),
            AIMessage(content="The result is 110."),
        ]
    )


@pytest.fixture
def stub_tool():
    """一个会记录调用参数的假工具，用于断言 Agent 是否正确传参。"""
    invocations: list[dict] = []

    def _run(**kwargs):
        invocations.append(kwargs)
        return {"ok": True, "received": kwargs}

    tool = Tool(name="stub", description="stub tool for tests", func=_run)
    tool.invocations = invocations  # type: ignore[attr-defined]
    return tool
