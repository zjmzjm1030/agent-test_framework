"""天气工具单测：演示外部依赖如何通过注入替换，零网络测试。"""

import pytest

from mini_agent.tools.base import ToolError
from mini_agent.tools.weather import build_weather_tool, get_weather


def test_weather_with_injected_provider(fake_weather_provider):
    tool = build_weather_tool(fake_weather_provider)
    result = tool.run(city="Tokyo")

    assert result == {"city": "Tokyo", "temperature": 26.5, "condition": "sunny"}
    # provider 确实收到了城市参数
    assert fake_weather_provider.calls == ["Tokyo"]


def test_weather_strips_whitespace(fake_weather_provider):
    tool = build_weather_tool(fake_weather_provider)
    assert tool.run(city="  Tokyo ")["city"] == "Tokyo"


def test_weather_empty_city_rejected(fake_weather_provider):
    tool = build_weather_tool(fake_weather_provider)
    with pytest.raises(ToolError):
        tool.run(city="   ")


def test_default_provider_is_safe():
    # 未注入数据源时，调用应受控报错而不是发起真实网络请求
    with pytest.raises(ToolError):
        get_weather.run(city="Tokyo")
