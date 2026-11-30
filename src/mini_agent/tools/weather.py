"""天气工具：外部依赖（HTTP/API）被收敛到可注入的 data_provider。

单测不打真实网络：注入一个返回固定数据的假 provider 即可，
这正是「把外部依赖当成可替换对象」的测试思想。
"""

from __future__ import annotations

from typing import Callable

from mini_agent.tools.base import Tool, ToolError

# provider: 输入城市名，返回 (温度, 天气描述)；真实项目里这里会调 HTTP API
WeatherProvider = Callable[[str], tuple[float, str]]


def _default_provider(city: str) -> tuple[float, str]:
    """占位 provider：真实项目替换为 requests/httpx 调用。"""
    # 故意不提供真实数据，提醒使用方注入自己的 provider
    raise ToolError(
        "no weather provider configured; inject one via build_weather_tool()"
    )


def build_weather_tool(provider: WeatherProvider) -> Tool:
    """用给定数据源构造一个天气工具（依赖注入入口）。"""

    def get_weather(city: str) -> dict:
        if not city or not city.strip():
            raise ToolError("city must be a non-empty string")
        temperature, condition = provider(city.strip())
        return {"city": city.strip(), "temperature": temperature, "condition": condition}

    return Tool(
        name="get_weather",
        description="Get current weather for a city. Args: city (str).",
        func=get_weather,
    )


# 默认实例：未注入 provider 时调用会受控报错（测试可断言该错误）
get_weather = build_weather_tool(_default_provider)
