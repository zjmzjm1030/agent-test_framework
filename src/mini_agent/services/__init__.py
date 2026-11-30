"""LLM 服务层：定义统一接口，并提供测试用假模型。

- BaseLLM：真实 LLM 客户端要实现的最小接口（invoke）。
- ScriptedLLM：按预置「剧本」依次返回 AIMessage，单测零 token 的核心。
- EchoLLM：极简确定性假模型，用于不关心具体响应的场景。

真实项目里还会有 OpenAILLM/HttpLLM 实现同一接口，
依赖注入让 Agent 代码无需改动即可在「真模型 / 假模型」间切换。
"""

from mini_agent.services.llm import (
    BaseLLM,
    EchoLLM,
    LLMError,
    ScriptedLLM,
)

__all__ = ["BaseLLM", "EchoLLM", "LLMError", "ScriptedLLM"]
