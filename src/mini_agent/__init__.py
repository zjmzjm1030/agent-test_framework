"""mini_agent：一个零第三方依赖、可完整测试的最小 ReAct Agent 工程。

设计目标：
- 只用 Python 标准库 + pytest，clone 即可跑绿；
- 用纯 Python 透明实现 LangGraph 的「状态图 + 节点 + 条件边」与 ReAct 循环；
- LLM 是可注入接口，单测用 ScriptedLLM（假模型）零 token 替换。
"""

__version__ = "0.1.0"
