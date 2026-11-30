# mini-agent-lab

一个**零第三方运行时依赖、clone 即可跑绿**的最小 ReAct Agent 工程，用来讲清楚「Agent 的测试到底怎么写」。

- 运行期只依赖 Python 标准库；开发期只需要 `pytest`
- 用纯 Python 透明实现了 LangGraph 的「状态图 + 节点 + 条件边 + ReAct 循环」，没有框架黑盒
- LLM 是可注入接口，单测用脚本化假模型 `ScriptedLLM` 替换，**全程不花一分钱 token、不联网、结果确定**
- 完整测试分层：工具层 / 假模型 / Agent 状态机 / 集成链路，共 60+ 用例

> 工程结构与测试手法对标真实开源项目 [susovan87/langgraph-agents](https://github.com/susovan87/langgraph-agents) 与 LangChain 官方测试文档，区别是这里把框架依赖全部去掉，便于逐行读懂。

## 快速开始

```bash
# 只需 pytest（运行 Agent 本身无需任何依赖）
pip install -r requirements-dev.txt

# 跑全部测试
pytest

# 跑一个确定性的端到端演示（无需 API key）
PYTHONPATH=src python -m mini_agent.main "What is 25 * 4 + 10?"
```

预期输出：

```text
query      : What is 25 * 4 + 10?
answer     : The result of 25 * 4 + 10 is 110.
tools_used : ['calculator']
iterations : 2
success    : True
```

## 目录结构

```text
mini-agent-lab/
├── src/mini_agent/
│   ├── domain/models.py      # 消息/工具调用/结果等领域模型（对标 LangChain messages）
│   ├── tools/                # 工具层：注册表 + 安全计算器 + 天气 + 文本工具
│   │   ├── base.py           # Tool / ToolRegistry
│   │   ├── math.py           # AST 白名单安全求值（重点安全测试对象）
│   │   ├── weather.py        # 外部依赖通过 provider 注入，测试零网络
│   │   └── text.py
│   ├── services/llm.py       # LLM 接口 + ScriptedLLM 假模型 + EchoLLM
│   ├── agents/graph.py       # 核心：透明 ReAct 状态机
│   ├── config.py             # 环境变量配置
│   └── main.py               # CLI 演示入口
└── tests/
    ├── conftest.py           # 共享 fixtures（假模型、假工具、注册表）
    ├── unit/
    │   ├── test_tools.py          # 工具纯函数 + 安全边界
    │   ├── test_llm.py            # 假模型剧本机制
    │   ├── test_agent_graph.py    # 状态机：路由/循环/容错/迭代上限
    │   ├── test_weather_tool.py   # 依赖注入替换外部数据源
    │   └── test_config.py
    └── integration/
        └── test_agent_flow.py     # 多工具多轮端到端确定性链路
```

## 核心设计：Agent 是一个可测的状态机

`agents/graph.py` 用一个直白的循环表达 ReAct，对应 LangGraph 的概念一一可见：

```text
START → agent 节点（LLM 决策）
          ├─ 有 tool_calls → tools 节点（执行）→ 回到 agent（观察结果）
          └─ 无 tool_calls → END（最终回答）
```

- `AgentState`：在节点间流转的消息历史与迭代计数
- `_agent_node`：调用 LLM 做决策（Reason）
- `_tools_node`：执行工具（Act），结果以 `ToolMessage` 回流（Observe）
- `_route`：条件边，决定继续调工具还是结束
- `max_iterations`：防止工具调用死循环的硬保护

## 测试思想（面试可直接讲）

1. **断言结构化行为，而不是自然语言文案**
   文案每次都可能变，但「调了哪个工具、传了什么参数、调了几次、状态如何流转」是确定的。见 `test_agent_graph.py::test_calls_tool_then_answers`。

2. **LLM 是可替换的外部依赖**
   `ScriptedLLM` 按预置剧本依次返回 `AIMessage`（可携带 `ToolCall`），把不确定的模型变成确定的测试桩，对标 LangChain 的 `GenericFakeChatModel`。

3. **外部依赖靠注入隔离**
   天气工具的数据源是注入的 `provider`，测试给一个返回固定数据的假 provider，零网络；未注入时调用受控报错而不是真的发请求。

4. **安全边界必须有专门用例**
   计算器用 AST 白名单而非 `eval`，`import os`、`open(...)`、变量引用、超大指数全部拒绝，见 `TestSafeEvalSecurity`。

5. **故障要可观察、可恢复**
   工具未注册或内部抛异常时，错误被包成 `ToolMessage` 回流，Agent 流程不崩，模型可在下一轮自我纠正。

## 分层与命令

| 层级 | 目录 | 是否调真实 LLM | 命令 |
| --- | --- | --- | --- |
| 工具/纯函数单测 | `tests/unit/test_tools.py` | 否 | `pytest tests/unit` |
| Agent 状态机单测 | `tests/unit/test_agent_graph.py` | 否（假模型） | `pytest tests/unit` |
| 集成链路 | `tests/integration/` | 否（脚本化完整链路） | `pytest tests/integration` |
| 覆盖率 | 全部 | 否 | `make cov` |

CI（`.github/workflows/ci.yml`）在 Python 3.10 / 3.11 / 3.12 上跑测试并采集覆盖率。

## 接真实 LLM 怎么做

实现 `BaseLLM.invoke` 即可，Agent 代码无需改动：

```python
from mini_agent.services.llm import BaseLLM
from mini_agent.domain.models import AIMessage

class OpenAILLM(BaseLLM):
    name = "openai"
    def invoke(self, messages):
        # 真实实现里调用 SDK，把响应解析成 AIMessage / ToolCall
        ...
```

真实模型测试建议单独放 `tests/integration` 并用 `temperature=0`、加 API key 门禁，与默认零成本测试隔离。
