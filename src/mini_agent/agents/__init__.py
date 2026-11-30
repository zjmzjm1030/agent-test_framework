"""Agent 层：用纯 Python 透明实现一个最小 ReAct 状态机。

对应 LangGraph 的概念映射：
- AgentState            ↔ LangGraph 的 TypedDict state
- build_agent_graph     ↔ StateGraph + add_node + add_conditional_edges + compile
- run_agent             ↔ compiled_graph.invoke

执行流程（ReAct: Reason → Act → Observe → ... → Answer）：
    START → agent 节点（LLM 决策）
              ├─ 有 tool_calls → tools 节点（执行工具）→ 回到 agent
              └─ 无 tool_calls → END（最终回答）
"""

from mini_agent.agents.graph import AgentGraph, AgentState, build_agent_graph, run_agent

__all__ = ["AgentGraph", "AgentState", "build_agent_graph", "run_agent"]
