"""数学工具：用 AST 白名单做安全表达式求值。

真实 LangGraph 示例项目里 _safe_eval 是重点测试对象，这里同样实现一个
不使用 eval/exec 的安全版本：只允许数字与四则运算/幂/括号，
任何名字引用（import、变量、函数调用）一律拒绝。
"""

from __future__ import annotations

import ast
import operator

from mini_agent.tools.base import Tool, ToolError

# 允许的二元运算符白名单
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
# 允许的一元运算符
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_POW = 1000  # 限制指数，防止 2 ** 10 ** 9 这类 DoS


def safe_eval(expression: str) -> float:
    """安全求值一个纯算术表达式。

    >>> safe_eval("2 + 2 * 3")
    8
    >>> safe_eval("(10 - 4) / 2")
    3.0
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("expression must be a non-empty string")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression syntax: {exc.msg}") from exc

    return _eval_node(tree.body)


def _eval_node(node: ast.AST) -> float:
    # 数字常量
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError("only numeric constants are allowed")
        return node.value

    # 二元运算
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ToolError(f"operator not allowed: {op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if op_type is ast.Pow and isinstance(right, (int, float)) and right > _MAX_POW:
            raise ToolError(f"exponent too large (max {_MAX_POW})")
        return _BIN_OPS[op_type](left, right)

    # 一元运算（负号、正号）
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ToolError(f"unary operator not allowed: {op_type.__name__}")
        return _UNARY_OPS[op_type](_eval_node(node.operand))

    # 其余任何节点（Name / Call / Import / Attribute 等）都拒绝
    raise ToolError(f"disallowed expression element: {type(node).__name__}")


calculator = Tool(
    name="calculator",
    description="Evaluate a pure arithmetic expression, e.g. '25 * 4 + 10'.",
    func=safe_eval,
)
