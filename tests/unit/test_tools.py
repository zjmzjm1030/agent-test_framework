"""工具层单测：纯函数 + 安全边界。

对应真实项目 tests/unit/test_math_tools.py，
额外强调 Agent 工具必须覆盖「注入/越权」类安全用例。
"""

import pytest

from mini_agent.tools.base import Tool, ToolNotFoundError, ToolRegistry
from mini_agent.tools.math import calculator, safe_eval
from mini_agent.tools.text import word_count


class TestSafeEvalNormal:
    @pytest.mark.parametrize(
        "expression,expected",
        [
            ("2 + 2", 4),
            ("10 - 3", 7),
            ("10 * 5", 50),
            ("100 / 4", 25.0),
            ("2 ** 3", 8),
            ("10 * 5 + 3", 53),          # 运算优先级
            ("(100 - 20) / 4", 20.0),     # 括号
            ("-5 + 10", 5),               # 一元负号
            ("17 % 5", 2),                # 取模
        ],
    )
    def test_arithmetic(self, expression, expected):
        assert safe_eval(expression) == expected


class TestSafeEvalSecurity:
    """安全边界：任何名字引用、函数调用、导入都必须被拒绝。"""

    @pytest.mark.parametrize(
        "dangerous",
        [
            "import os",
            "__import__('os')",
            "open('x')",
            "print(5)",
            "x + 1",            # 未定义变量
            "os.system('ls')",  # 属性访问
            "lambda: 1",
        ],
    )
    def test_rejects_dangerous_input(self, dangerous):
        with pytest.raises(Exception):
            safe_eval(dangerous)

    def test_rejects_empty(self):
        with pytest.raises(Exception):
            safe_eval("   ")

    def test_rejects_syntax_error(self):
        with pytest.raises(Exception):
            safe_eval("2 +")

    def test_rejects_oversized_power(self):
        with pytest.raises(Exception):
            safe_eval("2 ** 99999")

    def test_rejects_non_numeric_constant(self):
        with pytest.raises(Exception):
            safe_eval("'a' + 'b'")


class TestTextTool:
    def test_word_count(self):
        assert word_count.run(text="hello world agent") == {"words": 3, "chars": 17}

    def test_word_count_empty(self):
        assert word_count.run(text="") == {"words": 0, "chars": 0}

    def test_word_count_type_guard(self):
        with pytest.raises(Exception):
            word_count.run(text=123)  # type: ignore[arg-type]


class TestRegistry:
    def test_register_and_get(self, empty_registry):
        empty_registry.register(calculator)
        assert empty_registry.get("calculator") is calculator
        assert empty_registry.has("calculator")

    def test_duplicate_register_rejected(self, math_registry):
        with pytest.raises(ValueError):
            math_registry.register(calculator)

    def test_unknown_tool_raises(self, empty_registry):
        with pytest.raises(ToolNotFoundError):
            empty_registry.get("not-exist")

    def test_schemas(self, math_registry):
        schemas = math_registry.schemas()
        assert schemas == [
            {"name": "calculator", "description": calculator.description}
        ]

    def test_tool_run(self):
        tool = Tool("add", "add", lambda a, b: a + b)
        assert tool.run(a=1, b=2) == 3
