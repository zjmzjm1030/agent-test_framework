"""CLI 入口冒烟测试：保证演示脚本能端到端跑通。"""

from mini_agent.main import main


def test_main_runs_demo(capsys):
    exit_code = main(["What is 25 * 4 + 10?"])

    captured = capsys.readouterr().out
    assert exit_code == 0
    assert "110" in captured
    assert "calculator" in captured
    assert "success    : True" in captured


def test_main_default_argv(capsys):
    # 不传参数时走默认 query，不应抛异常
    assert main([]) == 0
    assert "answer" in capsys.readouterr().out
