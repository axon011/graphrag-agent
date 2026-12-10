import pytest

from graphrag_agent.cli import main


def test_llm_flag_is_gone(tmp_path):
    """The old --llm flag was parsed and never read. Provider choice is GRAPHRAG_LLM."""
    doc = tmp_path / "a.txt"
    doc.write_text("Perinet uses MQTT.")
    with pytest.raises(SystemExit) as e:
        main(["build", str(doc), "--llm"])
    assert e.value.code == 2


def test_build_then_ask(tmp_path, capsys):
    doc = tmp_path / "a.txt"
    doc.write_text("Perinet uses MQTT and Docker.")
    g = tmp_path / "kg.json"
    assert main(["build", str(doc), "--graph", str(g)]) == 0
    assert main(["ask", "How is Perinet connected to MQTT?", "--graph", str(g)]) == 0
    assert "Perinet" in capsys.readouterr().out
