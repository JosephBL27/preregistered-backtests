import json
import textwrap

import pytest

from prereg.registry import ForwardLedger, RegistrationBroken, freeze, function_fingerprint, load, save, verify

STRATEGY = textwrap.dedent('''
    def entry_rule(iv, rv, threshold=1.2):
        """Enter when implied vol is rich to realised."""
        return iv / rv > threshold


    def size(capital):
        return capital * 0.01
''')


@pytest.fixture
def project(tmp_path):
    (tmp_path / "strategy.py").write_text(STRATEGY)
    (tmp_path / "config.json").write_text(json.dumps({"universe": ["SPY"]}))
    reg = freeze(tmp_path, name="rich-iv", hypothesis="rich IV over RV earns a premium",
                 metric="mean P&L per trade at the measured fill", decision_rule="one-sided t > 1.65 after 40 trades",
                 alpha=0.05, oos_start="2026-12-08", files=["config.json"],
                 functions=["strategy.py::entry_rule"])
    return tmp_path, reg


def test_fresh_registration_verifies(project):
    root, reg = project
    assert verify(reg, root) == []


def test_reformatting_and_docstrings_do_not_count_as_changes(project):
    root, reg = project
    src = (root / "strategy.py").read_text()
    src = src.replace('"""Enter when implied vol is rich to realised."""', '"""Reworded docstring."""')
    src = src.replace("return iv / rv > threshold", "return (iv / rv) > threshold   # same rule")
    (root / "strategy.py").write_text(src)
    assert verify(reg, root) == []


@pytest.mark.parametrize("edit", [
    ("threshold=1.2", "threshold=1.1"),                         # a default argument
    ("def entry_rule", "@staticmethod\ndef entry_rule"),         # a decorator
    ("iv / rv > threshold", "iv / rv >= threshold"),           # the rule itself
])
def test_any_semantic_edit_to_a_pinned_function_breaks_it(project, edit):
    root, reg = project
    (root / "strategy.py").write_text(STRATEGY.replace(*edit))
    assert any("entry_rule" in p for p in verify(reg, root))


def test_unpinned_functions_may_change(project):
    root, reg = project
    (root / "strategy.py").write_text(STRATEGY.replace("0.01", "0.02"))
    assert verify(reg, root) == []


def test_editing_the_registration_file_is_detected(project, tmp_path):
    root, reg = project
    save(reg, tmp_path / "reg.json")
    data = json.loads((tmp_path / "reg.json").read_text())
    data["alpha"] = 0.10
    (tmp_path / "reg.json").write_text(json.dumps(data))
    assert "edited after freezing" in verify(load(tmp_path / "reg.json"), root)[0]


def test_ledger_refuses_entries_once_the_code_moves(project):
    root, reg = project
    led = ForwardLedger(root / "ledger.jsonl", reg, root)
    led.append("2026-12-08", {"pnl": 12.5})
    (root / "config.json").write_text(json.dumps({"universe": ["SPY", "QQQ"]}))
    with pytest.raises(RegistrationBroken):
        led.append("2026-12-09", {"pnl": -3.0})


def test_ledger_refuses_in_sample_dates_and_out_of_order_dates(project):
    root, reg = project
    led = ForwardLedger(root / "ledger.jsonl", reg, root)
    with pytest.raises(ValueError):
        led.append("2026-12-01", {"pnl": 1.0})
    led.append("2026-12-09", {"pnl": 1.0})
    with pytest.raises(ValueError):
        led.append("2026-12-09", {"pnl": 2.0})


def test_ledger_chain_catches_an_edited_past_entry(project):
    root, reg = project
    led = ForwardLedger(root / "ledger.jsonl", reg, root)
    for i, d in enumerate(["2026-12-08", "2026-12-09", "2026-12-10"]):
        led.append(d, {"pnl": float(i)})
    assert led.check_chain() == []
    lines = (root / "ledger.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["payload"]["pnl"] = 99.0
    lines[1] = json.dumps(rec, sort_keys=True)
    (root / "ledger.jsonl").write_text("\n".join(lines) + "\n")
    assert any("edited" in p for p in led.check_chain())


def test_fingerprint_of_a_missing_function_raises(project):
    root, _ = project
    with pytest.raises(KeyError):
        function_fingerprint(root / "strategy.py", "nope")
