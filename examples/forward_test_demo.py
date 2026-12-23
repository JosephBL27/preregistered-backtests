"""A forward test from registration to refusal, in a scratch folder.

    python examples/forward_test_demo.py

1. Write a toy strategy and freeze it.
2. Record three out-of-sample days.
3. "Improve" the entry rule after seeing the results.
4. Watch the ledger refuse the next day, and the chain check still pass on the
   three honest days.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prereg import ForwardLedger, RegistrationBroken, freeze, verify  # noqa: E402

STRATEGY = '''def entry_rule(iv, rv, threshold=1.25):
    return iv / rv > threshold
'''

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "strategy.py").write_text(STRATEGY)
    reg = freeze(root, name="rich-iv-put-spreads", hypothesis="put spreads sold when IV/RV > 1.25 earn a premium",
                 metric="mean P&L per trade at a 25% fill", decision_rule="one-sided t > 1.65 after 40 trades",
                 alpha=0.05, oos_start="2027-01-04", functions=["strategy.py::entry_rule"])
    print(f"frozen {reg.name}: {reg.digest[:12]}")

    ledger = ForwardLedger(root / "forward.jsonl", reg, root)
    for day, pnl in (("2027-01-04", 41.0), ("2027-01-05", -12.5), ("2027-01-06", 8.0)):
        e = ledger.append(day, {"pnl": pnl})
        print(f"recorded {day}: {pnl:+.1f}  ({e['hash'][:12]})")

    (root / "strategy.py").write_text(STRATEGY.replace("1.25", "1.10"))
    print("edited the threshold after seeing three days")
    print("verify says:", verify(reg, root))
    try:
        ledger.append("2027-01-07", {"pnl": 30.0})
    except RegistrationBroken as err:
        print("next append refused:", err)
    print("chain check on the honest entries:", ledger.check_chain() or "intact")
