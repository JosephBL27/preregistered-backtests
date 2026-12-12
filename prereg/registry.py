"""Freeze a test before the data exists, and refuse to score it if anything moved.

A registration pins the exact code that will produce the forward record:
whole files by sha256, and individual functions by a hash of their syntax
tree (so a reformat does not count as a change, but a new default argument,
decorator or constant does). It also fixes the hypothesis, the metric, the
significance level and the first out-of-sample date.

The forward ledger is append-only and hash-chained. ``append`` checks the
registration first, so an edited strategy cannot quietly keep writing to a
record that was registered under different code; there is no re-pin path,
only a new registration.
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _find(tree: ast.AST, qualname: str):
    node = tree
    for part in qualname.split("."):
        body = getattr(node, "body", [])
        node = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.name == part), None)
        if node is None:
            raise KeyError(qualname)
    return node


def function_fingerprint(path: Path, qualname: str) -> str:
    """Hash of a function's (or class's) syntax tree, decorators and defaults included, docstrings excluded."""
    node = _find(ast.parse(Path(path).read_text()), qualname)
    node = ast.parse(ast.unparse(node)).body[0]          # a fresh copy we can edit
    for n in ast.walk(node):
        body = getattr(n, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            n.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


@dataclass
class Registration:
    name: str
    hypothesis: str
    metric: str
    decision_rule: str
    alpha: float
    oos_start: str                         # first date whose data may enter the record
    files: dict = field(default_factory=dict)          # relative path -> sha256
    functions: dict = field(default_factory=dict)      # "path::qualname" -> fingerprint
    frozen_utc: str = ""
    digest: str = ""

    def body(self) -> dict:
        d = asdict(self)
        d.pop("digest")
        return d

    def compute_digest(self) -> str:
        return hashlib.sha256(json.dumps(self.body(), sort_keys=True).encode()).hexdigest()


def freeze(root: Path, *, name, hypothesis, metric, decision_rule, alpha, oos_start,
           files=(), functions=(), now=None) -> Registration:
    root = Path(root)
    reg = Registration(name=name, hypothesis=hypothesis, metric=metric, decision_rule=decision_rule,
                       alpha=float(alpha), oos_start=oos_start,
                       files={f: file_digest(root / f) for f in files},
                       functions={fn: function_fingerprint(root / fn.split("::")[0], fn.split("::")[1])
                                  for fn in functions},
                       frozen_utc=(now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds"))
    reg.digest = reg.compute_digest()
    return reg


def save(reg: Registration, path: Path):
    Path(path).write_text(json.dumps(asdict(reg), indent=2, sort_keys=True) + "\n")


def load(path: Path) -> Registration:
    return Registration(**json.loads(Path(path).read_text()))


def verify(reg: Registration, root: Path) -> list[str]:
    """Everything that no longer matches the frozen state. Empty means the registration holds."""
    root = Path(root)
    problems = []
    if reg.compute_digest() != reg.digest:
        problems.append("the registration file itself was edited after freezing")
    for f, h in reg.files.items():
        p = root / f
        if not p.exists():
            problems.append(f"{f}: missing")
        elif file_digest(p) != h:
            problems.append(f"{f}: changed since the freeze")
    for fn, h in reg.functions.items():
        path, qual = fn.split("::")
        try:
            if function_fingerprint(root / path, qual) != h:
                problems.append(f"{fn}: changed since the freeze")
        except (FileNotFoundError, KeyError, SyntaxError):
            problems.append(f"{fn}: missing")
    return problems


class RegistrationBroken(RuntimeError):
    pass


class ForwardLedger:
    """Append-only JSON lines. Each entry carries the previous entry's hash."""

    GENESIS = "0" * 64

    def __init__(self, path: Path, reg: Registration, root: Path):
        self.path, self.reg, self.root = Path(path), reg, Path(root)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    @staticmethod
    def _hash(entry: dict) -> str:
        e = {k: v for k, v in entry.items() if k != "hash"}
        return hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()

    def append(self, date: str, payload: dict) -> dict:
        problems = verify(self.reg, self.root)
        if problems:
            raise RegistrationBroken("; ".join(problems))
        if date < self.reg.oos_start:
            raise ValueError(f"{date} is before the registered out-of-sample start {self.reg.oos_start}")
        prev = self.entries()
        if prev and date <= prev[-1]["date"]:
            raise ValueError(f"{date} is not after the last recorded date {prev[-1]['date']}")
        entry = dict(seq=len(prev), date=date, registration=self.reg.digest, payload=payload,
                     prev=prev[-1]["hash"] if prev else self.GENESIS)
        entry["hash"] = self._hash(entry)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def check_chain(self) -> list[str]:
        problems, prev = [], self.GENESIS
        for i, e in enumerate(self.entries()):
            if e.get("seq") != i:
                problems.append(f"entry {i}: sequence number {e.get('seq')}")
            if e.get("prev") != prev:
                problems.append(f"entry {i}: does not chain to the entry before it")
            if self._hash(e) != e.get("hash"):
                problems.append(f"entry {i}: contents edited after it was written")
            if e.get("registration") != self.reg.digest:
                problems.append(f"entry {i}: written under a different registration")
            prev = e.get("hash")
        return problems
