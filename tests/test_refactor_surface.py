"""Public surface snapshot for the behaviour-preserving refactor (tasks/plan.md, T3).

Compares the HTTP routes of ``api.main.app`` and the public names / module lists of ``classroom_monitor``,
``storage`` and ``exam_monitor`` with ``tests/golden/surface.json``.  When a change is intentional
(a route or export is added, moved or removed on purpose), re-capture and commit the new snapshot:

    venv/Scripts/python.exe tests/test_refactor_surface.py --capture
"""
from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "golden" / "surface.json"
PACKAGES = ("classroom_monitor", "storage", "exam_monitor")
EXTRA_EXPORTS = ("storage.repositories",)  # a module whose names many importers rely on
HINT = "If this change is intentional, re-capture with: venv/Scripts/python.exe tests/test_refactor_surface.py --capture"


def _walk(routes, prefix: str = ""):
    """Every route, descending into included routers (FastAPI keeps those lazy in ``app.routes``)."""
    for r in routes:
        if type(r).__name__ == "_IncludedRouter":
            yield from _walk(r.original_router.routes, prefix + (getattr(r.include_context, "prefix", "") or ""))
            continue
        path = prefix + getattr(r, "path", getattr(r, "name", "?"))
        methods = getattr(r, "methods", None)
        if methods:
            for m in methods:
                if m not in ("HEAD", "OPTIONS"):
                    yield m, path
        else:  # websocket / mount
            yield ("WEBSOCKET" if "WebSocket" in type(r).__name__ else type(r).__name__.upper()), path


def _routes() -> list[list[str]]:
    from api.main import app

    return sorted([m, p] for m, p in set(_walk(app.routes)))


def _public_names(module_name: str) -> list[str]:
    mod = importlib.import_module(module_name)
    names = getattr(mod, "__all__", None)
    if names is None:
        names = [n for n in vars(mod) if not n.startswith("_") and not isinstance(getattr(mod, n), types.ModuleType)]
    return sorted(set(names))


def _modules(package: str) -> list[str]:
    base = ROOT / package
    out = []
    for p in base.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        out.append(".".join(parts))
    return sorted(out)


def build_surface() -> dict:
    return {
        "routes": _routes(),
        "exports": {name: _public_names(name) for name in (*PACKAGES, *EXTRA_EXPORTS)},
        "modules": {name: _modules(name) for name in PACKAGES},
    }


def _diff(kind: str, old: list, new: list) -> list[str]:
    o, n = {json.dumps(x) for x in old}, {json.dumps(x) for x in new}
    return [f"{kind}: removed {x}" for x in sorted(o - n)] + [f"{kind}: added {x}" for x in sorted(n - o)]


def test_public_surface_matches_snapshot():
    golden = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    now = build_surface()
    problems = _diff("route", golden["routes"], now["routes"])
    for name in golden["exports"]:
        problems += _diff(f"export {name}", golden["exports"][name], now["exports"][name])
    for name in golden["modules"]:
        problems += _diff(f"module in {name}", golden["modules"][name], now["modules"][name])
    assert not problems, "Public surface changed:\n  " + "\n  ".join(problems) + "\n" + HINT


if __name__ == "__main__":
    if "--capture" not in sys.argv:
        raise SystemExit(__doc__)
    import os
    import tempfile

    os.environ.setdefault("DATABASE_URL", f"sqlite:///{(Path(tempfile.mkdtemp(prefix='vigil-surface-')) / 's.db').as_posix()}")  # never the real DB
    sys.path.insert(0, str(ROOT))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    surface = build_surface()
    SNAPSHOT.write_text(json.dumps(surface, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {SNAPSHOT}: {len(surface['routes'])} routes, "
          + ", ".join(f"{k}={len(v)}" for k, v in surface["exports"].items()))
