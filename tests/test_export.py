from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_export() -> object:
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_latex.py"
    spec = importlib.util.spec_from_file_location("export_latex", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_fixture_csv(tmp_path) -> None:
    mod = _load_export()
    results = tmp_path / "results"
    out = tmp_path / "generated"
    results.mkdir()
    (results / "table_demo.csv").write_text(
        "name,value,count\na_b,0.123456,7\nc,NaN,9\n", encoding="utf-8"
    )
    rc = mod.main(["--results", str(results), "--out", str(out)])  # type: ignore[attr-defined]
    assert rc == 0
    tex = (out / "table_demo.tex").read_text(encoding="utf-8")
    assert r"\begin{table}" in tex
    assert r"a\_b" in tex
    assert "0.123" in tex
    assert "7" in tex
    assert r"\label{tab:demo}" in tex
