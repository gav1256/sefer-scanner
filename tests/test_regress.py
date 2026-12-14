"""tools/regress.py: the comparison with the stored baseline."""
import importlib.util
import json
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location("regress", TOOLS / "regress.py")
regress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regress)


def test_number_reads_the_evals_cells():
    assert regress.number(" 97.6%") == 97.6
    assert regress.number("1/114") == 1
    assert regress.number(3) == 3.0
    assert regress.number("   - ") is None


def test_compare_flags_only_what_got_worse_by_more_than_allowed():
    rules = {"lines found": ("up", 0.3), "CER square": ("down", 0.05)}
    base = {"metrics": {"ALL/lines found": 98.5, "ALL/CER square": 0.10, "prose/CER square": 0.10,
                        "ALL/unknown": 5.0}, "seconds_per_page": 4.0}
    same = json.loads(json.dumps(base))
    assert regress.compare(base, same, rules) == []
    better = {"metrics": {"ALL/lines found": 99.0, "ALL/CER square": 0.02, "prose/CER square": 0.0}}
    assert regress.compare(base, better, rules) == []
    within = {"metrics": {"ALL/lines found": 98.3, "ALL/CER square": 0.14, "prose/CER square": 0.19}}
    assert regress.compare(base, within, rules) == []
    worse = {"metrics": {"ALL/lines found": 98.0, "ALL/CER square": 0.17, "prose/CER square": 0.19}}
    bad = regress.compare(base, worse, rules)
    assert len(bad) == 2 and bad[0].startswith("ALL/lines found") and bad[1].startswith("ALL/CER square")
    # a family alone has twice the room; a metric that vanished is a regression
    gone = {"metrics": {"ALL/lines found": 98.5, "prose/CER square": 0.25}}
    bad = regress.compare(base, gone, rules)
    assert any("missing" in b for b in bad) and any(b.startswith("prose/CER square") for b in bad)
    slow = dict(same, seconds_per_page=7.0)
    assert regress.compare(base, slow, rules) == []
    assert regress.compare(base, slow, rules, time_tolerance=1.5)


def test_run_exits_nonzero_on_a_regression_and_skips_absent_sets(tmp_path, monkeypatch, capsys):
    result = {"config": {"books": ["a"], "pages": 2}, "metrics": {"ALL/lines found": 98.0}, "seconds_per_page": 3.0}
    monkeypatch.setattr(regress, "run_synth", lambda *a: json.loads(json.dumps(result)))
    base = tmp_path / "baseline.json"
    args = ["--baseline", str(base), "--work", str(tmp_path / "w")]
    assert regress.main(args + ["--update"]) == 0
    assert json.loads(base.read_text())["sets"]["synth"]["metrics"] == {"ALL/lines found": 98.0}
    assert regress.main(args) == 0
    assert "formats:\n  skipped" in capsys.readouterr().out      # no page images here
    result["metrics"]["ALL/lines found"] = 96.0
    assert regress.main(args) == 1
    result["config"]["pages"] = 3                                  # other pages: not comparable
    assert regress.main(args) == 2


def test_the_stored_baseline_holds_numbers_only():
    base = json.loads(regress.BASELINE.read_text(encoding="utf-8"))
    assert base["sets"]
    for s in base["sets"].values():
        assert s["config"]["pages"] > 0 and s["metrics"]
        assert all(v is None or isinstance(v, (int, float)) for v in s["metrics"].values())
