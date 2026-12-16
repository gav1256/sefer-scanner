import pytest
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
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache" / "sefer-ocr"))    # no Talmud scans cached there
    base = tmp_path / "baseline.json"
    args = ["--baseline", str(base), "--work", str(tmp_path / "w")]
    assert regress.main(args + ["--update"]) == 0
    assert json.loads(base.read_text(encoding="utf-8"))["sets"]["synth"]["metrics"] == {"ALL/lines found": 98.0}
    assert regress.main(args) == 0
    out = capsys.readouterr().out
    assert "formats:\n  skipped" in out                           # no page images here
    assert "vilna:\n  skipped: " in out                            # ... and nothing is downloaded unasked
    try:
        import rapidfuzz  # noqa: F401  (without it the Talmud eval cannot load at all)
        assert "vilna:\n  skipped: 30 of the scans are not in the cache" in out
    except ImportError:
        pass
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


REPORT = {"line": {"CER": 1.5, "gemara": {"CER": 2.5, "coverage": 94.0}, "rashi": {"CER": 1.2, "coverage": 88.0},
                   "tosafot": {"CER": 0.7, "coverage": 85.0}},
          "chunk": {"CER": 1.0, "gemara": {"CER": 1.3, "coverage": 90.0}, "rashi": {"CER": 1.1, "coverage": 87.0},
                    "tosafot": {"CER": 0.6, "coverage": 83.0}},
          "streams": {"talmud_pages": 30, "of": 30, "purity": 95.8, "notes_in_text_streams": 229,
                      "text_in_other_streams": 762, "not_talmud": []},
          "order": {"follow": 97.5, "pairs": 3356, "in_sequence": 97.2, "placed": 3445}}


def test_a_talmud_page_no_longer_found_is_a_regression_though_no_error_rate_moves():
    """Round 12: how the Talmud pages' lines are filed and ordered is stored
    with the error rates, which cannot see it."""
    base = {"metrics": regress.talmud_metrics(REPORT)}
    assert base["metrics"]["ALL/talmud pages"] == 30 and base["metrics"]["rashi/coverage"] == 88.0
    assert regress.compare(base, {"metrics": regress.talmud_metrics(REPORT)}, regress.TALMUD_RULES) == []
    lost = json.loads(json.dumps(REPORT))
    lost["streams"]["talmud_pages"] = 29
    bad = regress.compare(base, {"metrics": regress.talmud_metrics(lost)}, regress.TALMUD_RULES)
    assert len(bad) == 1 and bad[0].startswith("ALL/talmud pages: 30.0 -> 29.0")
    # a few lines changing stream are within the room; a column filed with the wrong text, or read out of order, is not
    moved = json.loads(json.dumps(REPORT))
    moved["streams"].update(purity=95.5, notes_in_text_streams=240)
    moved["order"].update(follow=97.3)
    assert regress.compare(base, {"metrics": regress.talmud_metrics(moved)}, regress.TALMUD_RULES) == []
    moved["streams"].update(purity=93.0, notes_in_text_streams=300)
    moved["order"].update(follow=96.0, in_sequence=95.0)
    bad = regress.compare(base, {"metrics": regress.talmud_metrics(moved)}, regress.TALMUD_RULES)
    assert sorted(b.split(":")[0] for b in bad) == ["ALL/notes in text streams", "ALL/order follow",
                                                    "ALL/order in sequence", "ALL/purity"]
    # a commentary column filed as footnotes: purity and order may even look better, the count does not
    gone = json.loads(json.dumps(REPORT))
    gone["streams"].update(purity=96.5, text_in_other_streams=830)
    gone["order"].update(follow=99.0)
    bad = regress.compare(base, {"metrics": regress.talmud_metrics(gone)}, regress.TALMUD_RULES)
    assert [b.split(":")[0] for b in bad] == ["ALL/text in other streams"]
    better = json.loads(json.dumps(REPORT))
    better["streams"].update(purity=97.0, notes_in_text_streams=150)
    better["line"]["CER"] = 1.2
    assert regress.compare(base, {"metrics": regress.talmud_metrics(better)}, regress.TALMUD_RULES) == []


def test_the_talmud_set_scores_a_folder_already_read_and_is_skipped_without_its_scans(tmp_path, monkeypatch):
    pytest.importorskip("rapidfuzz")
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache" / "sefer-ocr"))
    assert "not in the cache" in regress.run_talmud("vilna", tmp_path, None, False, False)
    assert "--edition bomberg" in regress.run_talmud("bomberg", tmp_path, None, False, False)
    import eval_vilna
    seen = []
    monkeypatch.setattr(eval_vilna, "not_cached", lambda edition: [])
    monkeypatch.setattr(eval_vilna, "evaluate", lambda args: seen.append(args) or json.loads(json.dumps(REPORT)))
    assert "no pages read" in regress.run_talmud("vilna", tmp_path, None, False, True)
    (tmp_path / "vilna-work" / "layout").mkdir(parents=True)
    r = regress.run_talmud("vilna", tmp_path, None, False, True)
    assert r["config"] == {"edition": "vilna", "pages": 30} and r["metrics"]["ALL/order follow"] == 97.5
    assert seen[-1][-1] == "--score-only" and (tmp_path / "vilna-work" / "layout").is_dir()
    r = regress.run_talmud("vilna", tmp_path, 2, False, False)          # a reading: a fresh folder, --adapt off
    assert seen[-1][-4:] == ["--adapt", "off", "--workers", "2"] and not (tmp_path / "vilna-work").exists()
    assert r["seconds_per_page"] is not None


def test_the_talmud_sets_name_the_pages_not_found_as_talmud_pages():
    """Round 14: the baseline keeps which pages were not found as Talmud
    pages (Bomberg has two), so a page lost while another is gained, which
    leaves the count as it was, is still flagged, and by name."""
    base = {"metrics": regress.talmud_metrics(REPORT), "not_talmud": ["Yevamot_100b", "Bava_Batra_150a"]}
    same = {"metrics": regress.talmud_metrics(REPORT), "not_talmud": ["Bava_Batra_150a", "Yevamot_100b"]}
    assert regress.compare(base, same, regress.TALMUD_RULES) == []
    swapped = {"metrics": regress.talmud_metrics(REPORT), "not_talmud": ["Yevamot_100b", "Gittin_10b"]}
    assert regress.compare(base, swapped, regress.TALMUD_RULES) == ["no longer found as Talmud pages: Gittin_10b"]
    # a baseline stored before the list was kept compares the numbers alone
    assert regress.compare({"metrics": base["metrics"]}, swapped, regress.TALMUD_RULES) == []
