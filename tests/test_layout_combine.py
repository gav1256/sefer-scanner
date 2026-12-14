import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "layout_model"))
import combine  # noqa: E402


def test_gematria_round_trip():
    for n in range(1, 1000):
        assert combine.gematria(combine.to_hebrew(n)) == n
    assert combine.to_hebrew(15) == "טו" and combine.to_hebrew(16) == "טז"
    assert combine.gematria('קמ"ח') == 148


def test_lookalike_alternates():
    assert 148 in combine.values("קמה")      # ה read for ח


def _book(n=40, start=101):
    # vFlat-style: odd image N = printed N, even image N = printed N - 2
    return {i: (i if i % 2 else i - 2) for i in range(start, start + n)}


def test_sequence_fills_and_overrules():
    truth = _book()
    cands = {i: {"text": str(v), "conf": 0.9} for i, v in truth.items()}
    cands[110] = {"text": None, "conf": 0.0}          # box found, nothing read
    cands[115] = {"text": "4", "conf": 0.5}           # weak misread
    cands[120] = {"text": "קיח", "conf": 0.6}         # Hebrew letters, 118
    out = combine.fit_sequence(cands)
    assert all(out[i]["value"] == v for i, v in truth.items()), \
        {i: out[i] for i in truth if out[i]["value"] != truth[i]}


def test_sequence_leave_one_out():
    truth = _book()
    for held in truth:
        cands = {i: {"text": str(v), "conf": 0.9} for i, v in truth.items() if i != held}
        cands[held] = {"text": None, "conf": 0.0}
        assert combine.fit_sequence(cands)[held]["value"] == truth[held]
