"""Files on any path, written whole, and tesseract without a console window."""
import json
import os
import subprocess

import numpy as np
import pytest

from sefer_ocr import extract, fileio, rescan


def test_images_are_written_and_read_on_a_path_with_hebrew_letters(tmp_path):
    d = tmp_path / "ספר פניני שמחה"
    d.mkdir()
    img = (np.arange(60 * 40) % 251).astype(np.uint8).reshape(60, 40)
    assert fileio.imwrite(d / "עמוד.png", img)
    assert np.array_equal(fileio.imread(d / "עמוד.png", 0), img)
    assert fileio.imread(d / "missing.png") is None
    (d / "empty.png").write_bytes(b"")
    assert fileio.imread(d / "empty.png") is None


def test_unclear_spot_crops_are_saved_under_a_hebrew_work_folder(tmp_path):
    work = tmp_path / "עבודה"
    work.mkdir()
    gray = np.full((200, 300), 255, np.uint8)
    gray[80:100, 50:250] = 0
    rel = rescan._save_crop(work, "p001", {"id": "s3", "bbox": [50, 80, 250, 100], "lines": [{"height": 20}]}, gray)
    got = fileio.imread(work / rel, 0)
    assert got is not None and got.shape[0] >= 20 and got.min() == 0


def test_json_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    lp = tmp_path / "p001.json"
    lay = {"segments": [{"text": "אמר רבי"}], "n": 1}
    fileio.write_json(lp, lay)
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(lay, ensure_ascii=False, indent=1), encoding="utf-8")
    assert lp.read_bytes() == plain.read_bytes()      # the same file as before
    # the move fails (power cut, disk full): the old file is whole, nothing is left behind
    monkeypatch.setattr(fileio.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        fileio.write_json(lp, {"segments": [], "n": 2})
    assert json.loads(lp.read_text(encoding="utf-8"))["n"] == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p001.json", "plain.json"]


def test_tesseract_is_started_without_a_window_on_windows(monkeypatch):
    seen = {}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: seen.update(kw) or "ran")
    monkeypatch.setattr(fileio.sys, "platform", "win32")
    assert fileio.run(["tesseract", "--version"], timeout=5) == "ran"
    assert seen == {"timeout": 5, "creationflags": 0x08000000}
    seen.clear()
    monkeypatch.setattr(fileio.sys, "platform", "linux")
    fileio.run(["tesseract"])
    assert seen == {}


def test_no_module_starts_a_program_or_writes_an_image_past_the_helpers():
    import re
    from pathlib import Path
    src = Path(fileio.__file__).parent
    for p in src.glob("*.py"):
        if p.name == "fileio.py":
            continue
        s = p.read_text(encoding="utf-8")
        assert not re.search(r"subprocess\.(run|Popen|call|check_output)\(", s), p.name
        assert "cv2.imwrite(" not in s and "cv2.imread(" not in s, p.name


def test_a_page_read_again_keeps_its_layout_until_the_new_one_is_there(tmp_path, monkeypatch):
    from PIL import Image
    img = tmp_path / "p001.png"
    Image.new("RGB", (200, 300), "white").save(img)
    lp = tmp_path / "p001.json"
    lp.write_text('{"old": true}', encoding="utf-8")
    args = (img, "book.pdf", tmp_path, 3, "eng+heb", True, "heb", "Hebrew", "English", "auto", "heb", None)
    assert extract._read_page(*args) == lp and json.loads(lp.read_text()) == {"old": True}   # kept as it is

    def fails(*a, **k):
        raise KeyboardInterrupt      # the run is stopped in the middle of the page
    monkeypatch.setattr(extract, "analyse_v3", fails)
    with pytest.raises(KeyboardInterrupt):
        extract._read_page(*args, {"gutter": None, "curl": []})
    assert json.loads(lp.read_text()) == {"old": True}

    monkeypatch.setattr(extract, "analyse_v3", lambda *a, **k: {"segments": [], "new": True})
    extract._read_page(*args, {"gutter": None, "curl": []})
    assert json.loads(lp.read_text())["new"] is True and json.loads(lp.read_text())["adapted"] is True
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []
