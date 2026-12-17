"""A reader on the web out of reach (offline, a firewall, certificates the
computer cannot check) does not lose the page: it is read with the local
OCR, and the person is told about the connection, not asked to retake it."""
import json
import ssl
import urllib.error

from PIL import Image

from sefer_ocr import extract, net, rashi
from sefer_ocr import rescan as R


def test_network_errors_are_told_apart():
    assert net.is_network_error(urllib.error.URLError(ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED")))
    assert net.is_network_error(TimeoutError())
    try:
        try:
            raise ConnectionResetError()
        except OSError as e:
            raise RuntimeError("download failed") from e
    except RuntimeError as e:
        assert net.is_network_error(e)
    assert not net.is_network_error(ValueError("bad page"))
    assert net.looks_like_network("URLError: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED]>")
    assert not net.looks_like_network("IndexError: list index out of range")


def test_rashi_model_out_of_reach_reads_on(monkeypatch, tmp_path):
    monkeypatch.setattr(rashi, "NETWORK_PROBLEM", "")
    monkeypatch.setattr(rashi, "cache_dir", lambda: tmp_path)
    calls = []

    def fail(t=None):
        calls.append(1)
        raise urllib.error.URLError("no route to host")
    monkeypatch.setattr(rashi, "ensure_model", fail)
    assert rashi.model_or_none() is None and rashi.model_or_none() is None
    assert len(calls) == 1 and "could not be downloaded" in rashi.NETWORK_PROBLEM
    segs = [{"kind": "text", "stream": "a", "text": "x", "lines": [{"text": "x", "bbox": [0, 0, 5, 5]}]}]
    assert rashi.apply(Image.new("L", (10, 10)), segs, [{"id": "a", "level": 1}]) == 0
    assert segs[0]["text"] == "x"


def test_page_read_locally_when_a_web_reader_fails(monkeypatch, tmp_path):
    def analyse_v3(img, langs, gutter=None, rashi_mode="auto", **k):
        if rashi_mode != "off":
            raise urllib.error.URLError(ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED"))
        return {"image": img.name, "size": [10, 10], "body_size": 0.0, "segments": [], "paragraphs": [],
                "streams": [], "page_kinds": [], "extractor": 3, "gutter": gutter}
    monkeypatch.setattr(extract, "upright", lambda img: 0)
    monkeypatch.setattr(extract, "prepare", lambda img, dewarp=True: {"gutter": 0, "curl": []})
    monkeypatch.setattr(extract, "analyse_v3", analyse_v3)
    img = tmp_path / "p001.png"
    Image.new("RGB", (10, 10), "white").save(img)
    lp = extract._read_page(img, "p001.png", tmp_path, 3, "eng+heb", True, "", "Hebrew", "English",
                            "auto", "heb", None)
    lay = json.loads(lp.read_text(encoding="utf-8"))
    assert not lay.get("error") and "could not be reached" in lay["network"]


def test_offline_pages_are_one_note_not_retakes():
    off = [{"image": 1, "key": "p001", "file": "a.pdf", "pdf_page": 1, "side": "", "printed": "",
            "read": True, "why": "URLError: CERTIFICATE_VERIFY_FAILED"}]
    rep = {"sequence": [], "pages_to_check": [], "unclear": [], "offline": off}
    acts = R.rescan_list(rep)
    assert [e["action"] for e in acts] == ["network"]
    assert "nothing needs to be photographed again" in acts[0]["text"]


def test_check_lists_offline_pages(tmp_path):
    from tests.test_rescan import _page
    from sefer_ocr.extract import extract as run
    src = tmp_path / "src"
    src.mkdir()
    imgs = []
    for i, n in enumerate([11, 12], 1):
        p = src / f"img{i:02d}.png"
        _page(p, n)
        imgs.append(p)
    work = tmp_path / "work"
    run(imgs, work, adapt="off")
    lp = sorted((work / "layout").glob("*.json"))[1]
    lay = json.loads(lp.read_text(encoding="utf-8"))
    lay["network"] = "the DictaRashi Rashi-script reader could not be downloaded (URLError: timed out)"
    lp.write_text(json.dumps(lay), encoding="utf-8")
    rep = R.check(work)
    net_e = [e for e in rep["rescan"] if e["action"] == "network"]
    assert len(net_e) == 1 and net_e[0]["pages"][0]["image"] == 2
    assert not [e for e in rep["rescan"] if e["action"] == "retake"]
