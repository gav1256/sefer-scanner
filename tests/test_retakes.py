import json

from PIL import Image

from sefer_ocr import retakes as T

WORDS = ("courtyard temple gates chambers priests entered morning eastern northern southern western "
         "altar offering bread incense candelabrum sanctuary holy measured cubits wall height width "
         "length porch steps windows pillars palm trees carvings cherubim doors hinges thresholds").split()


def _lay(work, key, words, conf, bad_line=None):
    lines = []
    for i in range(0, len(words), 6):
        t = " ".join(words[i:i + 6])
        lines.append({"bbox": [0, i * 10, 500, i * 10 + 30], "text": t, "conf": conf, "height": 30, "body": 15})
    if bad_line is not None:
        lines[bad_line] = {**lines[bad_line], "text": "c0urtyard tenple gatcs chambers priests entercd", "conf": 40}
    seg = {"id": "s1", "kind": "text", "bbox": [0, 0, 500, 400], "lines": lines,
           "text": " ".join(l["text"] for l in lines)}
    (work / "layout").mkdir(parents=True, exist_ok=True)
    (work / "layout" / f"{key}.json").write_text(json.dumps({"image": f"{key}.png", "segments": [seg]}))


def test_retake_found_and_merged(tmp_path):
    other = [w + "x" for w in WORDS]          # a different page
    _lay(tmp_path, "p001", other, 90)
    _lay(tmp_path, "p002", WORDS, 92, bad_line=0)   # read well but for one line
    _lay(tmp_path, "p002a", WORDS, 70)              # the same page again, read worse
    _lay(tmp_path, "p003", [w + "y" for w in WORDS], 90)
    groups = T.find_retakes(tmp_path)
    assert groups == [("p002", ["p002a"])]
    seen = {w: 3 for w in WORDS}
    assert T.merge_reading(tmp_path, "p002", "p002a", lex={}, seen=seen) == 4
    seg = json.loads((tmp_path / "layout" / "p002.json").read_text())["segments"][0]
    assert seg["lines"][0]["text"] == "courtyard temple gates chambers priests entered"
    assert seg["lines"][0]["ocr_text"].startswith("c0urtyard")
    assert seg["text"].startswith("courtyard temple gates")


def test_typed_text_is_not_overwritten(tmp_path):
    _lay(tmp_path, "p001", WORDS, 92, bad_line=0)
    _lay(tmp_path, "p002", WORDS, 95)
    lp = tmp_path / "layout" / "p001.json"
    lay = json.loads(lp.read_text())
    lay["segments"][0]["fixed_by"] = "typed"
    lp.write_text(json.dumps(lay))
    assert T.merge_reading(tmp_path, "p001", "p002", lex={}, seen={w: 3 for w in WORDS}) == 0


def test_known_word_is_never_swapped(tmp_path):
    """A right word read on the kept photo stays, even where the other
    photo read something else with more confidence (פסח must not become פסה)."""
    import json
    for key, word, conf in (("p001", "פסח", 60), ("p002", "פסה", 95)):
        lines = [{"bbox": [0, 0, 500, 30], "text": f"בחג {word} אוכלים מצה ומרור בליל הסדר", "conf": conf}]
        seg = {"id": "s1", "kind": "text", "bbox": [0, 0, 500, 30], "lines": lines, "text": lines[0]["text"]}
        (tmp_path / "layout").mkdir(exist_ok=True)
        (tmp_path / "layout" / f"{key}.json").write_text(json.dumps({"segments": [seg]}, ensure_ascii=False))
    lex = {w: 5 for w in "בחג פסח אוכלים מצה ומרור בליל הסדר".split()}
    assert T.merge_reading(tmp_path, "p001", "p002", lex=lex, seen={}) == 0
    del lex["פסח"]
    lex["פסה"] = 1      # now the kept photo's word is the unknown one
    assert T.merge_reading(tmp_path, "p001", "p002", lex=lex, seen={}) == 1


def test_same_picture(tmp_path):
    im = Image.effect_noise((600, 800), 40).convert("RGB")
    im.save(tmp_path / "a.png")
    im.save(tmp_path / "b.jpg", quality=95)          # the same picture saved again
    im.rotate(2).save(tmp_path / "c.png")            # another photo of it
    a, b, c = (T.picture_key(tmp_path / n) for n in ("a.png", "b.jpg", "c.png"))
    assert T.same_picture(a, a) and T.same_picture(a, b) and not T.same_picture(a, c)


def test_same_pixels_tells_pages_apart(tmp_path):
    """Two blank pages that differ only in their page number are not copies."""
    from PIL import ImageDraw, ImageFont
    for n in (11, 12):
        im = Image.new("L", (1200, 1700), 255)
        ImageDraw.Draw(im).text((580, 1600), str(n), fill=0, font=ImageFont.load_default(36))
        im.save(tmp_path / f"{n}.png")
    Image.open(tmp_path / "11.png").convert("RGB").save(tmp_path / "11.jpg", quality=80)
    a, b = T.picture_key(tmp_path / "11.png"), T.picture_key(tmp_path / "12.png")
    assert T.same_picture(a, b)                       # the thumbnails can't tell
    assert not T.same_pixels(tmp_path / "11.png", tmp_path / "12.png")
    assert T.same_pixels(tmp_path / "11.png", tmp_path / "11.jpg")
