"""Download the OFL Hebrew fonts synth_initials.py draws with (Google Fonts
repository on GitHub). Culmus and Noto Hebrew come from the system
(apt install culmus fonts-noto-extra fonts-noto-core).

python tools/initials/fetch_fonts.py OUT_DIR
"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FILES = """alef/Alef-Bold.ttf alef/Alef-Regular.ttf amaticsc/AmaticSC-Bold.ttf assistant/Assistant[wght].ttf
bellefair/Bellefair-Regular.ttf bonanova/BonaNova-Bold.ttf davidlibre/DavidLibre-Bold.ttf
davidlibre/DavidLibre-Regular.ttf frankruhllibre/FrankRuhlLibre[wght].ttf fredoka/Fredoka[wdth,wght].ttf
gveretlevin/GveretLevin-Regular.ttf heebo/Heebo[wght].ttf ibmplexsanshebrew/IBMPlexSansHebrew-Bold.ttf
karantina/Karantina-Bold.ttf karantina/Karantina-Regular.ttf miriamlibre/MiriamLibre[wght].ttf
notorashihebrew/NotoRashiHebrew[wght].ttf notosanshebrew/NotoSansHebrew[wdth,wght].ttf
notoserifhebrew/NotoSerifHebrew[wdth,wght].ttf playpensanshebrew/PlaypenSansHebrew[wght].ttf
rubik/Rubik[wght].ttf secularone/SecularOne-Regular.ttf suezone/SuezOne-Regular.ttf tinos/Tinos-Bold.ttf
varelaround/VarelaRound-Regular.ttf""".split()
FILES += [f"rubik{k.lower()}/Rubik{k}-Regular.ttf" for k in (
    "80sFade Beastly BrokenFax Bubbles Burned Dirt Distressed DoodleShadow DoodleTriangles Gemstones Glitch "
    "GlitchPop Iso Lines Maps MarkerHatch Maze Microbe MonoOne Moonrocks Pixels Puddles Scribble SprayPaint "
    "Storm Vinyl WetPaint").split()]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dst = out / f.split("/")[1]
        if dst.exists():
            continue
        url = BASE + f.replace("[", "%5B").replace("]", "%5D")
        try:
            dst.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        except Exception as e:  # noqa: BLE001
            print("missed", f, e)
    print(len(list(out.glob("*.ttf"))), "fonts in", out)


if __name__ == "__main__":
    main()
