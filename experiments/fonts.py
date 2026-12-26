"""Fonts for the synthetic sheets of the experiments (t3, t4), on any OS.

The experiments print sheets in fonts that are NOT in the reader templates
(tools/make_templates.py: Arial, Verdana, Consolas, Tahoma, Courier New,
Times, Arial Narrow and their Linux look-alikes). Each held-out font has a
list of candidate files: the Linux one first, then a Windows font of the same
kind that is also not a template font. The first file that exists is used,
and its real name is reported, so a result never claims a font it did not use.
"""

from __future__ import annotations

from pathlib import Path

WIN = "C:/Windows/Fonts/"
GF = "/usr/share/fonts/truetype/google-fonts/ofl/"

HELD_OUT_CANDIDATES: dict[str, list[str]] = {
    "Inter Bold":     ["/usr/share/fonts/opentype/inter/Inter-Bold.otf", WIN + "segoeuib.ttf"],
    "Fira Sans Bold": [GF + "firasans/FiraSans-Bold.ttf", WIN + "calibrib.ttf"],
    "Roboto":         [GF + "roboto/Roboto[wdth,wght].ttf", WIN + "trebucbd.ttf"],
    "Open Sans":      [GF + "opensans/OpenSans[wdth,wght].ttf", WIN + "Candarab.ttf"],
    "Montserrat":     [GF + "montserrat/Montserrat[wght].ttf", WIN + "bahnschrift.ttf"],
}
HERSHEY = "Hershey (OpenCV)"


def first_existing(paths) -> str | None:
    return next((p for p in paths if Path(p).is_file()), None)


def label(name: str, path: str) -> str:
    """'Inter Bold' if the Linux file was found, else 'segoeuib (for Inter Bold)'."""
    return name if path == HELD_OUT_CANDIDATES.get(name, [path])[0] else f"{Path(path).stem} (for {name})"


def held_out_fonts(cli_fonts=None, with_hershey=True) -> dict[str, str | None]:
    """{label: font path}; Hershey (OpenCV built-in, path None) always works.

    cli_fonts: paths given with --font; they replace the default list.
    Fonts with no file on this machine are left out (with a message)."""
    out: dict[str, str | None] = {}
    if cli_fonts:
        for p in cli_fonts:
            if not Path(p).is_file():
                raise FileNotFoundError(f"--font {p}: no such file")
            out[Path(p).stem] = str(p)
    else:
        for name, cands in HELD_OUT_CANDIDATES.items():
            p = first_existing(cands)
            if p is None:
                print(f"[fonts] {name}: no file found on this machine, skipped")
                continue
            out[label(name, p)] = p
    if with_hershey:
        out[HERSHEY] = None
    return out


def sheet_font(cli_font=None) -> tuple[str, str | None]:
    """One font for the generated tracking sheets (t4): (label, path or None)."""
    if cli_font:
        if not Path(cli_font).is_file():
            raise FileNotFoundError(f"--font {cli_font}: no such file")
        return Path(cli_font).stem, str(cli_font)
    p = first_existing(HELD_OUT_CANDIDATES["Inter Bold"])
    return (label("Inter Bold", p), p) if p else (HERSHEY, None)
