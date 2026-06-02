"""Single source of truth for fonts, paths, and the class list.

URL strategy
------------
All Google Fonts are served via the jsDelivr CDN mirror of the
`fontsource/fonts` project. This is far more reliable than the
`google/fonts` GitHub raw URLs (which were restructured in 2023 to use
variable fonts with `[wght].ttf` filenames). The CDN exposes the same
TTF binaries as `google/fonts` used to host, but with stable
`latin-<weight>-normal.ttf` paths:

    https://cdn.jsdelivr.net/fontsource/fonts/<font-name>@latest/latin-400-normal.ttf
    https://cdn.jsdelivr.net/fontsource/fonts/<font-name>@latest/latin-700-normal.ttf

The Liberation fonts (Serif / Sans / Mono) are not in fontsource. They
are extracted from the Ubuntu `fonts-liberation` .deb package (the only
reliably-redistributable pre-built .ttf source) and placed directly in
the `fonts/` directory. The `download_fonts.py` script downloads the
.deb and extracts them if not present.

Notes on metric-compatibility for proprietary fonts:

  Times New Roman -> Tinos        (Tinos is the Apache-2.0 clone)
  Arial           -> Arimo        (Arimo is the Apache-2.0 clone)
  Georgia         -> Gelasio      (close visual match, OFL)
  Palatino        -> Domine       (close visual match, OFL)
  Courier New     -> Cousine      (Cousine is the Apache-2.0 clone)
  Tahoma          -> (removed from list — no good open clone)
  Verdana         -> DejaVu Sans  (close visual match)
  Trebuchet MS    -> Fira Sans    (close visual match)
  Impact          -> Anton        (close visual match, OFL)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Project root is the parent of the `src/` directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
FONTS_DIR: Path = PROJECT_ROOT / "fonts"
TEXT_DIR: Path = PROJECT_ROOT / "text_corpus"
DATASET_DIR: Path = PROJECT_ROOT / "dataset_realdocs"
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"

# jsDelivr CDN for fontsource (a reliable mirror of Google Fonts).
FONTSOURCE_CDN = "https://cdn.jsdelivr.net/fontsource/fonts"


@dataclass(frozen=True)
class FontSpec:
    """A target font and the .ttf files that should back it."""
    name: str
    files: tuple[str, ...]
    category: str  # "serif" | "sans" | "mono" | "display"
    urls: tuple[str, ...] = field(default_factory=tuple)
    license: str = ""
    source: str = "fontsource"  # or "local" / "dejavu"

    @property
    def paths(self) -> list[Path]:
        return [FONTS_DIR / f for f in self.files]


def _fs(name: str, weight: int = 400) -> str:
    """Build a fontsource CDN URL for a single weight."""
    return f"{FONTSOURCE_CDN}/{name}@latest/latin-{weight}-normal.ttf"


# ---- Font matrix ----------------------------------------------------------
# Order is preserved so train/inference class indices stay stable.
# Each entry: class_name, on-disk filenames, category, urls, license.
LEGAL_AND_COMMON_FONTS: list[FontSpec] = [
    # --- Serif (legal / book standard) ---
    FontSpec(
        "Times_New_Roman",
        ("Tinos-Regular.ttf", "Tinos-Bold.ttf"),
        "serif",
        urls=(_fs("tinos", 400), _fs("tinos", 700)),
        license="Apache 2.0",
    ),
    FontSpec(
        "Liberation_Serif",
        ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"),
        "serif",
        # Liberation fonts are extracted from the Ubuntu .deb locally.
        # download_fonts.py handles the .deb download + extraction.
        urls=(),  # No remote URL; download_fonts.py will extract from .deb
        license="SIL Open Font License 1.1 + GPL exception",
        source="local",
    ),
    FontSpec(
        "EB_Garamond",
        ("EBGaramond-Regular.ttf", "EBGaramond-Bold.ttf"),
        "serif",
        urls=(_fs("eb-garamond", 400), _fs("eb-garamond", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Crimson_Text",
        ("CrimsonText-Regular.ttf", "CrimsonText-Bold.ttf"),
        "serif",
        urls=(_fs("crimson-text", 400), _fs("crimson-text", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Cormorant_Garamond",
        ("CormorantGaramond-Regular.ttf", "CormorantGaramond-Bold.ttf"),
        "serif",
        urls=(_fs("cormorant-garamond", 400), _fs("cormorant-garamond", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Lora",
        ("Lora-Regular.ttf", "Lora-Bold.ttf"),
        "serif",
        urls=(_fs("lora", 400), _fs("lora", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Merriweather",
        ("Merriweather-Regular.ttf", "Merriweather-Bold.ttf"),
        "serif",
        urls=(_fs("merriweather", 400), _fs("merriweather", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "PT_Serif",
        ("PT_Serif-Web-Regular.ttf", "PT_Serif-Web-Bold.ttf"),
        "serif",
        urls=(_fs("pt-serif", 400), _fs("pt-serif", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Playfair_Display",
        ("PlayfairDisplay-Regular.ttf", "PlayfairDisplay-Bold.ttf"),
        "serif",
        urls=(_fs("playfair-display", 400), _fs("playfair-display", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Georgia",
        ("Gelasio-Regular.ttf", "Gelasio-Bold.ttf"),
        "serif",
        urls=(_fs("gelasio", 400), _fs("gelasio", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Palatino",
        ("Domine-Regular.ttf", "Domine-Bold.ttf"),
        "serif",
        urls=(_fs("domine", 400), _fs("domine", 700)),
        license="OFL 1.1",
    ),

    # --- Sans (forms / modern documents) ---
    FontSpec(
        "Arial",
        ("Arimo-Regular.ttf", "Arimo-Bold.ttf"),
        "sans",
        urls=(_fs("arimo", 400), _fs("arimo", 700)),
        license="Apache 2.0",
    ),
    FontSpec(
        "Liberation_Sans",
        ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
        "sans",
        urls=(),  # extracted from .deb
        license="SIL Open Font License 1.1 + GPL exception",
        source="local",
    ),
    FontSpec(
        "Carlito",
        ("Carlito-Regular.ttf", "Carlito-Bold.ttf"),
        "sans",
        urls=(_fs("carlito", 400), _fs("carlito", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Open_Sans",
        ("OpenSans-Regular.ttf", "OpenSans-Bold.ttf"),
        "sans",
        urls=(_fs("open-sans", 400), _fs("open-sans", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Roboto",
        ("Roboto-Regular.ttf", "Roboto-Bold.ttf"),
        "sans",
        urls=(_fs("roboto", 400), _fs("roboto", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Lato",
        ("Lato-Regular.ttf", "Lato-Bold.ttf"),
        "sans",
        urls=(_fs("lato", 400), _fs("lato", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Source_Sans_3",
        ("SourceSans3-Regular.ttf", "SourceSans3-Bold.ttf"),
        "sans",
        urls=(_fs("source-sans-3", 400), _fs("source-sans-3", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "PT_Sans",
        ("PTSans-Regular.ttf", "PTSans-Bold.ttf"),
        "sans",
        urls=(_fs("pt-sans", 400), _fs("pt-sans", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "Verdana",
        ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
        "sans",
        # DejaVu is downloaded separately because fontsource doesn't host
        # the full "Verdana clone" with a non-400/700 weight pair in the
        # standard location. The download_fonts.py script pulls these
        # from the dejavu-fonts/dejavu-fonts GitHub repo.
        urls=(),  # handled by download_fonts.py
        license="DejaVu License (BSD-like)",
        source="dejavu",
    ),
    FontSpec(
        "Trebuchet_MS",
        ("FiraSans-Regular.ttf", "FiraSans-Bold.ttf"),
        "sans",
        urls=(_fs("fira-sans", 400), _fs("fira-sans", 700)),
        license="OFL 1.1",
    ),

    # --- Monospace (code / tabular forms) ---
    FontSpec(
        "Courier_New",
        ("Cousine-Regular.ttf", "Cousine-Bold.ttf"),
        "mono",
        urls=(_fs("cousine", 400), _fs("cousine", 700)),
        license="Apache 2.0",
    ),
    FontSpec(
        "Liberation_Mono",
        ("LiberationMono-Regular.ttf", "LiberationMono-Bold.ttf"),
        "mono",
        urls=(),  # extracted from .deb
        license="SIL Open Font License 1.1 + GPL exception",
        source="local",
    ),
    FontSpec(
        "Source_Code_Pro",
        ("SourceCodePro-Regular.ttf", "SourceCodePro-Bold.ttf"),
        "mono",
        urls=(_fs("source-code-pro", 400), _fs("source-code-pro", 700)),
        license="OFL 1.1",
    ),
    FontSpec(
        "DejaVu_Sans_Mono",
        ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"),
        "mono",
        urls=(),  # handled by download_fonts.py
        license="DejaVu License (BSD-like)",
        source="dejavu",
    ),

    # --- Display ---
    FontSpec(
        "Impact",
        ("Anton-Regular.ttf",),
        "display",
        urls=(_fs("anton", 400),),
        license="OFL 1.1",
    ),
]


def all_class_names() -> list[str]:
    """Class list in the order the trainer / inference script should use."""
    return [f.name for f in LEGAL_AND_COMMON_FONTS]
