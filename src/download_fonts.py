"""Download .ttf files for the fonts listed in `font_config.py`.

This script handles three kinds of sources:

  1. fontsource CDN  (most Google Fonts)
       https://cdn.jsdelivr.net/fontsource/fonts/<name>@latest/latin-<w>-normal.ttf

  2. Liberation .deb  (Liberation Serif / Sans / Mono)
       Extracts from the Ubuntu `fonts-liberation` .deb package which is
       the only reliably-redistributable pre-built .ttf source. We pull
       the .deb, unpack it, and copy Liberation*.ttf into `fonts/`.

  3. DejaVu GitHub   (DejaVu Sans / Mono — used for Verdana + mono)
       Pulled from the dejavu-fonts GitHub repo.

Re-running is safe: existing files are skipped; missing files are
re-fetched.

Usage:
    python -m src.download_fonts              # everything
    python -m src.download_fonts --only Liberation_Serif
    python -m src.download_fonts --limit 3    # test
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable

import requests

from .font_config import FONTS_DIR, LEGAL_AND_COMMON_FONTS, FontSpec

CHUNK_SIZE = 64 * 1024
REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0

LIBERATION_DEB_URL = (
    "https://launchpad.net/ubuntu/+archive/primary/+files/"
    "fonts-liberation_1.07.4-11_all.deb"
)
DEJAVU_DEB_URL = (
    "https://launchpad.net/ubuntu/+archive/primary/+files/"
    "fonts-dejavu-core_2.37-8_all.deb"
)
DEJAVU_MONO_DEB_URL = (
    "https://launchpad.net/ubuntu/+archive/primary/+files/"
    "fonts-dejavu-mono_2.37-8_all.deb"
)
DEJAVU_RAW = "https://github.com/dejavu-fonts/dejavu-fonts/raw/master"


# ---- Generic downloader ---------------------------------------------------
def _fetch_one(url: str, dest: Path) -> bool:
    """Stream `url` to `dest` with retries. Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True

    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)
            return True
        except Exception as e:
            last_err = e
            if dest.exists():
                dest.unlink(missing_ok=True)
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF ** attempt
                print(f"  retry {attempt}/{MAX_RETRIES-1} after {wait:.1f}s ({e})")
                time.sleep(wait)
    print(f"  FAILED: {url}  ->  {last_err}")
    return False


# ---- Liberation special handler -------------------------------------------
def _ensure_liberation() -> bool:
    """Extract Liberation*.ttf from the Ubuntu .deb into FONTS_DIR."""
    targets = [
        "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf",
        "LiberationSans-Regular.ttf",  "LiberationSans-Bold.ttf",
        "LiberationMono-Regular.ttf",  "LiberationMono-Bold.ttf",
    ]
    if all((FONTS_DIR / t).exists() and (FONTS_DIR / t).stat().st_size > 0
           for t in targets):
        print("  [liberation] all 6 files already present")
        return True

    print(f"  downloading {LIBERATION_DEB_URL}")
    tmp_deb = Path("/tmp/fonts-liberation.deb")
    r = requests.get(LIBERATION_DEB_URL, stream=True, timeout=60)
    r.raise_for_status()
    with open(tmp_deb, "wb") as f:
        for chunk in r.iter_content(CHUNK_SIZE):
            f.write(chunk)
    print(f"  saved {tmp_deb.stat().st_size // 1024} KB")

    # .deb is an `ar` archive containing data.tar.xz
    extract_dir = Path("/tmp/liberation_unpack")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)
    subprocess.run(["ar", "x", str(tmp_deb)], cwd=extract_dir, check=True,
                   capture_output=True)

    # Newer .debs use data.tar.zst; older ones use data.tar.xz
    data_tar = None
    for candidate in ("data.tar.zst", "data.tar.xz", "data.tar.gz"):
        if (extract_dir / candidate).exists():
            data_tar = extract_dir / candidate
            break
    if data_tar is None:
        print("  ERROR: no data.tar.{zst,xz,gz} found in .deb")
        return False
    print(f"  using {data_tar.name}")
    out_dir = Path("/tmp/liberation_ttf")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    if data_tar.suffix == ".zst":
        subprocess.run(["tar", "--zstd", "-xf", str(data_tar)],
                       cwd=out_dir, check=True, capture_output=True)
    else:
        with tarfile.open(data_tar, "r:*") as tar:
            tar.extractall(out_dir)

    # Copy the 6 files we need into FONTS_DIR
    for name in targets:
        src = out_dir / "usr" / "share" / "fonts" / "truetype" / "liberation" / name
        if not src.exists():
            print(f"  ERROR: {src} not found in .deb")
            return False
        shutil.copy2(src, FONTS_DIR / name)
        print(f"  extracted {name}")
    return True


# ---- DejaVu special handler -----------------------------------------------
def _extract_deb(deb_url: str, out_dir: Path) -> bool:
    """Download a .deb from `deb_url` and extract its data.tar into `out_dir`."""
    print(f"  downloading {deb_url}")
    tmp_deb = Path("/tmp/fonts-dejavu.deb")
    r = requests.get(deb_url, stream=True, timeout=60)
    r.raise_for_status()
    with open(tmp_deb, "wb") as f:
        for chunk in r.iter_content(CHUNK_SIZE):
            f.write(chunk)
    print(f"  saved {tmp_deb.stat().st_size // 1024} KB")

    extract_dir = Path("/tmp/dejavu_unpack")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)
    subprocess.run(["ar", "x", str(tmp_deb)], cwd=extract_dir, check=True,
                   capture_output=True)

    data_tar = None
    for candidate in ("data.tar.zst", "data.tar.xz", "data.tar.gz"):
        if (extract_dir / candidate).exists():
            data_tar = extract_dir / candidate
            break
    if data_tar is None:
        print("  ERROR: no data.tar.{zst,xz,gz} found in .deb")
        return False
    print(f"  using {data_tar.name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    if data_tar.suffix == ".zst":
        subprocess.run(["tar", "--zstd", "-xf", str(data_tar)],
                       cwd=out_dir, check=True, capture_output=True)
    else:
        with tarfile.open(data_tar, "r:*") as tar:
            tar.extractall(out_dir)
    return True


def _ensure_dejavu() -> bool:
    """Extract DejaVuSans + DejaVuSansMono from Ubuntu .debs into FONTS_DIR."""
    sans_targets = ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf"]
    mono_targets = ["DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"]
    all_targets = sans_targets + mono_targets
    if all((FONTS_DIR / t).exists() and (FONTS_DIR / t).stat().st_size > 0
           for t in all_targets):
        print("  [dejavu] all 4 files already present")
        return True

    # Sans lives in fonts-dejavu-core; Mono lives in fonts-dejavu-mono.
    out_dir = Path("/tmp/dejavu_ttf")
    sans_ok = all((FONTS_DIR / t).exists() and (FONTS_DIR / t).stat().st_size > 0
                  for t in sans_targets)
    if not sans_ok and not _extract_deb(DEJAVU_DEB_URL, out_dir):
        return False
    for name in sans_targets:
        matches = list(out_dir.rglob(name))
        if matches:
            shutil.copy2(matches[0], FONTS_DIR / name)
            print(f"  extracted {name}")

    mono_ok = all((FONTS_DIR / t).exists() and (FONTS_DIR / t).stat().st_size > 0
                  for t in mono_targets)
    if not mono_ok and not _extract_deb(DEJAVU_MONO_DEB_URL, out_dir):
        return False
    for name in mono_targets:
        matches = list(out_dir.rglob(name))
        if matches:
            shutil.copy2(matches[0], FONTS_DIR / name)
            print(f"  extracted {name}")
        else:
            print(f"  ERROR: {name} not found in mono .deb")
            return False
    return True

    # Search recursively for the DejaVu TTF files
    ok = True
    for name in targets:
        matches = list(out_dir.rglob(name))
        if not matches:
            print(f"  ERROR: {name} not found in .deb")
            ok = False
            continue
        src = matches[0]
        shutil.copy2(src, FONTS_DIR / name)
        print(f"  extracted {name} from {src.relative_to(out_dir)}")
    return ok


# ---- Per-spec dispatcher --------------------------------------------------
def _download_spec(spec: FontSpec) -> bool:
    print(f"[{spec.name}]  ({spec.category}, {spec.license})")
    if spec.source == "local":
        return _ensure_liberation()
    if spec.source == "dejavu":
        return _ensure_dejavu()
    if not spec.urls:
        print("  no URLs configured; skipping")
        return False
    ok = True
    for url, fname in zip(spec.urls, spec.files):
        dest = FONTS_DIR / fname
        prefix = "  exists" if dest.exists() and dest.stat().st_size > 0 else "  fetch "
        print(f"{prefix} {fname}  <-  {url.split('@latest')[0].split('//')[1][:40]}...")
        if not _fetch_one(url, dest):
            ok = False
    return ok


def _print_status_table() -> None:
    print()
    print(f"{'Font':<22} {'Category':<8} {'Files':>5}  Status")
    print("-" * 60)
    for spec in LEGAL_AND_COMMON_FONTS:
        present = sum(
            1 for f in spec.files
            if (FONTS_DIR / f).exists() and (FONTS_DIR / f).stat().st_size > 0
        )
        total = len(spec.files)
        status = "OK" if present == total else f"MISSING {total - present}/{total}"
        print(f"{spec.name:<22} {spec.category:<8} {present:>3}/{total:<3}  {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated class names to fetch (default: all).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Only fetch the first N fonts (0 = no limit).")
    args = parser.parse_args()

    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    selected: list[FontSpec] = list(LEGAL_AND_COMMON_FONTS)

    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        selected = [s for s in selected if s.name in wanted]
        if not selected:
            print(f"No matching fonts for --only={args.only!r}", file=sys.stderr)
            sys.exit(1)
    if args.limit:
        selected = selected[: args.limit]

    print(f"Downloading {len(selected)} font(s) into {FONTS_DIR} ...\n")
    failures = 0
    for spec in selected:
        if not _download_spec(spec):
            failures += 1
        print()

    _print_status_table()
    if failures:
        print(f"\n{failures} font(s) had at least one failed file. Re-run to retry.")
        sys.exit(2)


if __name__ == "__main__":
    main()
