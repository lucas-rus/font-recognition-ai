"""Download public-domain English text into `text_corpus/`.

To avoid HuggingFace rate limits and slow streams, we use a small set
of well-known direct URLs:

  prose.txt - ~10 Project Gutenberg classics concatenated
  legal.txt - US Constitution, Declaration of Independence, plus a
              small built-in snippet of realistic legal language
  forms.txt - Built-in sample of realistic receipt / form lines

If you need more text later, the file is plain text and you can
`cat additional_books.txt >> text_corpus/prose.txt` to grow it.

Usage:
    python -m src.download_text             # default: ~20 MB prose
    python -m src.download_text --max-mb 5   # smaller test
    python -m src.download_text --only prose
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

from .font_config import TEXT_DIR

REQUEST_TIMEOUT = 30
CHUNK = 64 * 1024

# Project Gutenberg classics — all US public domain, no auth.
PROSE_URLS: list[str] = [
    "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",  # Pride and Prejudice
    "https://www.gutenberg.org/cache/epub/11/pg11.txt",       # Alice in Wonderland
    "https://www.gutenberg.org/cache/epub/84/pg84.txt",       # Frankenstein
    "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",  # Moby Dick
    "https://www.gutenberg.org/cache/epub/98/pg98.txt",       # Tale of Two Cities
    "https://www.gutenberg.org/cache/epub/74/pg74.txt",       # Tom Sawyer
    "https://www.gutenberg.org/cache/epub/345/pg345.txt",     # Dracula
    "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",   # Sherlock Holmes
    "https://www.gutenberg.org/cache/epub/1232/pg1232.txt",   # The Prince
    "https://www.gutenberg.org/cache/epub/5200/pg5200.txt",   # Metamorphosis
    "https://www.gutenberg.org/cache/epub/43/pg43.txt",       # Jekyll and Hyde
    "https://www.gutenberg.org/cache/epub/158/pg158.txt",     # Emma
    "https://www.gutenberg.org/cache/epub/161/pg161.txt",     # Sense and Sensibility
    "https://www.gutenberg.org/cache/epub/1400/pg1400.txt",   # Great Expectations
    "https://www.gutenberg.org/cache/epub/766/pg766.txt",     # David Copperfield
    "https://www.gutenberg.org/cache/epub/1023/pg1023.txt",   # Bleak House
    "https://www.gutenberg.org/cache/epub/580/pg580.txt",     # The Pickwick Papers
    "https://www.gutenberg.org/cache/epub/730/pg730.txt",     # Oliver Twist
    "https://www.gutenberg.org/cache/epub/244/pg244.txt",     # A Study in Scarlet
    "https://www.gutenberg.org/cache/epub/2097/pg2097.txt",   # The Hound of the Baskervilles
]

# Public-domain US legal texts.
LEGAL_URLS: list[str] = [
    "https://www.gutenberg.org/cache/epub/100/pg100.txt",     # US Constitution
    "https://www.gutenberg.org/cache/epub/2000/pg2000.txt",   # Declaration of Independence
    "https://www.gutenberg.org/cache/epub/5/pg5.txt",         # Bill of Rights
    "https://www.gutenberg.org/cache/epub/2/pg2.txt",         # Magna Carta
    "https://www.gutenberg.org/cache/epub/10/pg10.txt",       # Biblical (public domain)
]

# Realistic form / receipt lines. Used as a self-contained sample since
# real receipt datasets are OCR-derived and need a separate download.
FALLBACK_FORMS_TEXT = """\
TOTAL                   $42.99
SUBTOTAL                $39.99
TAX                      $3.00
CASH TENDERED           $50.00
CHANGE                   $7.01
DATE      2024-03-15  TIME  14:32
ITEM     QTY   PRICE
Coffee    2    5.99
Sandwich  1    8.99
Cake      1    4.99
Coke      1    2.99

Name: John Smith
Address: 123 Main St
City: Anytown
State: CA  ZIP: 90210
Phone: (555) 123-4567
Email: john@example.com

Invoice #: INV-2024-0042
Due Date: 2024-04-15
Amount Due: $1,250.00
Status: PAID

Item Description     Amount
---- -----------     -----
1   Consulting      500.00
2   Development     600.00
3   Testing         150.00

Application for Employment
Position Applied For: _____
Date: _____
Last Name: _____ First Name: _____ MI: ___
Address: _____________________________________
Phone: (___) ___-____
Email: ________________________
Available Start Date: _____

EDUCATION
High School: _____________________ Year: _____
College:    _____________________ Year: _____

EMPLOYMENT HISTORY
Employer: _____________________ Position: _____
From: _____ To: _____ Reason for Leaving: _____

SKILLS
_________________________________________________

REFERENCES
Name: _____________________ Phone: _____________

LEASE AGREEMENT
This Lease is made this _____ day of _____, 20___, by and between
the Landlord and the Tenant, for the premises located at
____________________________________________________________.
The term of this lease shall be _____ months, beginning on
_______________ and ending on _______________.
Monthly rent shall be $__________, due on the first day of each month.
A security deposit of $__________ shall be paid prior to occupancy.
The Tenant shall not sublet the premises without prior written consent.

Section 1. GOVERNING LAW
This Agreement shall be governed by and construed in accordance with
the laws of the State of ___________, without regard to its conflict
of law provisions.

Section 2. ENTIRE AGREEMENT
This Agreement constitutes the entire agreement between the parties
with respect to the subject matter hereof and supersedes all prior
or contemporaneous agreements, whether written or oral.

Section 3. AMENDMENT
This Agreement may be amended only by a written instrument executed
by both parties.

Section 4. SEVERABILITY
If any provision of this Agreement is held to be invalid or
unenforceable, the remaining provisions shall continue in full force
and effect.

IN WITNESS WHEREOF, the parties have executed this Agreement as of
the date first written above.

LANDLORD: _________________________  Date: __________
TENANT:   _________________________  Date: __________
"""


def _fetch_url_text(url: str, timeout: int = REQUEST_TIMEOUT) -> str:
    r = requests.get(url, timeout=timeout, stream=True)
    r.raise_for_status()
    chunks = []
    for chunk in r.iter_content(CHUNK):
        if chunk:
            chunks.append(chunk.decode("utf-8", errors="ignore"))
    return "".join(chunks)


def _download_set(name: str, urls: list[str], max_chars: int,
                 out_path: Path) -> int:
    """Download URLs into `out_path` until `max_chars` reached. Returns bytes."""
    bytes_written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for url in urls:
            if bytes_written >= max_chars:
                break
            try:
                t0 = time.time()
                text = _fetch_url_text(url)
                text = " ".join(text.split())
                # Truncate the long Gutenberg legal header/footer.
                start = text.find("*** START")
                if start > 0 and "***" in text[start + 20:]:
                    end = text.find("*** END", start)
                    if end > start:
                        text = text[start:end]
                f.write(text)
                f.write("\n\n")
                bytes_written += len(text) + 2
                elapsed = time.time() - t0
                print(f"  [{name}] {url.split('/')[-1]:20s} "
                      f"{len(text)/1024:7.1f} KB in {elapsed:.1f}s  "
                      f"(total {bytes_written/1e6:.1f} MB)", flush=True)
            except Exception as e:
                print(f"  [{name}] {url}: ERROR {e}", file=sys.stderr)
    return bytes_written


def _write_forms(out_path: Path) -> int:
    out_path.write_text(FALLBACK_FORMS_TEXT, encoding="utf-8")
    return len(FALLBACK_FORMS_TEXT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-mb", type=int, default=20,
                        help="Maximum MB to download per category (default 20).")
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated categories (prose, legal, forms).")
    args = parser.parse_args()

    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    max_chars = args.max_mb * 1024 * 1024
    selected = ["prose", "legal", "forms"]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        selected = [c for c in selected if c in wanted]
        if not selected:
            print(f"No matching categories for --only={args.only!r}", file=sys.stderr)
            sys.exit(1)

    print(f"Writing text corpora into {TEXT_DIR} "
          f"(max {args.max_mb} MB per file)\n")
    for cat in selected:
        out = TEXT_DIR / f"{cat}.txt"
        print(f"[{cat}] -> {out}")
        if cat == "prose":
            n = _download_set("prose", PROSE_URLS, max_chars, out)
        elif cat == "legal":
            n = _download_set("legal", LEGAL_URLS, max_chars, out)
        else:  # forms
            n = _write_forms(out)
        print(f"  total: {n/1e6:.2f} MB\n")

    print()
    for cat in selected:
        p = TEXT_DIR / f"{cat}.txt"
        if p.exists():
            size = p.stat().st_size
            print(f"  {p.name:<12}  {size/1e6:7.2f} MB  "
                  f"({size/1024:7.1f} KB)")
        else:
            print(f"  {cat}.txt    (empty)")


if __name__ == "__main__":
    main()
