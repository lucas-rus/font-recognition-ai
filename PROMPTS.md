# PROMPTS.md

Prompts to use with Google Deep Research (or any research agent) to find
public dataset sources for this project. Copy the section you need, run
it through your preferred research tool, and bring back the URLs.

---

## Background

We're building a **print font classifier** for an AI class. The model
takes an image of text (from a screenshot, book scan, or legal PDF) and
predicts which font family was used. The legacy version classifies 7
fonts on synthetic images; we're upgrading to ~25–30 fonts trained on
**real-document-style** data.

We need **two kinds of public data**:

1. **Fonts (`.ttf` / `.otf` files)** — 25–30 print fonts commonly found
   in books and legal documents. Must be open-license (OFL, Apache 2.0,
   MIT, public domain). We especially want:
   - Serif: Times New Roman, Liberation Serif, EB Garamond, Crimson
     Text, Cormorant Garamond, Lora, Merriweather, PT Serif, Playfair
     Display, Georgia, Palatino
   - Sans: Arial, Liberation Sans, Carlito (Calibri clone), Open Sans,
     Roboto, Lato, Source Sans 3, PT Sans, Tahoma, Verdana, Trebuchet MS
   - Mono: Courier New, Liberation Mono, Source Code Pro, DejaVu Sans Mono
   - Display: Impact

2. **Text content (plain `.txt` files)** — large volumes of real
   print-style English text to render with the fonts above. We want a
   mix of:
   - **General English** (novels, essays, journalism) — for "book page"
     layout
   - **Legal text** (court opinions, statutes, contracts) — for "legal
     document" layout
   - **Forms / receipts / structured text** — for "form" layout
   - All must be **public domain or Creative Commons** so the project
     stays reproducible

---

## Prompt 1: Find font sources

> I'm building a font-recognition ML project. I need URLs I can
> programmatically download from (Python) to get **25–30 open-license
> print fonts** as `.ttf` or `.otf` files.
>
> Specifically I need these fonts (or close open-source equivalents):
>
> Serif: Times New Roman, Liberation Serif, EB Garamond, Crimson Text,
> Cormorant Garamond, Lora, Merriweather, PT Serif, Playfair Display,
> Georgia, Palatino
>
> Sans: Arial, Liberation Sans, Carlito (Calibri metric clone), Open
> Sans, Roboto, Lato, Source Sans 3, PT Sans, Tahoma, Verdana, Trebuchet
> MS
>
> Mono: Courier New, Liberation Mono, Source Code Pro, DejaVu Sans Mono
>
> Display: Impact
>
> For each font, please find:
> 1. A direct download URL (single .ttf/.otf file, GitHub raw link, or
>    .zip/.tar.gz) — prefer stable mirrors over CDN links
> 2. The license (OFL, Apache 2.0, MIT, public domain, etc.) with a link
>    to the license file
> 3. A note on whether the .ttf contains the **Bold** variant — if not,
>    tell me the separate URL for the bold .ttf
>
> Prefer these sources, in this order:
> - Google Fonts GitHub repo (https://github.com/google/fonts)
> - The League of Moveable Type (https://www.theleagueofmoveabletype.com/)
> - Font Squirrel (https://www.fontsquirrel.com/) — only OFL/Apache fonts
> - Liberation Fonts (https://github.com/liberationfonts/liberation-fonts)
> - The Carlito project (https://fonts.googleapis.com/css?family=Carlito)
> - DejaVu fonts (https://dejavu-fonts.github.io/)
>
> For each URL, also note the **expected HTTP method** (GET a single
> file, clone a repo, etc.) and any subdirectory paths inside a repo
> (e.g. `ofl/ebgaramond/`).
>
> Return a markdown table with columns: `Font Name | Regular URL |
> Bold URL | License | Source` so I can paste it into a Python config.

---

## Prompt 2: Find text corpus sources

> I'm building a font-recognition ML project that renders text with
> different fonts to generate training images. I need **large volumes
> of public-domain or Creative-Commons English text** in three
> categories:
>
> **A. General print English** (for "book page" rendering):
>   - 5+ million words of novels, essays, journalism
>   - Mixed punctuation, paragraph breaks, dialogue
>   - Examples: Project Gutenberg, Standard Ebooks, Wikipedia article
>     dumps
>
> **B. Legal text** (for "legal document" rendering):
>   - Real US/UK court opinions, statutes, contracts
>   - Numbered paragraphs, section headers (e.g. "§ 1983", "Article I")
>   - Examples: CourtListener / RECAP, Justia, govinfo.gov, FindLaw
>
> **C. Forms / receipts / structured text** (for "form" rendering):
>   - Real or template-based forms, invoices, receipts
>   - Mixed sizes, label/value patterns, tabular data
>   - Examples: RVL-CDIP forms subset, FUNSD, NIST forms
>
> For each source, please tell me:
> 1. The **direct download URL** (e.g. a .zip / .tar.gz / HF dataset
>    ID / API endpoint) — give me a URL I can `wget`, `curl`, or load
>    with `datasets.load_dataset()`
> 2. The **license** (public domain, CC-BY, CC0, etc.) with a link
> 3. The **approximate size** (number of documents / words / MB)
> 4. The **format** on disk (plain .txt, JSON, PDF, HTML) and whether
>    text extraction is required
> 5. Any **rate limits or registration** requirements
>
> Hard constraints:
> - Must be legal to redistribute / use commercially
> - Must be plain text after extraction (we render with PIL, no PDF
>   parsing)
> - Single download or small number of large downloads (we don't want
>   to scrape 70k files)
> - Prefer stable, well-known mirrors (archive.org, official repos,
>   HuggingFace) over torrent links
>
> Return a markdown table: `Category | Source Name | Download URL |
> License | Size | Format`.

---

## Prompt 3: (Optional) Find pre-built font-classification datasets

> Is there a public dataset that already contains **labeled images of
> text rendered in different print fonts** (not handwriting, not OCR
> output)? I want to train a CNN to recognize the font from an image
> of a text snippet.
>
> Ideally the dataset would be:
> - 100k+ images
> - 20+ font classes
> - Print fonts only (no handwriting, no scene text)
> - Open license
>
> If no such dataset exists, confirm that and recommend a closest
> alternative (e.g. a font-attribute dataset I could repurpose, or a
> document-classification dataset where the document type implies a
> font).
