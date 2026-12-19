# Format Standards for the Ringkasan Disertasi

These standards are taken from `Ringkasan-Disertasi_Endah.docx`, an earlier summary from the same doctoral program (PS Doktor TMI, ITB). They were read directly from its `styles.xml`, `numbering.xml`, section properties and footer. `Ringkasan-Disertasi_Toto-Suharto.docx` was built with Endah's file as its template, so every style below carries over unchanged.

Units: Word stores sizes in twips (1 cm = 567 twips) and font sizes in half-points (`w:sz="20"` = 10 pt).

## 1. Page setup

| Item | Value |
|---|---|
| Paper | **A5**, 14,8 × 21,0 cm (`8390 × 11906` twips, paper code 11) |
| Margins (portrait) | top 1,5 cm, left 1,5 cm, right 1,5 cm, **bottom 2,0 cm** |
| Header / footer distance | 1,27 cm |
| Gutter / mirror margins | none |
| Text width | 11,8 cm (portrait) |
| Landscape sections | used for wide figures only: 21,0 × 14,8 cm, margins top/right/bottom 1,5 cm, **left 2,0 cm**; text width 17,5 cm |
| Length | Endah: 30 pages, about 6.500 words. Target: under 30 pages |

## 2. Fonts and paragraph styles

The document default is a theme font at 12 pt, justified. Every style that holds text sets **Times New Roman** explicitly, and a few `Normal` paragraphs set it on the run. Any new paragraph must use one of the styles below, or it falls back to the theme font.

| Style (alias) | Used for | Font | Size | Weight | Alignment | Spacing |
|---|---|---|---|---|---|---|
| `No Spacing` (*Tubuh Paragraf*) | **all body text** | TNR | **10 pt** | regular | justified | single line, 10 pt after, no first-line indent |
| `Heading 1` (*Bab*) | main sections `1.`, `2.` … | TNR | 10 pt | bold | justified | 0 after; auto-numbered `%1.` |
| `Heading 2` (*Subbab*) | subsections `4.1` | TNR | 10 pt | bold | justified | 0 after; auto-numbered `%1.%2` |
| `Heading 3` (*Sub-Subbab*) | `4.1.1` | TNR | 10 pt | bold | justified | keep with next; `%1.%2.%3` |
| `List Paragraph` (*Daftar (Poin)*) | base of the headings | TNR | 10 pt | regular | justified | 12 pt after, indent 0,63 cm hanging |
| `Caption` | figure and table captions, source lines | TNR | **10 pt** | regular | **centered** | 10 pt after (0 when a source line follows) |
| `Judul` | title on page 3, "RINGKASAN DISERTASI" | TNR | **14 pt** | bold | centered | none |
| `Judul Cover` | title on page 2 | TNR | **20 pt** | bold | centered | none |
| `Judul Bab Non-Numbering` | Riwayat Hidup, Ucapan Terima Kasih | TNR | 10 pt | bold | justified | 0 after |

Headings use title case and have no trailing period. Foreign terms are in italics, inside headings too (*Fault Signature Maps*, *Remaining Useful Life*).

## 3. Front pages (three pages before the body)

**Page 1, cover** (own section, no page number)
- Title: 20 pt bold TNR, centered (`Judul` with a 20 pt run override)
- `RINGKASAN DISERTASI`: 14 pt bold, centered
- Name: 14 pt TNR. `NIM: …` and `(Program Studi Doktor Teknik dan Manajemen Industri)`: 12 pt TNR
- ITB logo: 2,5 cm wide, centered
- `Institut Teknologi Bandung` and month and year: 14 pt TNR, at the foot of the page

**Page 2, title page** (same section)
- Title: `Judul Cover`, 20 pt bold
- Statement: "Disertasi ini dipertahankan pada Sidang Doktor Sekolah Pascasarjana sebagai salah satu syarat untuk memperoleh gelar Doktor Institut Teknologi Bandung", 12 pt, centered
- Month and year, then name (14 pt), NIM and program (12 pt), then the logo
- Supervisor block at 14 pt: `Promotor`, `Ko-promotor 1`, `Ko-promotor 2`, aligned with tab stops and a colon
- `Institut Teknologi Bandung` and month and year, 14 pt

**Page 3, start of the body** (new section, page numbers start at 1)
- Title: `Judul`, 14 pt bold, centered
- Name and NIM: 10 pt TNR, centered
- Then `1. Latar Belakang` starts directly below

## 4. Body structure

| No. | Heading (Endah) | Content |
|---|---|---|
| 1 | Latar Belakang | context, the problem, data figures, research position |
| 2 | Tujuan dan Sasaran Penelitian | problem statement and a numbered list of objectives |
| 3 | Metode Penelitian | stages and the research framework |
| 4 | Hasil dan Pembahasan | Heading 2 and 3 subsections, figures and tables |
| 5 | Kesimpulan atau Kontribusi Ilmiah | conclusions grouped under Heading 2 |
| 6 | Tindak Lanjut | Rekomendasi (Kebijakan), Implikasi Teoritis, Saran Penelitian Selanjutnya |
| – | Riwayat Hidup | on a new page; borderless table |
| – | Ucapan Terima Kasih | opening sentence, then a numbered list |

There is no Daftar Pustaka. Citations stay inline as (Author, year).

## 5. Figures

- The image sits in its own centered paragraph. Widths in Endah range from 7 to 17,4 cm; anything wider than 11,8 cm goes in a landscape section.
- The caption goes **below** the figure: `Gambar  N. Judul Gambar` in `Caption` style, 10 pt, centered, numbered with a `SEQ Gambar_` field. Endah uses title case in captions.
- A source line follows when the figure is borrowed or processed, also in `Caption` style: `Sumber: BPS (2025), diolah penulis`.

## 6. Tables

- The caption goes **above** the table: `Tabel N. Judul Tabel` in `Caption` style, 10 pt, centered. An optional subtitle line in 10 pt (for example the observation period) can follow.
- Cell text: **TNR 8 pt**, black.
- Header row: bold, shaded `D9E2F3` (Accent 5, 20% tint), vertically centered, repeats on each page.
- Borders: single 0,5 pt lines on all sides and inside.
- Table centered; about 10,7 cm wide (6.091 twips), never wider than the 11,8 cm text width.
- Source line below the table: `Sumber: Hasil Estimasi` / `Hasil Simulasi`, in `No Spacing` style.
- **Riwayat Hidup exception:** no borders, `No Spacing` 10 pt, top-aligned, three columns of 3,24 / 0,5 / 7,89 cm (label, colon, content).

## 7. Lists and numbering

- Numbered lists use `No Spacing` style with numbering levels `1.` → `a.` → `i.`, and 0 pt after each item.
- Ucapan Terima Kasih list: indent 0,75 cm, hanging 0,75 cm.
- Each new list restarts at 1, which needs a new numbering instance in Word.

## 8. Footer and page numbers

- Cover section: empty footer.
- Body section: `PAGE` field, Arabic numerals, centered, TNR 10 pt, starting from 1 on page 3.

## 9. Decisions specific to Toto Suharto's summary

The summary follows every standard above, including:

- Figure captions as `Gambar  N. Judul` (two spaces, `SEQ Gambar_` field), title case, 10 pt centered.
- Table captions as `Tabel N. Judul` in title case, with the table's notes in a 10 pt subtitle line in parentheses below the caption, as in Endah's `(Tahun Observasi 2015-2030)`.
- Table source lines as `Sumber: Hasil Penelitian` in `No Spacing` 10 pt, left-aligned with a 0,5 cm first-line indent. Figure source lines use the `Caption` style: `Sumber: SKF Group (2017), digambar ulang`.

The places where it still differs from Endah's file, or where Endah's file gave no example:

- **Page 2 logo** at 80% (about 2,0 cm instead of 2,5 cm). At full size the last two lines of page 2 fall onto a new page, because the title and supervisor names are much longer than Endah's and the font sizes are kept.
- **Supervisor lines** use tab stops at 4,25 and 4,74 cm with a hanging indent, so wrapped names stay aligned after the colon.
- **No landscape sections**: every figure fits the 11,8 cm portrait text width.
- Length: 21 pages, 12 figures, 4 numbered tables.
