# Codeforces problems with statement, tutorial and rating (offline)

Built 2026-12-01. Nothing here needs a Codeforces request to be read.

One file holds everything: 10,259 problems, of which 6,193 have rating, statement and tutorial (`labeled`).

## Folder layout
```
README.md
data/
  problems.parquet         the dataset, one problem per row
  problems.jsonl.gz        the same rows as gzipped JSON lines
  rated_without_text.csv   1,147 problems rated in the Codeforces API but absent from the dataset
parsed/
  saved_pages.jsonl        the 235 problems parsed from hand-saved pages (already merged into data/)
sample_contests.csv        the 32 contests of 2025-2026 that were saved by hand
sample_contests.html       the same list as a page with links
build.py                   raw/ + parsed/ -> data/
parse_saved.py             saved_pages/ -> parsed/saved_pages.jsonl
raw/                       not shipped: source parquet files (2.7 GB) and API snapshots
saved_pages/               not shipped: the saved Codeforces HTML pages (statements and tutorials)
```

## Sources
Each row says where it comes from in the column `source`.

| `source` | rows | what |
|---|---|---|
| `open-r1` | 10,024 | Hugging Face dataset `open-r1/codeforces` (config `default`, train+test, licence CC BY 4.0). Ends with contest 2067, January 2025. |
| `saved-pages` | 235 | 32 contests from February 2025 to 2026, saved by hand from a browser with the solution rolls opened. Chosen at regular intervals per year: 8 Div. 2, 3 Div. 3, 3 Educational, 2 Div. 1 + Div. 2. |

`rating` and `tags` come from the Codeforces API method `problemset.problems`, downloaded 2026-12-01. For the 222 problems the API no longer lists, the value of the source dataset is used.

## Columns
| column | meaning |
|---|---|
| `id`, `contest_id`, `index`, `url` | problem identity, e.g. `1731/C` |
| `aliases` | ids of the same problem in a parallel round (Div. 1 / Div. 2) |
| `title`, `contest_name`, `contest_type`, `contest_date`, `year` | contest data |
| `rating` | Codeforces rating, null if unrated |
| `tags` | Codeforces tags |
| `time_limit_s`, `memory_limit_mb`, `input_mode` | limits |
| `statement`, `input_format`, `output_format`, `interaction_format`, `note`, `examples` | statement parts; formulas are LaTeX between `$$$` |
| `editorial`, `editorial_chars` | tutorial text for this problem, empty if none |
| `editorial_points_elsewhere` | the tutorial only refers to another problem's tutorial |
| `has_cyrillic` | statement or tutorial contains Russian text |
| `labeled` | has rating, statement and tutorial |
| `source` | `open-r1` or `saved-pages`, see above |

## Reading
```python
import pandas as pd
df = pd.read_parquet("data/problems.parquet")
train = df[df.labeled & ~df.editorial_points_elsewhere]   # 6,190 rows
```

## Notes on the `saved-pages` rows
- Tutorials keep hints and solution text, with roll titles as `[Hint 1]`, `[Solution]`. Code rolls and rating polls are removed.
- Easy/hard versions that share one tutorial in the editorial carry the same text in both rows (2182 F1/F2, 2233 E1/E2, 2228 C1/C2, 2228 E1/E2).
- In contests 2156 and 2261 the heading line of the tutorial has the problem name in Russian; the body is English.

## Rebuilding
```
python3 parse_saved.py saved_pages raw/problemset.problems.2026-12-01.json raw/contest.list.2026-12-01.json parsed/saved_pages.jsonl
python3 build.py raw/problemset.problems.2026-12-01.json
```
