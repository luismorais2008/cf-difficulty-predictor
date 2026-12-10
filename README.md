# cf-difficulty-predictor

Estimates the Codeforces rating of a competitive programming problem from its statement and its solution, using a local language model.

## How it works

1. A local model (`gemma4:12b`, run with [Ollama](https://ollama.com)) reads the statement and the solution and gives three marks from 1 to 10:
   - **idea**: how hard it is to find the key observations;
   - **knowledge**: how advanced the required algorithms, data structures or mathematics are;
   - **implementation**: how long and error-prone the code is.
2. The marks are converted to a rating with a straight line fitted to Codeforces problems that have an official rating and that the same model has already marked (`scores_all.csv`, 6,190 problems from 2015 to 2026).

The model is not trained or fine-tuned here; the only fitted part is the straight line (four numbers).

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull gemma4:12b
```

`scores_all.csv` was produced with the `gemma4:12b` build whose ID starts with `6114515d63c1` (see `ollama list`). `predict.py` stops if your build has another ID, because the conversion may then not apply; `--any-version` overrides this.

## Usage

```
.venv/bin/python predict.py examples/give_and_receive.statement.txt examples/give_and_receive.solution.txt
```

```
marks: idea 6, knowledge 3, implementation 4
fit on problems from 2024 on   rating 1758   (n = 825, mean absolute error of the fit 284)
fit on all scored problems     rating 1896   (n = 6190, mean absolute error of the fit 257)
219 scored problems have exactly these marks; their ratings at 10/25/50/75/90%: [1300, 1500, 1700, 2000, 2100]
```

The solution file is a tutorial in words (what an editorial would say), not code. To convert marks without running the model:

```
.venv/bin/python predict.py --marks 6 3 4
```

The model takes under a second per problem on a GPU and about 20 seconds on a CPU. Set `OLLAMA_URL` if Ollama is not at `http://127.0.0.1:11434`.

## Limits

- **Error.** For a single problem the estimate is off by about 280 rating points on average (the mean absolute error of the fit, measured on the same problems the line was fitted to). Read 1758 as "somewhere between 1450 and 2050".
- **Wording.** The marks depend on how the solution is written. In one test, removing a single remark from the tutorial of the example moved the idea mark from 6 to 7 and the estimate from 1758 to 1861.
- **Only three integers.** There are at most 1,000 different outputs, and the lowest possible estimate is below 800, the lowest Codeforces rating.
- **Scale.** Codeforces ratings measure how contestants performed in a contest. For problems from other places the number is a comparison, not a measurement.
- **Seen problems.** The model may have seen older Codeforces problems and their ratings during its training, which is why one of the two fits uses only problems from 2024 on.

## Files

| File | What |
|---|---|
| `predict.py` | one problem: marks and rating estimate |
| `score_all.py` | marks every usable problem of the dataset; produced `scores_all.csv` |
| `scores_all.csv` | the marks of 6,190 problems (`id`, `idea`, `knowledge`, `implementation`) |
| `pilot.py`, `pilot2.py` | the two pilots that chose the prompt and the model, with their results in `pilot_scores.csv` and `pilot2_scores.csv` |
| `web.py` | the same as a small web page; see below |
| `examples/` | one statement and tutorial to try |
| `cf-difficulty-dataset/` | the problems: statement, tutorial, rating and tags; see its own README |

## Web page

```
.venv/bin/python web.py --port 8000
```

This serves a page at `http://127.0.0.1:8000` with two text boxes (statement, solution) that prints the same lines as `predict.py`. It listens on this computer only, marks one problem at a time and refuses texts over 8,000 and 12,000 characters.

To let other people use it, put a tunnel in front of the page, for example a Cloudflare quick tunnel:

```
cloudflared tunnel --url http://127.0.0.1:8000
```

`cloudflared` prints a public `https://....trycloudflare.com` address that lasts until it stops. Point the tunnel at the page's port, never at Ollama's (11434): Ollama's API has no login. Anyone with the address can use your CPU or GPU, and the page only works while the computer is awake.

## Data sources and licences

The code in this repository is under the MIT licence (`LICENSE`). The data in `cf-difficulty-dataset/` is not: it comes from the sources below and stays under their terms.

- **10,024 problems** come from the Hugging Face dataset [`open-r1/codeforces`](https://huggingface.co/datasets/open-r1/codeforces) by Penedo et al. (2025), which is published under an attribution licence (its metadata says CC BY 4.0, its card says ODC-By 4.0). It was modified here: columns were selected and renamed, and ratings and tags were replaced with those of the Codeforces API (see `cf-difficulty-dataset/build.py`).
- **235 problems** of 32 contests from 2025 and 2026 were saved by hand from [Codeforces](https://codeforces.com) and parsed with `cf-difficulty-dataset/parse_saved.py`. These statements and tutorials belong to Codeforces and their authors and are included for research only, without a licence from them. If you hold rights to any of this text and want it removed, open an issue.
- **Ratings and tags** come from the Codeforces API method `problemset.problems`, downloaded on 2026-12-01.

The column `source` of the dataset says where each row comes from.

`gemma4:12b` is not distributed here; it is downloaded by Ollama under Google's Gemma terms.
