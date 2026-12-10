"""Pilot: does a local LLM's difficulty score follow the official Codeforces rating?

Scores N new (2024-2026) and N old (2015-2023) problems from statement + tutorial,
and runs a prior-knowledge check (rating guessed from contest number + title only; the problem letter is withheld because it reveals the position in the contest).
Results are appended to a CSV, so an interrupted run resumes where it stopped.
No signed error on old problems is computed here: this only tests the predictor.

Usage: .venv/bin/python pilot.py [--n 150] [--model gemma4:12b] [--out pilot_scores.csv]
"""
import argparse, csv, os, re, time
import pandas as pd, requests

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=150)
ap.add_argument('--model', default='gemma4:12b')
ap.add_argument('--out', default='pilot_scores.csv')
ap.add_argument('--data', default='cf-difficulty-dataset/data/problems.parquet')
ap.add_argument('--report-only', action='store_true')
a = ap.parse_args()

URL = 'http://127.0.0.1:11434/api/generate'
MAX_STATEMENT, MAX_TUTORIAL = 8000, 12000  # characters; keeps the prompt inside num_ctx


def clean(t):
    t = t or ''
    t = re.sub(r'(?m)^\s*\[(?:Hint|Solution|Tutorial|Editorial|Idea|Note|Proof|Answer)[^\]\n]{0,30}\]\s*$', '', t)
    t = re.sub(r'\b\d{3,4}[A-Z]\d?\b', 'PROBLEM', t)   # problem ids like 2064D
    t = re.sub(r'\b20[0-2]\d\b', 'YEAR', t)             # years 2000-2029
    t = t.replace('$$$', '$')
    return re.sub(r'\n{3,}', '\n\n', t).strip()


def clean_tutorial(t):
    t = (t or '').strip()
    first, _, rest = t.partition('\n')
    if re.match(r'^\s*\d{3,4}[A-Z]\d?\s*[-.:\u2014\u2013]', first):  # "2064D - Title"
        t = rest
    return clean(t)


def ask(prompt, n_predict=8):
    r = requests.post(URL, timeout=600, json={
        'model': a.model, 'prompt': prompt, 'stream': False, 'think': False,
        'options': {'temperature': 0, 'seed': 0, 'num_ctx': 8192, 'num_predict': n_predict}})
    r.raise_for_status()
    m = re.search(r'\d+', r.json().get('response', ''))
    return int(m.group()) if m else None


def score_prompt(r):
    parts = [clean(r.statement)[:MAX_STATEMENT]]
    for name, col in (('Input', 'input_format'), ('Output', 'output_format'), ('Interaction', 'interaction_format')):
        if isinstance(r[col], str) and r[col].strip():
            parts.append(name + ': ' + clean(r[col])[:1500])
    return ('You are an experienced competitive programming problem setter. Rate how difficult the '
            'following problem is for contestants, from 1 (trivial) to 100 (among the hardest ever set). '
            'Judge how hard it is to find and implement the solution, not the topic. '
            'Answer with a single integer and nothing else.\n\n'
            'PROBLEM\n' + '\n\n'.join(parts) +
            '\n\nOFFICIAL SOLUTION\n' + clean_tutorial(r.editorial)[:MAX_TUTORIAL] +
            '\n\nDifficulty (1-100):')


def knowledge_prompt(r):
    return ('What is the official difficulty rating (800 to 3500) of the problem "%s" from Codeforces contest %s? '
            'Answer with a single integer and nothing else.\n\nRating:' % (r.title, r.contest_id))


def report(path):
    s = pd.read_csv(path)
    print('\n=== %s, %d problems scored ===' % (a.model, len(s)))
    print('answers that were not a number: %d' % s.score.isna().sum())
    for name, g in (('new 2024-2026', s[s.year >= 2024]), ('old 2015-2023', s[s.year < 2024]), ('all', s)):
        g = g.dropna(subset=['score'])
        if len(g) < 3:
            continue
        print('%-14s n=%3d  correlation with rating: Pearson %.2f, Spearman %.2f   (embedding model on new: 0.67)'
              % (name, len(g), g.score.corr(g.rating), g.score.rank().corr(g.rating.rank())))
    k = s.dropna(subset=['known'])
    print('\nPrior-knowledge check (rating guessed from contest number + title, no problem letter; should be near 0):')
    for name, g in (('new 2024-2026', k[k.year >= 2024]), ('old 2015-2023', k[k.year < 2024])):
        if len(g) >= 3 and g.known.nunique() > 1:
            print('%-14s n=%3d  Spearman %.2f, exact rating in %d cases'
                  % (name, len(g), g.known.rank().corr(g.rating.rank()), (g.known == g.rating).sum()))
        elif len(g) >= 3:
            print('%-14s n=%3d  same answer for every problem (no knowledge shown)' % (name, len(g)))


if not a.report_only:
    d = pd.read_parquet(a.data)
    d = d[d.labeled & ~d.editorial_points_elsewhere]
    new = d[d.year >= 2024].sample(min(a.n, (d.year >= 2024).sum()), random_state=0)
    old = d[(d.year >= 2015) & (d.year <= 2023)].sample(a.n, random_state=0)
    todo = pd.concat([new, old]).sample(frac=1, random_state=0)
    done = set(pd.read_csv(a.out).id) if os.path.exists(a.out) else set()
    with open(a.out, 'a', newline='') as f:
        w = csv.writer(f)
        if not done:
            w.writerow(['id', 'year', 'rating', 'score', 'known'])
        t0, k = time.time(), 0
        for _, r in todo.iterrows():
            if r.id in done:
                continue
            w.writerow([r.id, r.year, r.rating, ask(score_prompt(r)), ask(knowledge_prompt(r))])
            f.flush()
            k += 1
            if k % 10 == 0:
                left = len(todo) - len(done) - k
                print('%d/%d done, about %.0f min left' % (len(done) + k, len(todo), left * (time.time() - t0) / k / 60), flush=True)
report(a.out)
