"""Pilot 2: which prompt and model give the finest difficulty score?

Uses NEW problems only (2024-2026), so old problems play no part in the choice.
Variants, each run for every model:
  direct  one integer 1-100 (same prompt as pilot.py)
  marks   three marks 1-10: idea, knowledge, implementation
  reason  two sentences of reasoning, then an integer 1-100
Results are appended to a CSV, so an interrupted run resumes where it stopped.

Usage: .venv/bin/python pilot2.py [--n 300] [--models gemma4:12b,qwen3:14b] [--report-only]
"""
import argparse, csv, json, os, re, time
import numpy as np, pandas as pd, requests

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=300)
ap.add_argument('--models', default='gemma4:12b,qwen3:14b')
ap.add_argument('--variants', default='direct,marks,reason')
ap.add_argument('--out', default='pilot2_scores.csv')
ap.add_argument('--data', default='cf-difficulty-dataset/data/problems.parquet')
ap.add_argument('--report-only', action='store_true')
a = ap.parse_args()

URL = 'http://127.0.0.1:11434/api/generate'
MAX_STATEMENT, MAX_TUTORIAL = 8000, 12000
MARKS = ['idea', 'knowledge', 'implementation']


def clean(t):
    t = t or ''
    t = re.sub(r'(?m)^\s*\[(?:Hint|Solution|Tutorial|Editorial|Idea|Note|Proof|Answer)[^\]\n]{0,30}\]\s*$', '', t)
    t = re.sub(r'\b\d{3,4}[A-Z]\d?\b', 'PROBLEM', t)
    t = re.sub(r'\b20[0-2]\d\b', 'YEAR', t)
    t = t.replace('$$$', '$')
    return re.sub(r'\n{3,}', '\n\n', t).strip()


def clean_tutorial(t):
    t = (t or '').strip()
    first, _, rest = t.partition('\n')
    if re.match(r'^\s*\d{3,4}[A-Z]\d?\s*[-.:\u2014\u2013]', first):
        t = rest
    return clean(t)


def body(r):
    parts = [clean(r.statement)[:MAX_STATEMENT]]
    for name, col in (('Input', 'input_format'), ('Output', 'output_format'), ('Interaction', 'interaction_format')):
        if isinstance(r[col], str) and r[col].strip():
            parts.append(name + ': ' + clean(r[col])[:1500])
    return 'PROBLEM\n' + '\n\n'.join(parts) + '\n\nOFFICIAL SOLUTION\n' + clean_tutorial(r.editorial)[:MAX_TUTORIAL]


ROLE = 'You are an experienced competitive programming problem setter. '
PROMPTS = {
    'direct': (ROLE + 'Rate how difficult the following problem is for contestants, from 1 (trivial) to 100 '
               '(among the hardest ever set). Judge how hard it is to find and implement the solution, not the '
               'topic. Answer with a single integer and nothing else.\n\n%s\n\nDifficulty (1-100):'),
    'marks': (ROLE + 'Read the problem and its official solution, then give three marks from 1 to 10, using the '
              'whole range:\n'
              '- idea: how hard it is to come up with the key observations (1 = immediate, 10 = several deep, '
              'non-obvious insights that few top contestants find).\n'
              '- knowledge: how advanced the required algorithms, data structures or mathematics are (1 = none, '
              '5 = standard techniques such as binary search, DP, DSU, 10 = rare, specialised theory).\n'
              '- implementation: how long and error-prone the code is (1 = a few lines, 10 = hundreds of lines '
              'with many cases).\n'
              'Judge the solution, not the topic or the length of the text.\n\n%s'),
    'reason': (ROLE + 'Read the problem and its official solution. First explain in at most two sentences what '
               'makes the solution hard or easy to find and implement. Then rate the difficulty for contestants '
               'from 1 (trivial) to 100 (among the hardest ever set), using the whole range. Judge the solution, '
               'not the topic or the length of the text.\n\n%s'),
}
INT10 = {'type': 'integer', 'minimum': 1, 'maximum': 10}
FORMATS = {
    'direct': None,
    'marks': {'type': 'object', 'properties': {m: INT10 for m in MARKS}, 'required': MARKS},
    'reason': {'type': 'object', 'properties': {'reasoning': {'type': 'string'},
                                                 'score': {'type': 'integer', 'minimum': 1, 'maximum': 100}},
               'required': ['reasoning', 'score']},
}
NPRED = {'direct': 8, 'marks': 60, 'reason': 220}


def ask(model, variant, r):
    req = {'model': model, 'prompt': PROMPTS[variant] % body(r), 'stream': False, 'think': False,
           'options': {'temperature': 0, 'seed': 0, 'num_ctx': 8192, 'num_predict': NPRED[variant]}}
    if FORMATS[variant]:
        req['format'] = FORMATS[variant]
    resp = requests.post(URL, json=req, timeout=600)
    resp.raise_for_status()
    txt = resp.json().get('response', '')
    if variant == 'direct':
        m = re.search(r'\d+', txt)
        return [int(m.group()) if m else None, None, None, None]
    try:
        j = json.loads(txt)
    except ValueError:
        return [None] * 4
    if variant == 'marks':
        v = [j.get(m) for m in MARKS]
        return [sum(v) if all(isinstance(x, int) for x in v) else None] + v
    return [j.get('score') if isinstance(j.get('score'), int) else None, None, None, None]


def spearman(x, y):
    return x.rank().corr(y.rank()) if len(x) > 4 and x.nunique() > 1 else float('nan')


def cv_mae(X, y, groups):
    """Mean absolute error of a straight-line fit, 5 folds, whole contests held out together."""
    g = pd.factorize(groups)[0]
    fold = np.random.default_rng(0).permutation(g.max() + 1)[g] % 5
    err = np.empty(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        A = np.c_[np.ones(tr.sum()), X[tr]]
        coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        err[te] = np.c_[np.ones(te.sum()), X[te]] @ coef - y[te]
    return np.abs(err).mean()


def report(path):
    s = pd.read_csv(path)
    y_all = s.drop_duplicates('id').rating
    print('\nNew problems only. Higher rank correlation and lower error are better.')
    print('Constant guess: error %.0f.  Embedding model (825 problems): correlation 0.67, error 460.\n'
          % (y_all - y_all.mean()).abs().mean())
    print('%-11s %-7s %4s %7s %8s %8s %8s %8s %6s' % ('model', 'variant', 'n', 'values', 'rank_all', 'rank1900+',
                                                         'rank2400+', 'pearson', 'error'))
    for (model, variant), g in s.groupby(['model', 'variant'], sort=False):
        bad = g.score.isna().sum()
        g = g.dropna(subset=['score'])
        feats = g[MARKS].values.astype(float) if variant == 'marks' else g[['score']].values.astype(float)
        hi, top = g[g.rating >= 1900], g[g.rating >= 2400]
        print('%-11s %-7s %4d %7d %8.2f %8.2f %8.2f %8.2f %6.0f%s' % (
            model, variant, len(g), g.score.nunique(), spearman(g.score, g.rating), spearman(hi.score, hi.rating),
            spearman(top.score, top.rating), g.score.corr(g.rating),
            cv_mae(feats, g.rating.values, g.contest_id.values), '  (%d unreadable answers)' % bad if bad else ''))
    print('\nrank2400+ is computed on %d problems, so differences below about 0.2 there mean little.'
          % (y_all >= 2400).sum())


if not a.report_only:
    d = pd.read_parquet(a.data)
    d = d[d.labeled & ~d.editorial_points_elsewhere & (d.year >= 2024)]
    todo = d.sample(min(a.n, len(d)), random_state=1)
    done = set()
    if os.path.exists(a.out):
        p = pd.read_csv(a.out)
        done = set(zip(p.id, p.model, p.variant))
    jobs = [(m, v) for m in a.models.split(',') for v in a.variants.split(',')]
    total = len(jobs) * len(todo)
    with open(a.out, 'a', newline='') as f:
        w = csv.writer(f)
        if not done:
            w.writerow(['id', 'contest_id', 'rating', 'model', 'variant', 'score'] + MARKS)
        n = len(done)
        for model, variant in jobs:
            t0, k = time.time(), 0
            for _, r in todo.iterrows():
                if (r.id, model, variant) in done:
                    continue
                w.writerow([r.id, r.contest_id, r.rating, model, variant] + ask(model, variant, r))
                f.flush()
                k += 1
                n += 1
                if k % 25 == 0:
                    print('%s %s: %d/%d (%.1f s per problem); overall %d/%d'
                          % (model, variant, k, len(todo), (time.time() - t0) / k, n, total), flush=True)
report(a.out)
