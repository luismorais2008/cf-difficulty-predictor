"""Full run: score every usable problem (2015-2026) with the frozen predictor.

Predictor (frozen after pilot 2): gemma4:12b, three marks from 1 to 10
(idea, knowledge, implementation), prompt identical to the "marks" variant of pilot2.py.
This script only scores. It computes no rating, no error and no drift number.
Each result is written at once; an interrupted run resumes with the same command.

Usage: .venv/bin/python score_all.py
"""
import argparse, csv, json, os, re, time
import pandas as pd, requests

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='gemma4:12b')
ap.add_argument('--out', default='scores_all.csv')
ap.add_argument('--data', default='cf-difficulty-dataset/data/problems.parquet')
ap.add_argument('--reuse', default='pilot2_scores.csv', help='pilot 2 results to copy instead of rescoring')
ap.add_argument('--limit', type=int, default=0, help='score only this many problems (for testing)')
a = ap.parse_args()

HOST = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434')
MODEL_ID = '6114515d63c1'   # gemma4:12b as used in the pilots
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


PROMPT = ('You are an experienced competitive programming problem setter. '
          'Read the problem and its official solution, then give three marks from 1 to 10, using the '
          'whole range:\n'
          '- idea: how hard it is to come up with the key observations (1 = immediate, 10 = several deep, '
          'non-obvious insights that few top contestants find).\n'
          '- knowledge: how advanced the required algorithms, data structures or mathematics are (1 = none, '
          '5 = standard techniques such as binary search, DP, DSU, 10 = rare, specialised theory).\n'
          '- implementation: how long and error-prone the code is (1 = a few lines, 10 = hundreds of lines '
          'with many cases).\n'
          'Judge the solution, not the topic or the length of the text.\n\n%s')
FORMAT = {'type': 'object', 'properties': {m: {'type': 'integer', 'minimum': 1, 'maximum': 10} for m in MARKS},
          'required': MARKS}


def ask(r):
    resp = requests.post(HOST + '/api/generate', timeout=600, json={
        'model': a.model, 'prompt': PROMPT % body(r), 'stream': False, 'think': False, 'format': FORMAT,
        'options': {'temperature': 0, 'seed': 0, 'num_ctx': 8192, 'num_predict': 60}})
    resp.raise_for_status()
    try:
        j = json.loads(resp.json().get('response', ''))
    except ValueError:
        return [None] * 3
    v = [j.get(m) for m in MARKS]
    return v if all(isinstance(x, int) for x in v) else [None] * 3


def check_model():
    tags = requests.get(HOST + '/api/tags', timeout=30).json().get('models', [])
    digest = next((m.get('digest', '') for m in tags if m.get('name') == a.model), None)
    if digest is None:
        raise SystemExit('Model %s is not installed in Ollama.' % a.model)
    if a.model == 'gemma4:12b' and not digest.startswith(MODEL_ID):
        raise SystemExit('gemma4:12b has ID %s, but the pilots used %s. Stopping: tell Devin before continuing.'
                         % (digest[:12], MODEL_ID))
    return digest[:12]


d = pd.read_parquet(a.data)
d = d[d.labeled & ~d.editorial_points_elsewhere & (d.year >= 2015)].sort_values('id').sample(frac=1, random_state=2)
if a.limit:
    d = d.head(a.limit)
digest = check_model()
print('%d problems to score with %s (%s)' % (len(d), a.model, digest), flush=True)

done = set(pd.read_csv(a.out).id) if os.path.exists(a.out) else set()
reuse = {}
if os.path.exists(a.reuse):
    p = pd.read_csv(a.reuse)
    p = p[(p.model == a.model) & (p.variant == 'marks')].dropna(subset=MARKS)
    reuse = {r.id: [int(r.idea), int(r.knowledge), int(r.implementation)] for r in p.itertuples()}

with open(a.out, 'a', newline='') as f:
    w = csv.writer(f)
    if not done:
        w.writerow(['id', 'model', 'model_id'] + MARKS + ['from_pilot'])
    t0, k, n = time.time(), 0, len(done)
    for _, r in d.iterrows():
        if r.id in done:
            continue
        if r.id in reuse:
            marks, src = reuse[r.id], 1
        else:
            marks, src = ask(r), 0
            k += 1
        w.writerow([r.id, a.model, digest] + marks + [src])
        f.flush()
        n += 1
        if n <= 5:
            print('  %s -> idea %s, knowledge %s, implementation %s' % tuple([r.id] + marks), flush=True)
        if k and k % 100 == 0 and not src:
            left = len(d) - n
            print('%d/%d done, %.1f s per problem, about %.0f min left'
                  % (n, len(d), (time.time() - t0) / k, left * (time.time() - t0) / k / 60), flush=True)

s = pd.read_csv(a.out)
print('\nFinished: %d problems in %s, %d without a readable answer.' % (len(s), a.out, s[MARKS].isna().any(axis=1).sum()))
print('Send %s to Devin.' % a.out)
