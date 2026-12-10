"""Estimate the Codeforces rating of one problem from its statement and its solution.

The local model gives three marks from 1 to 10 (idea, knowledge, implementation), with the same
prompt and settings as score_all.py. The marks are converted to a rating with a straight line
fitted to the problems already scored in scores_all.csv.

Usage: python predict.py STATEMENT_FILE SOLUTION_FILE
       python predict.py --marks 6 3 4          (conversion only, no model needed)
"""
import argparse, json, os
import numpy as np, pandas as pd

HOST = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434')
MODEL_ID = '6114515d63c1'   # gemma4:12b as used to produce scores_all.csv
MARKS = ['idea', 'knowledge', 'implementation']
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


def ask(statement, solution, model='gemma4:12b', any_version=False):
    """The three marks the model gives, as a list of integers."""
    import requests
    tags = requests.get(HOST + '/api/tags', timeout=30).json().get('models', [])
    digest = next((m.get('digest', '') for m in tags if m.get('name') == model), None)
    if digest is None:
        raise SystemExit('Model %s is not installed in Ollama (ollama pull %s).' % (model, model))
    if model == 'gemma4:12b' and not digest.startswith(MODEL_ID) and not any_version:
        raise SystemExit('gemma4:12b has ID %s, but scores_all.csv was produced with %s, so the conversion '
                         'may not apply. Use --any-version to continue.' % (digest[:12], MODEL_ID))
    body = 'PROBLEM\n' + statement.strip().replace('$$$', '$') + '\n\nOFFICIAL SOLUTION\n' + solution.strip()
    resp = requests.post(HOST + '/api/generate', timeout=3600, json={
        'model': model, 'prompt': PROMPT % body, 'stream': False, 'think': False, 'format': FORMAT,
        'options': {'temperature': 0, 'seed': 0, 'num_ctx': 8192, 'num_predict': 60}})
    resp.raise_for_status()
    j = json.loads(resp.json()['response'])
    return [int(j[m]) for m in MARKS]


def load_scored(scores='scores_all.csv', data='cf-difficulty-dataset/data/problems.parquet'):
    """The problems already marked, with their rating and year."""
    s = pd.read_csv(scores).dropna(subset=MARKS)
    p = pd.read_parquet(data, columns=['id', 'rating', 'year'])
    return s.merge(p, on='id').dropna(subset=['rating'])


def report(marks, d):
    """The lines printed for these marks: both fits and the problems with the same marks."""
    lines = ['marks: idea %d, knowledge %d, implementation %d' % tuple(marks)]
    x = np.array(list(marks) + [1.0])
    for name, sub in (('fit on problems from 2024 on', d[d.year >= 2024]), ('fit on all scored problems', d)):
        X = np.c_[sub[MARKS].values.astype(float), np.ones(len(sub))]
        y = sub.rating.values.astype(float)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        lines.append('%-30s rating %4.0f   (n = %d, mean absolute error of the fit %.0f)'
                     % (name, x @ coef, len(sub), np.abs(X @ coef - y).mean()))
    same = d[(d.idea == marks[0]) & (d.knowledge == marks[1]) & (d.implementation == marks[2])]
    if len(same):
        q = same.rating.quantile([.1, .25, .5, .75, .9]).round().astype(int).tolist()
        lines.append('%d scored problems have exactly these marks; their ratings at 10/25/50/75/90%%: %s'
                     % (len(same), q))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('statement', nargs='?', help='text file with the problem statement')
    ap.add_argument('solution', nargs='?', help='text file with the solution (tutorial), in words')
    ap.add_argument('--marks', type=int, nargs=3, metavar=('IDEA', 'KNOWLEDGE', 'IMPLEMENTATION'),
                    help='skip the model and convert these marks')
    ap.add_argument('--model', default='gemma4:12b')
    ap.add_argument('--any-version', action='store_true', help='accept a model version other than the one of the study')
    ap.add_argument('--scores', default='scores_all.csv')
    ap.add_argument('--data', default='cf-difficulty-dataset/data/problems.parquet')
    a = ap.parse_args()
    if a.marks:
        marks = a.marks
    elif a.statement and a.solution:
        marks = ask(open(a.statement, encoding='utf-8').read(), open(a.solution, encoding='utf-8').read(),
                    a.model, a.any_version)
    else:
        ap.error('give STATEMENT_FILE and SOLUTION_FILE, or --marks')
    print('\n'.join(report(marks, load_scored(a.scores, a.data))))


if __name__ == '__main__':
    main()
