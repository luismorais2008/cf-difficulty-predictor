"""Builds the offline dataset from the open-r1/codeforces parquet files (raw/)
and one snapshot of the Codeforces API method problemset.problems (ps.json)."""
import glob, gzip, json, os, re, sys
import pandas as pd

COLS = ['id', 'aliases', 'contest_id', 'contest_name', 'contest_type', 'contest_start', 'index',
        'time_limit', 'memory_limit', 'title', 'description', 'input_format', 'output_format',
        'interaction_format', 'note', 'examples', 'editorial', 'rating', 'tags', 'input_mode']
TEXT = ['description', 'input_format', 'output_format', 'interaction_format', 'note', 'editorial']

d = pd.concat(pd.read_parquet(f, columns=COLS) for f in sorted(glob.glob('raw/*.parquet')))
api = {f"{x['contestId']}/{x['index']}": x for x in json.load(open(sys.argv[1]))['result']['problems']}

rows = []
for r in d.to_dict('records'):
    a = api.get(r['id'], {})
    rating = a.get('rating', None if pd.isna(r['rating']) else int(r['rating']))
    t = {c: (r[c] or '').strip() for c in TEXT}
    ed = t['editorial']
    start = pd.Timestamp(r['contest_start'], unit='s')
    rows.append({
        'id': r['id'],
        'contest_id': int(r['contest_id']),
        'index': r['index'],
        'aliases': [] if r['aliases'] is None else list(r['aliases']),
        'url': f"https://codeforces.com/contest/{r['contest_id']}/problem/{r['index']}",
        'title': r['title'],
        'contest_name': r['contest_name'],
        'contest_type': r['contest_type'],
        'contest_date': start.strftime('%Y-%m-%d'),
        'year': start.year,
        'rating': rating,
        'tags': a.get('tags', [] if r['tags'] is None else list(r['tags'])),
        'time_limit_s': r['time_limit'],
        'memory_limit_mb': r['memory_limit'],
        'input_mode': r['input_mode'],
        'statement': t['description'],
        'input_format': t['input_format'],
        'output_format': t['output_format'],
        'interaction_format': t['interaction_format'],
        'note': t['note'],
        'examples': [] if r['examples'] is None else [dict(e) for e in r['examples']],
        'editorial': ed,
        'editorial_chars': len(ed),
        'editorial_points_elsewhere': bool(len(ed) < 100 and re.search(
            r'(tutorial|editorial|solution)s? (for|of|to)|see (the )?(problem|tutorial|editorial)|hard (version|edition)', ed, re.I)),
        'has_cyrillic': bool(re.search('[а-яА-Я]{4}', t['description'] + ed)),
        'labeled': bool(rating and ed and t['description']),
    })
for r in rows:
    r['source'] = 'open-r1'
# problems parsed from hand-saved pages (parse_saved.py); they replace any row with the same id
if os.path.exists('parsed/saved_pages.jsonl'):
    extra = [dict(json.loads(l), source='saved-pages') for l in open('parsed/saved_pages.jsonl', encoding='utf-8')]
    ids = {r['id'] for r in extra}
    rows = [r for r in rows if r['id'] not in ids] + extra
out = pd.DataFrame(rows)
out['rating'] = out['rating'].astype('float64')
out = out.sort_values(['contest_id', 'index']).reset_index(drop=True)
out.to_parquet('data/problems.parquet', compression='zstd', index=False)
with gzip.open('data/problems.jsonl.gz', 'wt', encoding='utf-8') as f:
    for r in out.to_dict('records'):
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

have = set(out.id) | {a for l in out.aliases for a in l}
missing = pd.DataFrame([{'id': k, 'contest_id': v['contestId'], 'index': v['index'], 'title': v['name'],
                         'rating': v['rating'], 'tags': ';'.join(v['tags'])}
                        for k, v in api.items() if 'rating' in v and k not in have])
missing.sort_values(['contest_id', 'index']).to_csv('data/rated_without_text.csv', index=False)
print(len(out), int(out.labeled.sum()), len(missing))
