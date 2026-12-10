"""Turns Codeforces pages saved from a browser ("Webpage, Complete") into dataset rows.

usage: python3 parse_saved.py SAVED_DIR problemset.problems.json contest.list.json OUT.jsonl
Statement pages are /contest/ID/problems; tutorial pages are the blog post of the round.
"""
import glob, json, os, re, sys
from bs4 import BeautifulSoup, NavigableString

PROB_LINK = re.compile(r'/(?:contest|problemset/problem|gym)/(\d+)/(?:problem/)?([A-Z]\d?)\b')


def text(node):
    """Readable text with formulas restored to $$$...$$$."""
    if node is None:
        return ''
    node = BeautifulSoup(str(node), 'lxml')
    for s in node.select('.MathJax, .MathJax_Preview, .MathJax_Display, .MJX_Assistive_MathML, .section-title, style'):
        s.decompose()
    for s in node.find_all('script'):
        if (s.get('type') or '').startswith('math/tex'):
            s.replace_with(NavigableString('$$$' + s.get_text() + '$$$'))
        else:
            s.decompose()
    for li in node.find_all('li'):
        li.insert(0, NavigableString('- '))
    for b in node.find_all(['p', 'div', 'li', 'br', 'pre', 'ul', 'ol', 'center', 'h1', 'h2', 'h3', 'h4', 'h5']):
        gap = '\n' if b.name in ('li', 'br') else '\n\n'
        b.insert(0, NavigableString(gap))
        b.append(NavigableString(gap))
    t = node.get_text().replace('\xa0', ' ')
    t = re.sub(r'[ \t]*\n[ \t]*', '\n', t)
    t = re.sub(r'\n+- \s*', '\n- ', t)
    return re.sub(r'\n{3,}', '\n\n', t).strip()


def pre_text(pre):
    lines = pre.select('div.test-example-line')
    if lines:
        return '\n'.join(l.get_text() for l in lines).strip()
    for br in pre.find_all('br'):
        br.replace_with(NavigableString('\n'))
    return pre.get_text().strip()


def number(s):
    m = re.search(r'[\d.]+', s or '')
    return float(m.group()) if m else None


def parse_statements(soup):
    out = {}
    for holder in soup.select('div.problemindexholder'):
        ps = holder.select_one('div.problem-statement')
        idx = holder.get('problemindex')
        if ps is None or not idx:
            continue
        head = ps.select_one('div.header')

        def own(sel):  # header fields contain a label div followed by the value
            n = head.select_one(sel)
            if n is None:
                return ''
            for p in n.select('.property-title'):
                p.decompose()
            return n.get_text(' ', strip=True)

        body = [c for c in ps.find_all('div', recursive=False) if not c.get('class')]
        inp = own('div.input-file')
        out[idx] = {
            'title': re.sub(r'^\S+\.\s*', '', own('div.title')),
            'time_limit_s': number(own('div.time-limit')),
            'memory_limit_mb': number(own('div.memory-limit')),
            'input_mode': 'stdio' if 'standard' in inp or not inp else 'file',
            'statement': '\n\n'.join(text(b) for b in body),
            'input_format': text(ps.select_one('div.input-specification')),
            'output_format': text(ps.select_one('div.output-specification')),
            'interaction_format': '\n\n'.join(
                text(c) for c in ps.find_all('div', recursive=False)
                if 'Interaction' in (c.select_one('.section-title').get_text() if c.select_one('.section-title') else '')),
            'note': text(ps.select_one('div.note')),
            'examples': [{'input': pre_text(i), 'output': pre_text(o)} for i, o in zip(
                ps.select('div.sample-test div.input pre'), ps.select('div.sample-test div.output pre'))],
        }
    return out


SKIP_SPOILER = re.compile(r'\b(code|implementation|rate|feedback|vote|like|liked)\b', re.I)


def parse_tutorial(soup):
    """{(contest_id, index): text}. Uses Codeforces' tutorial blocks, else splits the post at problem links."""
    out = {}
    for t in soup.select('div.problemTutorial'):
        m = re.fullmatch(r'(\d+)([A-Z]\d?)', t.get('problemcode') or '')
        if m and text(t):
            out[(int(m.group(1)), m.group(2))] = text(t)
    if out:
        return out, 'tutorial-block'
    content = soup.select_one('div.topic div.content div.ttypography') or soup.select_one('div.ttypography')
    if content is None:
        return {}, 'none'
    content = BeautifulSoup(str(content), 'lxml').select_one('div.ttypography')
    for x in content.select('pre.prettyprint, .likeForm, .problemTutorial'):
        x.decompose()
    for x in content.find_all('pre'):
        if x.find('code') is not None:
            x.decompose()
    for sp in reversed(content.select('div.spoiler')):
        title = sp.select_one('.spoiler-title')
        body = sp.select_one('.spoiler-content')
        name = title.get_text(' ', strip=True) if title else ''
        if SKIP_SPOILER.search(name) or body is None or len(text(body)) < 5:
            sp.decompose()
        elif title is not None:
            title.string = '[' + name + ']'
            title.insert_after(NavigableString('\n\n'))
    marks, twins = [], []
    for a in content.find_all('a', href=True):
        m = PROB_LINK.search(a['href'])
        if m:
            top = a
            while top.parent is not content and top.parent is not None:
                top = top.parent
            key = (int(m.group(1)), m.group(2))
            if marks and marks[-1][1] is top and marks[-1][0] != key and marks[-1][0][1][0] == key[1][0]:
                twins.append((key, marks[-1][0]))
            if any(top is t for _, t in marks) or (marks and marks[-1][0] == key):
                continue
            marks.append((key, top))
    kids = list(content.children)
    for n, (key, top) in enumerate(marks):
        end = marks[n + 1][1] if n + 1 < len(marks) else None
        part, on = [], False
        for k in kids:
            if k is top:
                on = True
            elif k is end:
                break
            if on:
                part.append(str(k))
        t = text(BeautifulSoup(''.join(part), 'lxml'))
        if t:
            out[key] = (out.get(key, '') + '\n\n' + t).strip()
    # easy/hard versions that share one tutorial
    keys = [k for k, _ in marks]
    for x, y in zip(keys, keys[1:]):
        if x[0] == y[0] and x[1][0] == y[1][0] and len(out.get(x, '')) < 100 and y in out:
            out[x] = out[y]
    for k, src in twins:
        if k not in out and src in out:
            out[k] = out[src]
    return out, 'split-at-links'


def main(src, ps_json, cl_json, dst):
    api = {(x['contestId'], x['index']): x for x in json.load(open(ps_json))['result']['problems']}
    contests = {c['id']: c for c in json.load(open(cl_json))['result']}
    statements, tutorials, log = {}, {}, []
    files = [f for e in ('html', 'htm') for f in glob.glob(os.path.join(src, '**', '*.' + e), recursive=True)]
    for f in sorted(files):
        if '_files' + os.sep in f:
            continue
        raw = open(f, encoding='utf-8', errors='replace').read()
        soup = BeautifulSoup(raw, 'lxml')
        st = parse_statements(soup)
        if st:
            cid = None
            m = re.search(r'saved from url=\(\d+\)\S*?/contest/(\d+)/problems', raw[:3000])
            if m:
                cid = int(m.group(1))
            for a in [] if cid else soup.find_all('a', href=True):
                m = re.search(r'/contest/(\d+)(?:$|/)', a['href'])
                if m and all((int(m.group(1)), i) in api for i in st):
                    cid = int(m.group(1))
                    break
            log.append(f'{os.path.basename(f)}: statements, contest {cid}, {len(st)} problems')
            if cid:
                statements.update({(cid, i): v for i, v in st.items()})
            continue
        tu, how = parse_tutorial(soup)
        log.append(f'{os.path.basename(f)}: tutorial ({how}), {len(tu)} problems')
        for k, v in tu.items():
            tutorials.setdefault(k, v)
    import datetime
    n = 0
    with open(dst, 'w', encoding='utf-8') as out:
        for (cid, idx), s in sorted(statements.items()):
            a, c = api[(cid, idx)], contests[cid]
            day = datetime.datetime.utcfromtimestamp(c['startTimeSeconds'])
            ed = tutorials.get((cid, idx), '')
            row = {'id': f'{cid}/{idx}', 'contest_id': cid, 'index': idx, 'aliases': [],
                   'url': f'https://codeforces.com/contest/{cid}/problem/{idx}', 'title': s['title'],
                   'contest_name': c['name'], 'contest_type': c['type'], 'contest_date': day.strftime('%Y-%m-%d'),
                   'year': day.year, 'rating': a.get('rating'), 'tags': a.get('tags', []),
                   'time_limit_s': s['time_limit_s'], 'memory_limit_mb': s['memory_limit_mb'],
                   'input_mode': s['input_mode'], 'statement': s['statement'], 'input_format': s['input_format'],
                   'output_format': s['output_format'], 'interaction_format': s['interaction_format'],
                   'note': s['note'], 'examples': s['examples'], 'editorial': ed, 'editorial_chars': len(ed),
                   'editorial_points_elsewhere': False,
                   'has_cyrillic': bool(re.search('[а-яА-Я]{4}', s['statement'] + ed)),
                   'labeled': bool(a.get('rating') and ed and s['statement'])}
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            n += 1
    print('\n'.join(log))
    print(f'{n} problems written, {sum(1 for k in statements if k in tutorials)} with tutorial')


if __name__ == '__main__':
    main(*sys.argv[1:5])
