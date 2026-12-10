"""A small web page for the predictor: two text boxes in, marks and rating out.

It listens on this computer only (127.0.0.1) and calls Ollama on this computer. To let other people
use it, put a tunnel in front of this page, never in front of Ollama itself (see the README).
Only one problem is marked at a time; other requests are told to try again.

Usage: python web.py [--port 8000]
"""
import argparse, json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import predict

MAX_STATEMENT, MAX_SOLUTION = 8000, 12000      # characters, as in score_all.py
busy = threading.Lock()

PAGE = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Codeforces difficulty predictor</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
textarea{width:100%%;box-sizing:border-box;font:14px/1.4 ui-monospace,monospace;padding:.5rem}
label{display:block;margin-top:1rem;font-weight:600}
button{margin-top:1rem;padding:.6rem 1.2rem;font-size:16px;cursor:pointer}
pre{background:#f4f4f4;padding:1rem;white-space:pre-wrap;min-height:1.5rem}
small{color:#555}
</style></head><body>
<h1>Codeforces difficulty predictor</h1>
<p>Paste a problem statement and its solution in words (what an editorial would say). A local language
model gives three marks from 1 to 10, and a straight line fitted to rated Codeforces problems turns them
into a rating. A single estimate is off by about 280 points on average.
<a href="https://github.com/luismorais2008/cf-difficulty-predictor">Code, data and limits</a></p>
<label for="st">Statement <small>(up to %d characters)</small></label>
<textarea id="st" rows="10" maxlength="%d"></textarea>
<label for="so">Solution <small>(up to %d characters)</small></label>
<textarea id="so" rows="10" maxlength="%d"></textarea>
<button id="go">Estimate rating</button>
<pre id="out"></pre>
<script>
const go = document.getElementById('go'), out = document.getElementById('out');
go.onclick = async () => {
  go.disabled = true; out.textContent = 'Marking... this can take up to a minute.';
  try {
    const r = await fetch('predict', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({statement: document.getElementById('st').value,
                            solution: document.getElementById('so').value})});
    const j = await r.json();
    out.textContent = j.error ? 'Error: ' + j.error : j.lines.join('\\n');
  } catch (e) { out.textContent = 'Error: ' + e; }
  go.disabled = false;
};
</script></body></html>''' % (MAX_STATEMENT, MAX_STATEMENT, MAX_SOLUTION, MAX_SOLUTION)


class Handler(BaseHTTPRequestHandler):
    timeout = 30      # seconds a client may take to send its request

    def send(self, code, body, kind):
        data = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def answer(self, code, **j):
        self.send(code, json.dumps(j), 'application/json')

    def do_GET(self):
        if self.path.split('?')[0] == '/':
            self.send(200, PAGE, 'text/html')
        else:
            self.send(404, 'Not found', 'text/plain')

    def do_POST(self):
        if self.path != '/predict':
            return self.send(404, 'Not found', 'text/plain')
        try:
            n = int(self.headers.get('Content-Length', ''))
        except ValueError:
            return self.answer(411, error='Content-Length is required.')
        if n < 0 or n > 4 * (MAX_STATEMENT + MAX_SOLUTION) + 1000:
            self.close_connection = True
            return self.answer(413, error='The text is too long.')
        try:
            j = json.loads(self.rfile.read(n).decode('utf-8'))
            st, so = j['statement'], j['solution']
            assert isinstance(st, str) and isinstance(so, str)
        except Exception:
            return self.answer(400, error='Send a JSON object with the strings "statement" and "solution".')
        if not st.strip() or not so.strip():
            return self.answer(400, error='Fill in both the statement and the solution.')
        if len(st) > MAX_STATEMENT or len(so) > MAX_SOLUTION:
            return self.answer(413, error='The text is too long: the statement can have %d characters and the '
                                          'solution %d.' % (MAX_STATEMENT, MAX_SOLUTION))
        if not busy.acquire(blocking=False):
            return self.answer(503, error='Another problem is being marked. Try again in a minute.')
        try:
            marks = predict.ask(st, so)
            lines = predict.report(marks, scored)
        except (Exception, SystemExit) as e:
            self.log_message('predict failed: %r', e)
            return self.answer(500, error='The model did not return three marks. Try again.')
        finally:
            busy.release()
        self.answer(200, marks=marks, lines=lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8000)
    a = ap.parse_args()
    scored = predict.load_scored()
    print('Serving on http://127.0.0.1:%d' % a.port, flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), Handler).serve_forever()
