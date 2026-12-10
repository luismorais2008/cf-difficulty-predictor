"""Hugging Face Space (ZeroGPU): Codeforces rating estimate from a statement and a solution."""
import json, re, time
import gradio as gr, numpy as np, pandas as pd

try:
    import spaces
    gpu, ON_SPACE = spaces.GPU, True
except ImportError:          # running outside a Space
    ON_SPACE = False
    def gpu(*args, **kwargs):
        return (lambda f: f) if not (args and callable(args[0])) else args[0]

MODEL = 'google/gemma-4-12B-it'
MARKS = ['idea', 'knowledge', 'implementation']
MAX_TOKENS = 8192 - 60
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
# Ollama forces the JSON shape with a grammar; here the shape is asked for in words.
SHAPE = '\n\nAnswer with only a JSON object of the form {"idea": 1, "knowledge": 1, "implementation": 1}.'

scored = pd.read_csv('scored.csv')
sample = [json.loads(line) for line in open('check_sample.jsonl', encoding='utf-8')]
processor = model = None


def load():
    global processor, model
    if model is None:
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        processor = AutoProcessor.from_pretrained(MODEL)
        model = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype='auto', device_map='cuda')
    return processor, model


if ON_SPACE:    # ZeroGPU wants the model loaded at start, outside the GPU functions
    load()


def parse(text):
    """The three marks in the model's answer, or None."""
    v = []
    for m in MARKS:
        g = re.search(r'"%s"\s*:\s*"?(\d+)(?![\d.])' % m, text)
        if not g or not 1 <= int(g.group(1)) <= 10:
            return None
        v.append(int(g.group(1)))
    return v


def marks_of(body):
    import torch
    processor, model = load()
    inputs = processor.apply_chat_template(
        [{'role': 'user', 'content': PROMPT % body + SHAPE}], tokenize=True, return_dict=True,
        return_tensors='pt', add_generation_prompt=True, enable_thinking=False).to(model.device)
    n = inputs['input_ids'].shape[-1]
    if n > MAX_TOKENS:
        raise gr.Error('The text is too long: %d tokens, the limit is %d.' % (n, MAX_TOKENS))
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    return parse(processor.decode(out[0][n:], skip_special_tokens=True))


def fit(sub):
    X = np.c_[sub[MARKS].values.astype(float), np.ones(len(sub))]
    y = sub.rating.values.astype(float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return coef, float(np.abs(X @ coef - y).mean())


FITS = [('Fit on problems from 2024 on',) + fit(scored[scored.year >= 2024]) + (int((scored.year >= 2024).sum()),),
        ('Fit on all scored problems',) + fit(scored) + (len(scored),)]


def report(marks):
    x = np.array(list(marks) + [1.0])
    rows = ['| Conversion | Rating | Problems in the fit | Mean absolute error of the fit |', '|---|---|---|---|']
    for name, coef, err, n in FITS:
        rows.append('| %s | **%.0f** | %d | %.0f |' % (name, x @ coef, n, err))
    text = '**Marks:** idea %d, knowledge %d, implementation %d\n\n' % tuple(marks) + '\n'.join(rows)
    same = scored[(scored.idea == marks[0]) & (scored.knowledge == marks[1]) & (scored.implementation == marks[2])]
    if len(same):
        q = same.rating.quantile([.25, .5, .75]).round().astype(int).tolist()
        text += ('\n\n%d scored Codeforces problems have exactly these marks: median rating %d, middle half %d to %d.'
                 % (len(same), q[1], q[0], q[2]))
    return text + ('\n\nA single estimate is off by about 280 points on average. Codeforces ratings start at 800, '
                   'so read anything lower as 800.')


@gpu(duration=60)
def predict(statement, solution):
    if not statement.strip() or not solution.strip():
        raise gr.Error('Fill in both the statement and the solution.')
    marks = marks_of('PROBLEM\n' + statement.strip().replace('$$$', '$') + '\n\nOFFICIAL SOLUTION\n'
                     + solution.strip().replace('$$$', '$'))
    if marks is None:
        raise gr.Error('The model did not return three marks. Try again or shorten the text.')
    return report(marks)


def convert(idea, knowledge, implementation):
    return report([int(idea), int(knowledge), int(implementation)])


def check_duration(first, count, seconds):
    return int(seconds) + 20


@gpu(duration=check_duration)
def check(first, count, seconds):
    """Marks a slice of the bundled sample and compares with the marks Ollama's build gave."""
    rows, start = [], time.time()
    for r in sample[int(first):int(first) + int(count)]:
        if time.time() - start > seconds:
            break
        m = marks_of(r['body']) or [None] * 3
        rows.append([r['id'], r['rating']] + r['ollama'] + m)
    df = pd.DataFrame(rows, columns=['id', 'rating'] + ['ollama_' + m for m in MARKS] + ['here_' + m for m in MARKS])
    df.to_csv('check_result.csv', index=False)
    ok = df.dropna()
    text = '%d problems marked in %.0f s, %d without a valid answer.' % (len(df), time.time() - start, len(df) - len(ok))
    if len(ok):
        a = ok[['ollama_' + m for m in MARKS]].values.astype(float)
        b = ok[['here_' + m for m in MARKS]].values.astype(float)
        coef = FITS[0][1]
        ra, rb = np.c_[a, np.ones(len(a))] @ coef, np.c_[b, np.ones(len(b))] @ coef
        text += ('\n\n| Mark | Same | Within 1 | Mean (here minus Ollama) |\n|---|---|---|---|\n'
                 + '\n'.join('| %s | %.0f%% | %.0f%% | %+.2f |' % (
                     m, 100 * (a[:, i] == b[:, i]).mean(), 100 * (abs(a[:, i] - b[:, i]) <= 1).mean(),
                     (b[:, i] - a[:, i]).mean()) for i, m in enumerate(MARKS))
                 + '\n\nRating estimate, here minus Ollama: mean %+.0f, mean absolute difference %.0f.'
                 % ((rb - ra).mean(), abs(rb - ra).mean())
                 + '\n\nMean absolute error against the real rating: Ollama marks %.0f, marks here %.0f.'
                 % (abs(ra - ok.rating).mean(), abs(rb - ok.rating).mean()))
    return text, 'check_result.csv'


with gr.Blocks(title='Codeforces difficulty predictor') as demo:
    gr.Markdown('# Codeforces difficulty predictor\n'
                'Paste a problem statement and its solution in words (what an editorial would say). '
                'A language model gives three marks, and a straight line fitted to %d rated Codeforces problems '
                'turns them into a rating. [Code, data and limits]'
                '(https://github.com/luismorais2008/cf-difficulty-predictor)' % len(scored))
    with gr.Tab('Estimate'):
        st = gr.Textbox(label='Statement', lines=10)
        so = gr.Textbox(label='Solution', lines=10)
        out = gr.Markdown()
        gr.Button('Estimate rating', variant='primary').click(lambda: '', None, out, api_name=False).then(
            predict, [st, so], out, api_name='predict')
    with gr.Tab('Convert marks'):
        gr.Markdown('No model: type the three marks yourself.')
        with gr.Row():
            sl = [gr.Slider(1, 10, value=5, step=1, label=m) for m in MARKS]
        out2 = gr.Markdown()
        gr.Button('Convert').click(convert, sl, out2, api_name='convert')
    with gr.Tab('Check against Ollama'):
        gr.Markdown('The conversion was fitted to marks from Ollama\'s 4-bit build of the same model. This marks '
                    'part of a fixed sample of %d problems from 2024 on with the model of this Space and compares. '
                    'It uses your daily GPU quota.' % len(sample))
        with gr.Row():
            first = gr.Number(0, label='First problem', precision=0)
            count = gr.Number(len(sample), label='How many', precision=0)
            secs = gr.Slider(20, 100, value=100, step=10, label='Stop after (seconds)')
        out3, file3 = gr.Markdown(), gr.File(label='Result')
        gr.Button('Run check').click(check, [first, count, secs], [out3, file3], api_name='check')

if __name__ == '__main__':
    demo.launch()
