---
title: Codeforces difficulty predictor
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: 3.12.12
app_file: app.py
pinned: false
license: mit
short_description: Estimate a Codeforces rating from statement and solution
models:
  - google/gemma-4-12B-it
---

Estimates the Codeforces rating of a competitive programming problem from its statement and its solution.
Code, data and limits: https://github.com/luismorais2008/cf-difficulty-predictor

This Space runs `google/gemma-4-12B-it` with Transformers on ZeroGPU. The conversion to a rating was fitted to
marks given by Ollama's 4-bit build of the same model (`gemma4:12b`), so marks here can differ slightly; the
"Check against Ollama" tab measures by how much.
