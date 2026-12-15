# Third-party notices

This project's own source is MIT-licensed (see `LICENSE`). The components
below are NOT bundled in the source tree or the Python packages; they are
referenced, installed, or downloaded separately by setup scripts and users.
Unresolved rights are tracked in [the license inventory](docs/release/license-inventory.md).

## whisper.cpp (program)

Upstream LICENSE line: `Copyright (c) 2023- The ggml authors`. MIT License.
Source: https://github.com/ggml-org/whisper.cpp

## Whisper ggml model weights (conversions of OpenAI Whisper)

The GGML model files obtained by the setup scripts are conversions of
OpenAI's Whisper models, published at
https://huggingface.co/ggerganov/whisper.cpp with `license: mit`.
Upstream LICENSE line of the original models: `Copyright (c) 2022 OpenAI`.
Both the original OpenAI Whisper models and the ggml conversions are
MIT-licensed.

## Silero VAD (`ggml-silero-v6.2.0.bin`)

Silero VAD by the Silero Team, MIT License
(https://github.com/snakers4/silero-vad); the ggml conversion at
https://huggingface.co/ggml-org/whisper-vad carries `license: mit`.

### MIT License text (applies to the three items above, each with its own copyright line stated above)

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

## Models referenced but not bundled

- Qwen models (qwen/qwen3.8-27b, remote quantizations): Apache-2.0 per model cards.
- NousResearch Hermes-3-Llama-3.1-8B: Llama 3.1 Community License (base
  model, Meta).
- Google Gemma models: Gemma Terms of Use (gated; individual terms).
- mlx-community Whisper conversions (whisper-large-v3-mlx,
  whisper-large-v3-turbo): MIT per model card / conversion chain.

None of these weights are redistributed by this project; they are fetched
at setup or runtime by upstream tooling, so their licenses impose no
additional obligations on this repository as long as no weights are
bundled.

## Python dependencies

All Python dependencies are installed from PyPI by Poetry at setup time
and are NOT bundled into this project's packages. Their per-package
licenses are listed with pinned versions in
[the license inventory](docs/release/license-inventory.md).

## Services

OpenAI is called as a hosted service under its
terms of service; no model weights are distributed.
