# SAVA in the browser

**Demo: https://kinoo2.github.io/read-aloud-sava/**

Inworld's [SAVA](https://huggingface.co/inworld/sava) runs client-side with
ONNX Runtime Web. Every 40 ms of 16 kHz audio it gives two probabilities,
P(speech) and P(end of turn). The page plots both over the waveform, live from
the microphone or from an audio file, and cuts turns with a JavaScript port of
SAVA's reference policy (`sava.segment`). Audio never leaves the browser.

## What's here

| Path | What it is |
|---|---|
| `docs/index.html` | The whole app: decoding, the streaming loop, chart, turn policy, live mic |
| `docs/sava_step.onnx.b64.txt` | One-frame streaming step graph, base64; weights stored externally |
| `docs/sava.weights.bf16.{0,1,2}.b64.txt` | The released bf16 weights, base64, widened to fp32 in the page (exact) |
| `docs/sample-speech.wav` | SAVA's golden test fixture |
| `tools/export_onnx.py` | Exports `SavaModel.step` for one 640-sample frame, with all stream state as explicit inputs and outputs, and checks ONNX Runtime against the PyTorch streaming session |
| `tools/pack_web.py` | Moves the bf16-exact initializers into the base64 weight parts |

The weights ship as base64 text so that the same files also work as a
claude.ai artifact, which serves only web file types. ONNX Runtime Web 1.31.1
loads from jsDelivr.

## Accuracy and speed

Measured on 2026-12-08 on the 23 s fixture (574 frames):

| Check | Result |
|---|---|
| ONNX (Python ORT) vs PyTorch | max \|Δp\| 1.5e-6 speech, 2.6e-6 turn |
| Browser vs PyTorch | max \|Δp\| 5e-5 (the 4-decimal CSV rounding) |
| Turns vs `sava.segment` | identical |

In Chrome on Apple silicon (single-threaded WASM), a 40 ms frame takes about
6 ms, which is 6–7× real time. Native ORT does the same step in 2.3 ms.

Live input is downsampled to 16 kHz by the browser where it supports a 16 kHz
`AudioContext`, and otherwise by a simple box filter in the page. Files are
resampled by the browser's decoder, except 16 kHz WAV, which is read directly.

## Run locally

```bash
cd docs && python3 -m http.server 8000   # http://localhost:8000; localhost may use the mic
```

## Rebuild the model files

```bash
git clone https://github.com/inworld-ai/sava
curl -L https://huggingface.co/inworld/sava/resolve/main/sava.safetensors -o sava.safetensors
uv venv --python 3.12 venv
VIRTUAL_ENV=venv uv pip install torch numpy safetensors soundfile soxr huggingface-hub onnx onnxruntime onnxscript
venv/bin/python tools/export_onnx.py --src sava/src --weights sava.safetensors --out build
venv/bin/python tools/pack_web.py build/sava_step.fp32.onnx build/web --parts 3
cp build/web/*.b64.txt docs/
```

If the part sizes change, update `FILES` in `docs/index.html`.

## License

The SAVA code and weights are Apache-2.0 © Inworld AI; see `LICENSE` and
`NOTICE`, which also describes how the weights were converted. ONNX Runtime
Web is MIT © Microsoft.
