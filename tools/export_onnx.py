"""Export SAVA's one-frame streaming step to ONNX and check it against PyTorch.

Usage:
  python export_onnx.py --src <sava repo>/src --weights sava.safetensors --out <dir>

Writes <out>/sava_step.fp32.onnx (weights embedded) and verifies that ONNX
Runtime reproduces the PyTorch streaming Session frame by frame on the repo's
tests/fixtures/speech.wav.
"""

import argparse
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wav", default=None)
    args = ap.parse_args()
    sys.path.insert(0, args.src)
    from inworld.sava import audio, checkpoint, modules, streaming
    from inworld.sava import model as model_lib

    from inworld.sava import config as sava_config
    from inworld.sava import mel

    def features(self, pcm):
        # Same as MelFrontend.features, with the windows taken by slicing:
        # the ONNX exporter's unfold lays the windows out wrongly.
        dft, bank = self._bases_on(pcm.device)
        fft, hop = sava_config.MEL_FFT, sava_config.MEL_HOP
        hops = (pcm.shape[1] - fft) // hop + 1
        windows = torch.stack(
            [pcm[:, i * hop:i * hop + fft] for i in range(hops)], dim=1)
        real, imag = torch.matmul(windows.float(), dft).chunk(2, dim=-1)
        log_mel = mel.log_compress(torch.matmul(real * real + imag * imag,
                                                bank))
        return log_mel.reshape(pcm.shape[0], hops // 4, -1)

    mel.MelFrontend.features = features

    model = checkpoint.load(args.weights)
    cfg = model.cfg
    n_trunk = len(model.trunk)
    kinds = list(cfg.layers)

    class Step(torch.nn.Module):
        """One 640-sample frame; every piece of stream state in and out."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pcm, t, prev_speech, frontend, mixer_tail, *rest):
            m = self.m
            rest = list(rest)
            trunk = []
            for kind in kinds:
                if kind == "mamba":
                    trunk.append(modules.MambaState(conv_tail=rest.pop(0),
                                                    ssm=rest.pop(0)))
                else:
                    trunk.append(modules.AttentionState(keys=rest.pop(0),
                                                        values=rest.pop(0),
                                                        offset=t))
            vad = modules.AttentionState(keys=rest.pop(0), values=rest.pop(0),
                                         offset=t)
            turn = modules.AttentionState(keys=rest.pop(0), values=rest.pop(0),
                                          offset=t)
            state = model_lib.StreamState(
                frontend=frontend, mixer=modules.MixerState(tail=mixer_tail),
                trunk=trunk, vad=vad, turn=turn, prev_speech=prev_speech,
                frames=t)
            out, ns = m.step(pcm, state)
            flat = [ns.frontend, ns.mixer.tail]
            for s in ns.trunk:
                if isinstance(s, modules.MambaState):
                    flat += [s.conv_tail, s.ssm]
                else:
                    flat += [s.keys, s.values]
            flat += [ns.vad.keys, ns.vad.values, ns.turn.keys, ns.turn.values]
            # speech (on time), lookahead (judges t-3), turn [4 horizons]
            return (out.speech.reshape(1), out.lookahead.reshape(1),
                    out.turn.reshape(-1), ns.prev_speech, *flat)

    init = model.init_state(1, "cpu", torch.float32)
    state_names, state_vals = ["frontend", "mixer_tail"], [init.frontend,
                                                           init.mixer.tail]
    for i, s in enumerate(init.trunk):
        if isinstance(s, modules.MambaState):
            state_names += [f"t{i}_conv", f"t{i}_ssm"]
            state_vals += [s.conv_tail, s.ssm]
        else:
            state_names += [f"t{i}_k", f"t{i}_v"]
            state_vals += [s.keys, s.values]
    state_names += ["vad_k", "vad_v", "turn_k", "turn_v"]
    state_vals += [init.vad.keys, init.vad.values, init.turn.keys,
                   init.turn.values]

    step = Step(model).eval()
    pcm0 = torch.zeros(1, 640)
    t0 = torch.zeros((), dtype=torch.long)
    ps0 = torch.zeros(1)
    in_names = ["pcm", "t", "prev_speech"] + state_names
    out_names = ["speech", "lookahead", "turn", "prev_speech_out"
                ] + [n + "_out" for n in state_names]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "sava_step.fp32.onnx")
    with torch.inference_mode():
        torch.onnx.export(step, (pcm0, t0, ps0, *state_vals), path,
                          input_names=in_names, output_names=out_names,
                          opset_version=17, dynamo=False,
                          do_constant_folding=True)
    print("exported", path, os.path.getsize(path) / 1e6, "MB")
    with open(os.path.join(args.out, "io.txt"), "w") as f:
        f.write("inputs: " + " ".join(in_names) + "\n")
        for n, v in zip(state_names, state_vals):
            f.write(f"{n} {list(v.shape)} {v.dtype}\n")

    # Parity: ORT step-by-step vs the PyTorch streaming session.
    import onnxruntime as ort
    wav = args.wav or os.path.join(args.src, "..", "tests", "fixtures",
                                   "speech.wav")
    clip = audio.load(wav)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    lag = cfg.lookahead_frames
    frames = -(-clip.size // 640)
    padded = np.zeros((frames + lag) * 640, np.float32)
    padded[:clip.size] = clip
    feeds = {n: v.numpy() for n, v in zip(state_names, state_vals)}
    prev = np.zeros(1, np.float32)
    sp, la, tu = [], [], []
    for i in range(frames + lag):
        feeds.update(pcm=padded[i * 640:(i + 1) * 640][None],
                     t=np.array(i, np.int64), prev_speech=prev)
        outs = sess.run(None, feeds)
        sp.append(outs[0][0])
        la.append(outs[1][0])
        tu.append(outs[2])
        prev = outs[3]
        for n, v in zip(state_names, outs[4:]):
            feeds[n] = v
    la = 1 / (1 + np.exp(-np.array(la)))
    tu = 1 / (1 + np.exp(-np.array(tu)))
    curves = streaming.run(model, clip)
    d_speech = np.abs(la[lag:lag + frames] - curves.speech).max()
    d_turn = np.abs(tu[:frames] - curves.turns).max()
    print(f"frames={frames} max|dspeech|={d_speech:.2e} max|dturn|={d_turn:.2e}")
    np.savez(os.path.join(args.out, "reference_curves.npz"),
             speech=curves.speech, turns=curves.turns)


if __name__ == "__main__":
    main()
