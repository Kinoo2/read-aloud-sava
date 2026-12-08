"""Pack the fp32 ONNX step for the browser.

The released weights are bf16, so every weight initializer is exactly
representable in bf16. Those go to an external bf16 file (half the bytes),
split into base64 text parts under the artifact host's per-file limit; the page widens
them back to fp32 (a 16-bit shift, exact) and hands them to ONNX Runtime as
the model's external data "sava.weights". Initializers that are not bf16-exact
(the mel DFT basis and filterbank, folded constants) stay embedded in fp32.

Usage: python pack_web.py <in.fp32.onnx> <out dir> [--parts 3]
Also writes <out dir>/../check/sava.weights (fp32) to verify with onnxruntime.
"""

import json
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

src, out = sys.argv[1], sys.argv[2]
parts = int(sys.argv[sys.argv.index("--parts") + 1]) if "--parts" in sys.argv else 2
os.makedirs(out, exist_ok=True)
m = onnx.load(src)
LOCATION = "sava.weights"
chunks, offset = [], 0  # offset in bf16 bytes
kept, moved = 0, 0
for init in m.graph.initializer:
    if init.data_type != onnx.TensorProto.FLOAT:
        continue
    arr = numpy_helper.to_array(init).astype(np.float32)
    if arr.size < 256:
        continue
    bits = arr.reshape(-1).view(np.uint32)
    bf = (bits >> 16).astype(np.uint16)
    if not np.array_equal(bf.astype(np.uint32) << 16, bits):
        kept += arr.nbytes
        continue
    pad = (-offset) % 64
    if pad:
        chunks.append(np.zeros(pad // 2, np.uint16))
        offset += pad
    chunks.append(bf)
    dims = list(init.dims)
    name = init.name
    init.Clear()
    init.name = name
    init.dims.extend(dims)
    init.data_type = onnx.TensorProto.FLOAT
    init.data_location = onnx.TensorProto.EXTERNAL
    for k, v in (("location", LOCATION), ("offset", str(offset * 2)),
                 ("length", str(bf.size * 4))):
        e = init.external_data.add()
        e.key, e.value = k, v
    offset += bf.nbytes
    moved += bf.size
blob = np.concatenate(chunks).tobytes()
onnx.save_model(m, os.path.join(out, "sava_step.onnx"))
size = len(blob)
step = -(-size // parts)
step += (-step) % 64
# The artifact host serves only web file types, so every binary ships as
# base64 text; the page decodes it back to the exact bytes.
import base64
names = []
for i in range(parts):
    name = f"sava.weights.bf16.{i}.b64.txt"
    with open(os.path.join(out, name), "wb") as f:
        f.write(base64.b64encode(blob[i * step:(i + 1) * step]))
    names.append([name, os.path.getsize(os.path.join(out, name))])
with open(os.path.join(out, "sava_step.onnx"), "rb") as f:
    onnx_b64 = base64.b64encode(f.read())
with open(os.path.join(out, "sava_step.onnx.b64.txt"), "wb") as f:
    f.write(onnx_b64)
with open(os.path.join(out, "manifest.json"), "w") as f:
    json.dump({"model": ["sava_step.onnx.b64.txt", len(onnx_b64)],
               "location": LOCATION, "bf16_parts": names, "bf16_bytes": size},
              f, indent=1)
check = os.path.join(out, "..", "check")
os.makedirs(check, exist_ok=True)
wide = (np.frombuffer(blob, np.uint16).astype(np.uint32) << 16).tobytes()
with open(os.path.join(check, LOCATION), "wb") as f:
    f.write(wide)
os.replace(os.path.join(out, "sava_step.onnx"), os.path.join(out, "sava_step.onnx"))
onnx.save_model(m, os.path.join(check, "sava_step.onnx"))
print(f"moved {moved/1e6:.2f}M params to bf16 ({size/1e6:.1f} MB in {parts} parts), "
      f"kept {kept/1e6:.2f} MB fp32 embedded; onnx "
      f"{os.path.getsize(os.path.join(out, 'sava_step.onnx'))/1e6:.2f} MB")
