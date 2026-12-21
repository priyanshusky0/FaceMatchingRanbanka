"""Halve the AdaFace download for the web page: weights are stored as 16-bit numbers and widened back to 32-bit on load.

    pip install onnx && python scripts/shrink_adaface.py     # models/adaface_ir_18.onnx -> web/models/adaface/00 ... 11

The file is cut into 4 MiB pieces so that the page can retry or resume a single piece on a weak connection.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "adaface_ir_18.onnx"
m = onnx.load(str(src))
casts = []
for t in m.graph.initializer:
    a = numpy_helper.to_array(t)
    if t.data_type != TensorProto.FLOAT or a.size < 1024 or np.abs(a).max() > 65000:
        continue
    name = t.name
    t.CopyFrom(numpy_helper.from_array(a.astype(np.float16), name + "_half"))
    casts.append(helper.make_node("Cast", [name + "_half"], [name], to=TensorProto.FLOAT, name=name + "_widen"))
nodes = list(m.graph.node)
del m.graph.node[:]
m.graph.node.extend(casts + nodes)
old_inputs = [i for i in m.graph.input if i.name in {c.output[0] for c in casts}]   # some exporters list weights as inputs
for i in old_inputs:
    m.graph.input.remove(i)
onnx.checker.check_model(m)
data, step = m.SerializeToString(), 4 * 1024 * 1024
out = ROOT / "web" / "models" / "adaface"
out.mkdir(parents=True, exist_ok=True)
pieces = [data[i:i + step] for i in range(0, len(data), step)]
for i, piece in enumerate(pieces):
    (out / f"{i:02d}").write_bytes(piece)
print(f"{len(pieces)} pieces, {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}  (copy these into web/engine.js)")
