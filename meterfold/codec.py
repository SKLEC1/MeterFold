"""MFC1 stream format and tensor operations shared by compilation and inference."""

import json
import struct
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


class Stream:
    def __init__(self, kind):
        self.header = {"version": 1, "method": kind, "arrays": {}}
        self.data = bytearray()

    def put(self, key, t, bits=32):
        # Per-row symmetric quantization, float32 scales, or direct binary16/32.
        if key in self.header["arrays"] or not t.isfinite().all():
            raise ValueError(f"Duplicate or non-finite tensor: {key}")
        a = t.detach().float().cpu().contiguous().numpy()
        start = len(self.data)
        if bits in [16, 32]:
            self.data.extend(a.astype("<f%d" % (bits // 8)).tobytes())
        else:
            if bits != 8:
                raise ValueError("Expected FP32, FP16 or INT8")
            a = a.reshape(a.shape[0], -1)
            peak = 2 ** (bits - 1) - 1
            d = np.maximum(np.max(np.abs(a), axis=1), 1e-12) / peak
            q = np.clip(np.rint(a / d[:, None]), -peak, peak).astype("i2").ravel()
            self.data.extend(d.astype("<f4").tobytes())
            self.data.extend(q.astype("u1").tobytes())
        self.header["arrays"][key] = [start, len(self.data), list(t.shape), bits]

    def write(self, path):
        b = json.dumps(self.header, separators=(",", ":")).encode("ascii")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(b"MFC1" + struct.pack("<I", len(b)) + b)
            f.write(self.data)
        return path.stat().st_size


def decode(path, device="cuda"):
    with Path(path).open("rb") as f:
        if f.read(4) != b"MFC1":
            raise ValueError("Not a MeterFold camera file")
        meta = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        raw = f.read()
    if meta.get("version") != 1:
        raise ValueError("Unsupported camera version")
    r = {}
    for k, (i, j, s, bits) in meta["arrays"].items():
        if bits not in (8, 16, 32) or not s or min(s) < 1 or i < 0 or j > len(raw):
            raise ValueError(f"Invalid tensor metadata: {k}")
        count = math.prod(s)
        if j - i != count * (bits // 8) + (4 * s[0] if bits == 8 else 0):
            raise ValueError(f"Invalid tensor length: {k}")
        buf = raw[i:j]
        if bits >= 16:
            a = np.frombuffer(buf, "<f%d" % (bits // 8)).astype("f4")
        else:
            d = np.frombuffer(buf, "<f4", count=s[0])
            a = np.frombuffer(buf, "i1", offset=4 * len(d)).astype("i2")
            a = a.reshape(len(d), -1) * d[:, None]
        r[k] = torch.as_tensor(a.reshape(s).copy(), device=device, dtype=torch.float32)
    return r


def front(x, p):
    h = F.max_pool2d(F.conv2d(x.permute(2, 0, 1)[None], p["a"], p["a0"]), 3).relu_()
    h = F.conv2d(h, p["b"], p["b0"]).relu_()
    return F.adaptive_avg_pool2d(h, 5).reshape(32, 25)


def weights(c):
    """Read a PPISP head. The final trunk input is fixed to zero at inference."""
    a, b, z = (c.cnn_encoder[j] for j in [0, 3, 5])
    u, v, t = (c.mlp_trunk[j] for j in [0, 2, 4])
    return dict(
        a=a.weight,
        a0=a.bias,
        b=b.weight,
        b0=b.bias,
        z=z.weight.flatten(1),
        z0=z.bias,
        u=u.weight[:, :-1],
        u0=u.bias,
        v=v.weight,
        v0=v.bias,
        t=t.weight,
        t0=t.bias,
        y=torch.cat((c.exposure_head.weight, c.color_head.weight)),
        y0=torch.cat((c.exposure_head.bias, c.color_head.bias)),
    )


def predict(x, p):
    """Return one exposure and eight color parameters from the decoded head."""
    h = p["c"] @ (front(x, p) - p["m"])
    a = p["stem"] @ h.flatten()
    for k in "uvt":
        h = p[k + "W"] @ a + p[k + "b"]
        if k + "A" in p:
            h = h + p[k + "B"] @ (p[k + "A"] @ a + p[k + "d"]).relu_()
        a = h
    return a
