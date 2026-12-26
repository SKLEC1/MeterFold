"""Minimal inference side of a MeterFold file. No dataset, checkpoints or project paths.

Use with an existing PyTorch + PPISP CUDA installation (same API as the compiled model).
The inputs are H,W,3 linear RGB float32 tensors from the scene and an integer sensor index.
"""

from pathlib import Path
import torch
from .codec import decode, predict


class Meter:
    """Decode a camera once; call it for each new linear RGB rendering."""

    def __init__(self, path, device="cuda"):
        d = decode(Path(path), device=device)
        self.crf, self.vign = d.pop("crf"), d.pop("vign")
        if len(self.crf) != len(self.vign) or not len(self.crf):
            raise ValueError("inconsistent camera metadata")
        self.camera = []
        for i in range(len(self.crf)):
            z = {k.split(":", 1)[1]: v for k, v in d.items() if k.startswith(str(i) + ":")}
            if not z:
                raise ValueError("missing camera controller")
            self.camera.append(z)

    @torch.no_grad()
    def controls(self, x, sensor=0):
        """Predict the nine pre-ISP parameters. Also works on CPU for inspection."""
        if not (0 <= sensor < len(self.camera)):
            raise IndexError("sensor index")
        if (
            x.ndim != 3
            or x.shape[-1] != 3
            or x.dtype != torch.float32
            or x.device != self.crf.device
            or min(x.shape[:2]) < 3
        ):
            raise ValueError("expected HxWx3 float32 on the same device")
        return predict(x.contiguous(), self.camera[sensor])

    @torch.no_grad()
    def __call__(self, x, sensor=0):
        """Apply the stored response and the predicted exposure and color."""
        from ppisp import ppisp_apply

        if not x.is_cuda:
            raise ValueError("Full camera rendering requires CUDA")
        x = x.contiguous()
        y = self.controls(x, sensor)
        return ppisp_apply(
            y[:1].contiguous(),
            self.vign,
            y[1:].reshape(1, 8).contiguous(),
            self.crf,
            x,
            None,
            x.shape[1],
            x.shape[0],
            sensor,
            0,
        )
