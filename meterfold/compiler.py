"""Image-weighted low-rank allocation and signed activation folding."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .codec import Stream, decode, front, weights


def fold(p):
    # Last pointwise convolution commutes with averaging. Fold into 25 blocks.
    p = dict(p)
    z, z0 = p.pop("z").double(), p.pop("z0").double()
    u = p["u"].double().reshape(-1, z.shape[0], 25)
    p["u0"] = (p["u0"].double() + u.sum(2) @ z0).float()
    p["u"] = torch.einsum("ncp,ci->nip", u, z).flatten(1).float()
    return p


def project(p, h, rank):
    # Minimize projected per-cell response errors ||(U-Uhat) C^(1/2)||_F.
    p = fold(p)
    u = p["u"].double().reshape(-1, 32, 25)
    h = h.double()
    m = h.mean((0, 2))[:, None].expand(32, 25).contiguous()
    d = h - m
    C = torch.einsum("bcp,bdp->cd", d, d) / (len(h) * 25)
    I = torch.eye(32, dtype=C.dtype, device=C.device)
    C = C + I * (1e-9 + C.trace() / 32 * 0.0001)
    L = torch.linalg.cholesky(C)
    U = u.permute(0, 2, 1).reshape(-1, 32)
    V = torch.linalg.svd(U @ L, full_matrices=False).Vh[:rank] @ torch.linalg.inv(L)
    V = V / V.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Uhat = torch.linalg.solve(V @ C @ V.T, V @ C @ U.T).T
    p["c"] = V.float()
    p["m"] = m.float()
    p["u0"] = (p["u0"].double() + u.flatten(1) @ m.flatten()).float()
    p["u"] = Uhat.reshape(-1, 25, rank).transpose(1, 2).flatten(1).contiguous().float()
    return p


def qdq(t, b=8):
    if b == 32:
        return t.float()
    if b == 16:
        return t.half().float()
    peak = 2 ** (b - 1) - 1
    s = t.abs().flatten(1).amax(1).clamp_min(1e-12) / peak
    s = s.reshape((-1,) + (1,) * (t.ndim - 1))
    return (t / s).round().clamp(-peak, peak) * s


def eye(c):
    return torch.eye(len(c), device=c.device, dtype=c.dtype)


def root(c, eps):
    return torch.linalg.cholesky(c + (c.trace() / len(c) * eps + 1.0e-14) * eye(c))


def metric(w, i, x, y):
    # Evaluate the actual camera pipeline on a uniformly sampled patch grid (preserves radial variation).
    h, g = x.shape[:2]
    x = x[(h % 10) // 2 :: 10, (g % 10) // 2 :: 10].contiguous()
    dx = torch.eye(9, device=x.device) * 0.001
    H = []
    for dv in dx:
        a = w.display(x, i, y + dv).clamp(0, 1)
        b = w.display(x, i, y - dv).clamp(0, 1)
        H.append(((a - b) * 500).flatten())
    H = torch.stack(H).double()
    return H @ H.T / H.shape[1]


def tangent(p, h, ms):
    """Propagate the nine-control display metric through each active ReLU path."""
    a = h.flatten(1)
    acts = {}
    jac = {}
    for k in "uvt":
        a = F.linear(a, p[k], p[k + "0"])
        acts[k] = a
        a = a.relu()
    ids = [j for j, _ in ms]
    M = torch.stack([r for _, r in ms])
    J = p["y"][None].double()
    for k in "tvu":
        J = J * (acts[k][ids, None, :] > 0)
        jac[k] = (J.mT @ M @ J).mean(0)
        J = J @ p[k].double()
    return acts, jac


def decompose(W, x, A, r, reg=0.005):
    x = x.double()
    x = x - x.mean(0)
    C = x.T @ x / len(x)
    L = root(C, reg)
    R = root(A, 0.01).T
    u, s, v = torch.linalg.svd(R @ W.double() @ L, full_matrices=False)
    a = torch.linalg.solve(R, u[:, :r]) * s[:r].sqrt()[None]
    b = torch.linalg.solve(L.T, v[:r].T).T * s[:r].sqrt()[:, None]
    # Stabilize the quantization step on the synthesis side by energy equilibration.
    eq = a.square().sum(0).sqrt().clamp_min(1e-12)
    return (a / eq[None]).float(), (b * eq[:, None]).float()


def compress(p, h, ms, ranks, c=5, bits=8):
    z = project(p, h, c)
    x = (z["c"] @ (h - z["m"])).flatten(1)
    target, J = tangent(z, x, ms)
    bmap = {"c": 16, "m": 16, "a": 16, "a0": 16, "b": 16, "b0": 16, "y": 16, "y0": 16}
    out = {k: qdq(z[k], v) for k, v in bmap.items()}
    actual = (out["c"] @ (h - out["m"])).flatten(1)
    for k in "uvt":
        a, b = decompose(z[k], x, J[k], ranks["uvt".index(k)])
        a, b = qdq(a, bits), qdq(b, bits)
        out[k + "L"] = a
        out[k + "R"] = b
        bmap[k + "L"] = bits
        bmap[k + "R"] = bits
        bmap[k + "0"] = 16
        raw = (actual @ b.T) @ a.T
        bias = (target[k] - raw).mean(0)
        out[k + "0"] = qdq(bias, 16)
        x = target[k].relu()
        actual = (raw + out[k + "0"]).relu()
    return out, bmap


def mix_pool(h, count=256):
    seed = torch.Generator(device=h.device)
    seed.manual_seed(2143)

    def r(n, *shape):
        return torch.randint(n, shape, generator=seed, device=h.device)

    def draw():
        return h[r(len(h), count)]

    # Keep the metering grid coherent along one axis; inject strips at random offsets.
    x = torch.arange(5, device=h.device)
    u, v = torch.meshgrid(x, x, indexing="ij")
    m = torch.where(r(2, count, 1) > 0, u.flatten()[None], v.flatten()[None])
    rst = (m < r(4, count, 1) + 1)[:, None, :]
    band = draw().reshape(count, 32, 5, 5)
    a, b = r(3, count, 1, 1) - 1, r(3, count, 1, 1) - 1
    ids = ((u + a).clamp(0, 4) * 5 + (v + b).clamp(0, 4)).reshape(count, 1, 25)
    alternate = band.reshape(count, 32, 25).gather(2, ids.expand(-1, 32, -1))
    mixed = torch.where(rst, draw(), alternate)
    return torch.cat([h.repeat(max(1, count // len(h)), 1, 1), mixed])


def augment(h, m):
    h = mix_pool(h)
    # Estimate camera metric on real inputs only; use aggregated metric across all gate patterns.
    z = torch.stack([s for _, s in m]).mean(0)
    return h, [(j, z) for j in np.linspace(0, len(h) - 1, min(len(h), 96), dtype=int)]


def teachers(p, h):
    x = (p["z"] @ h + p["z0"][:, None]).flatten(1)
    a = {}
    for k in "uvt":
        a[k] = F.linear(x, p[k], p[k + "0"])
        x = a[k].relu()
    a["y"] = F.linear(x, p["y"], p["y0"])
    return a


def refit_factors(out, h, target, reg=0.02):
    # Correct sensitivities at the *deployed* features, in 9D before ISP.
    hs = (out["c"] @ (h - out["m"])).flatten(1)
    X = hs
    for k in "uvt":
        b, a = out[k + "R"], out[k + "L"]
        x = (X @ b.T).double()
        x = x - x.mean(0)
        t = target[k].double()
        c = x.T @ x / len(x)
        L = c.trace() / len(c) * reg + 1.0e-12
        m = torch.linalg.solve(
            c + eye(c) * L, x.T @ (t - t.mean(0)) / len(x) + a.double().T * L
        ).T.float()
        out[k + "L"] = qdq(m, 8)
        z = (X @ b.T) @ out[k + "L"].T
        out[k + "0"] = qdq((target[k] - z).mean(0), 16)
        X = (z + out[k + "0"]).relu()
    return out


def split_budget(p, h, ms, r, c=5):
    """Allocate a total of 3r singular directions across the three hidden layers."""
    z = project(p, h, c)
    x = (z["c"] @ (h - z["m"])).flatten(1)
    target, J = tangent(z, x, ms)
    energy = []
    for k in "uvt":
        f = x.double() - x.double().mean(0)
        S = J[k]
        L = root(f.T @ f / len(x), 0.005)
        R = root(S, 0.01).T
        M = R @ z[k].double() @ L
        energy.append(torch.linalg.svdvals(M).square())
        x = target[k].relu()
    T = torch.stack([x[: min(map(len, energy))] for x in energy])
    # Fix two dimensions per layer; choose the remaining dimensions by predicted energy.
    T[:, :2] = float("inf")
    return torch.bincount(
        torch.topk(T.flatten(), 3 * r).indices // T.shape[1], minlength=3
    ).tolist()


def evenly(arr, N):
    return [arr[j] for j in np.linspace(0, len(arr) - 1, min(len(arr), N), dtype=int)]


def setup_w(w, nmax=48):
    train = w.groups["train"]
    ids = evenly(train, nmax)
    for i in range(len(w.sensors)):
        if not any(w.sid(n) == i for n in ids):
            ids.append(next(n for n in train if w.sid(n) == i))
    return {n: w.raw(n) for n in ids}


def loops(p):
    for k, n in zip("uvt", ("vR", "tR", "y")):
        yield k, p[k + "L"], p[k + "0"], p[n]


def trace(p, h):
    x = (p["c"] @ (h - p["m"])).flatten(1) @ p["uR"].T
    full = []
    for k, L, b, O in loops(p):
        a = x @ L.T + b
        x = a.relu() @ O.T
        full.append((a, x))
    return full


def merge(p, bm, H, keep=128):
    """Absorb each affine contribution and refit it at the decoded inputs."""
    out = {}
    bits = {}

    def save(k, x, b):
        f = qdq(x, b)
        out[k] = f
        bits[k] = b
        return f

    for k in ("a", "a0", "b", "b0", "c"):
        out[k] = p[k]
        bits[k] = bm[k]
    save("m", p["m"][:, :1], 16)
    z = (p["c"] @ (H - p["m"])).flatten(1) @ save("stem", p["uR"], 8).T
    stat = []
    full = trace(p, H)
    for i, (k, L, b, O) in enumerate(loops(p)):
        a, target = full[i]
        # ReLU(u)=u+ReLU(-u). Keep the lower-energy of the two non-affine tails.
        side = a.relu().square().sum(0) > (-a).relu().square().sum(0)
        s = 1 - 2 * side.float()
        residual = (a * s).relu()
        energy = residual.square().sum(0) * O.square().sum(0)
        alive = energy > 0
        stat.append([int(side.sum()), int(alive.sum())])
        n = min(int(alive.sum()), keep)
        q = energy.topk(n).indices
        # All 128 channels, even those without a retained hinge, inform the signed affine part.
        init = O[:, side].double() @ L[side].double()
        if n:
            A = save(k + "A", s[q, None] * L[q], 8)
            d = save(k + "d", s[q] * b[q], 16)
            B = save(k + "B", O[:, q], 16 if k == "t" else 8)
            r = (z @ A.T + d).relu() @ B.T
        else:
            r = z.new_zeros(len(z), len(O))
        y = (target - r).double()
        ctr = z.double() - z.double().mean(0)
        cov = ctr.T @ ctr / len(ctr)
        reg = cov.trace() / len(cov) * 0.006 + 1.0e-12
        init = torch.linalg.solve(
            cov + reg * eye(cov), ctr.T @ (y - y.mean(0)) / len(ctr) + reg * init.T
        ).T
        T = save(k + "W", init.float(), 16)
        y0 = p["y0"] if k == "t" else 0.0
        shift = save(k + "b", (target - r - z @ T.T).mean(0) + y0, 16)
        z = z @ T.T + r + shift
    return out, bits, stat


class Calibration:
    def __init__(self, isp, names, index, render):
        self.groups = {"train": list(names)}
        if not self.groups["train"] or len(set(names)) != len(self.groups["train"]):
            raise ValueError("provide unique calibration poses")
        self.isp = isp
        self.sensors = tuple(range(len(isp.controllers)))
        self.index = index
        self.render = render
        if {self.sid(v) for v in self.groups["train"]} != set(self.sensors):
            raise ValueError("each sensor must have a calibration pose")

    def sid(self, name):
        return int(self.index[name])

    def raw(self, name):
        x = self.render(name)
        if (
            x.ndim != 3
            or x.shape[-1] != 3
            or x.dtype != torch.float32
            or not x.is_cuda
            or min(x.shape[:2]) < 3
        ):
            raise ValueError("render must return HxWx3 float32 CUDA linear RGB")
        return x.contiguous()

    def display(self, x, i, p):
        from ppisp import ppisp_apply

        return ppisp_apply(
            p[:1].contiguous(),
            self.isp.vignetting_params,
            p[1:].reshape(1, 8).contiguous(),
            self.isp.crf_params,
            x.contiguous(),
            None,
            x.shape[1],
            x.shape[0],
            i,
            0,
        )

    def teacher(self, x, i):
        exp, color = self.isp.controllers[i](x)
        return torch.cat((exp.reshape(1), color))


@torch.no_grad()
def compile_camera(isp, names, sensor_index, renderer, output_dir, rank=12):
    """Write stable.mfc once and return (path, metadata).

    Supply a fitted PPISP in eval mode, unique training frame names, a
    frame-to-sensor mapping, and a callable that renders linear HWC RGB.
    The renderer is called only on the sampled training camera poses.
    """
    if isp.training:
        raise ValueError("Use isp.eval() before compiling")
    if rank not in (6, 12, 20):
        raise ValueError("Supported mean ranks: 6, 12, 20")
    path = Path(output_dir) / "stable.mfc"
    if path.exists():
        raise FileExistsError(path)
    w = Calibration(isp, list(names), sensor_index, renderer)
    stream = Stream("stable")
    stream.put("vign", isp.vignetting_params)
    stream.put("crf", isp.crf_params)
    cache = setup_w(w)
    ids = list(cache)
    ranks, activity = [], []
    for i, controller in enumerate(isp.controllers):
        p = weights(controller)
        if (
            p["b"].shape[0] != 32
            or p["u"].shape[1] != 25 * p["z"].shape[0]
            or p["y"].shape[0] != 9
            or controller.cnn_encoder[1].kernel_size not in (3, (3, 3))
        ):
            raise ValueError(
                "Expected the default PPISP controller with 3x pooling and a 5x5 grid"
            )
        # Measure the actual display response before augmenting calibration features.
        h = torch.stack([front(cache[n], p) for n in ids])
        measured = [
            (j, metric(w, i, cache[ids[j]], w.teacher(cache[ids[j]], i)))
            for j in evenly(range(len(ids)), 9)
        ]
        grids, metrics = augment(h, measured)
        target = teachers(p, grids)
        allocation = split_budget(p, grids, metrics, rank)
        factors, precision = compress(p, grids, metrics, allocation)
        factors = refit_factors(factors, grids, target)
        head, bits, stats = merge(factors, precision, grids)
        ranks.append(allocation)
        activity.append(stats)
        for key, t in head.items():
            stream.put(f"{i}:{key}", t, bits[key])
    size = stream.write(path)
    decode(path)  # Include reloading the delivered stream, as in the evaluation.
    return path, dict(
        sizes={"stable": size}, ranks={"stable": ranks}, activity={"stable": activity}
    )
