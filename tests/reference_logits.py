"""CPU oracle for the pinned Olala MLX model (NumPy for QA only).

Run with OPENBLAS_NUM_THREADS=2. Optionally pass a binary little-endian float32
dump of the 151936 GPU logits, then a comma-separated list of input token IDs.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_store import ChatWeights
import numpy as np


class Reference:
    def __init__(self):
        self.store = ChatWeights()
        self.states = {}

    def tensor(self, key, idx=None):
        t = self.store.header[key]
        a, b = t["data_offsets"]
        shape = t["shape"]
        if idx is not None:
            span = (b - a) // shape[0]
            a += idx * span
            b = a + span
            shape = shape[1:]
        import os

        data = os.pread(self.store.fd, b - a, self.store.base + a)
        typ = {"U32": "<u4", "F32": "<f4", "BF16": "<u2"}[t["dtype"]]
        x = np.frombuffer(data, typ).reshape(shape)
        if t["dtype"] == "BF16":
            return (x.astype(np.uint32) << 16).view(np.float32)
        return x

    def mv(self, key, x, idx=None):
        w = self.tensor(key + ".weight", idx)
        if w.dtype == np.float32:
            return w @ x
        bits = 8 if idx is None else 4
        a = self.tensor(key + ".scales", idx)
        b = self.tensor(key + ".biases", idx)
        y = np.empty(w.shape[0], np.float32)
        groupsize = 64 if bits == 8 else 32
        # Chunk rows, including the output head, to bound temporary memory.
        for i in range(0, y.size, 1024):
            rows = w[i : i + 1024]
            n = len(rows)
            quant = (
                (rows[:, :, None] >> np.arange(0, 32, bits, dtype=np.uint32))
                & ((1 << bits) - 1)
            ).astype(np.float32)
            deq = (
                quant.reshape(n, -1, groupsize) * a[i : i + n, :, None]
                + b[i : i + n, :, None]
            )
            y[i : i + n] = deq.reshape(n, -1) @ x
        return y

    def geo(self, x, update, key, layer):
        r = np.linalg.norm(x)
        tang = update - x * (x @ update) / (r * r)
        n = max(np.linalg.norm(tang), 1e-8)
        angle = min(
            np.pi / 4,
            (
                min(np.pi / 4, n / r) * self.tensor(key + ".scale").item()
                + self.tensor(key + ".bias").item()
            )
            / (layer + 1),
        )
        return (x * np.cos(angle) + tang * np.sin(angle) * r / n).astype(np.float32)

    def mamba(self, y, p):
        h, r, n, d = 48, 4, 128, 64
        s, prev_k, prev_x, phase = self.states.get(
            p,
            (
                np.zeros((h, d, n), np.float32),
                np.zeros((h, r, n), np.float32),
                np.zeros((h, d), np.float32),
                np.zeros((h, 32), np.float32),
            ),
        )
        static = y[:6288].reshape(h, 131)
        z = static[:, :64]
        x = static[:, 64:128]
        dt = np.logaddexp(0, static[:, 128] + self.tensor(p + "dt_bias"))
        alpha = np.exp(-np.maximum(np.logaddexp(0, static[:, 129]), 0.0001) * dt)
        trap = 1 / (1 + np.exp(-static[:, 130]))
        gamma = trap * dt
        beta = (1 - trap) * dt * alpha
        phase = phase + np.pi * np.tanh(y[7312:])[None, :] * dt[:, None]
        phase -= 2 * np.pi * np.rint(phase / (2 * np.pi))

        def norm_rotate(block, name):
            v = block.reshape(r, n)
            v = (
                v
                / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + 1e-6)
                * (1 + self.tensor(p + name + "_norm.norm.weight"))
            )
            v = v + self.tensor(p + name + "_bias")
            a = v[:, :, :32].copy()
            b = v[:, :, 64:96].copy()
            c = np.cos(phase)[:, None, :]
            sine = np.sin(phase)[:, None, :]
            v[:, :, :32] = a * c - b * sine
            v[:, :, 64:96] = a * sine + b * c
            return v

        k = norm_rotate(y[6288:6800], "B")
        q = norm_rotate(y[6800:7312], "C")
        px = self.tensor(p + "in_proj_mimo_x")
        val = x[:, None, :] * px
        old = prev_x[:, None, :] * px
        s = (
            alpha[:, None, None] * s
            + beta[:, None, None] * (old.transpose(0, 2, 1) @ prev_k)
            + gamma[:, None, None] * (val.transpose(0, 2, 1) @ k)
        )
        g = z[:, None, :] * self.tensor(p + "in_proj_mimo_z")
        gate = (g / (1 + np.exp(-g))) * self.tensor(p + "out_proj_mimo")
        out = np.sum(
            gate
            * (val * self.tensor(p + "D")[:, None, None] + q @ s.transpose(0, 2, 1)),
            axis=1,
        )
        self.states[p] = (s, k, x, phase)
        return out.ravel()

    def attention(self, y, x, p, pos):
        sm = self.mv(p + "in_proj_small", x)
        q = y[:6144].reshape(48, 128)
        k = sm[:48].reshape(12, 4) @ y[6144:6656].reshape(4, 128) / 4
        v = sm[48:96].reshape(12, 4) @ y[6656:7168].reshape(4, 128) / 4
        keys, vals, pk, pv = self.states.get(p, ([], [], k, v))

        def sig(t):
            return 1 / (1 + np.exp(-t))

        self.states[p] = keys, vals, k, v
        sk = sig(sm[96:108, None])
        sv = sig(sm[108:120, None])
        k = pk * sk + k * (1 - sk)
        v = pv * sv + v * (1 - sv)

        def rms(a, name):
            return (
                a
                / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-6)
                * (1 + self.tensor(p + name + "_norm.norm.weight"))
            )

        keys.append(rms(k, "k"))
        vals.append(v)
        q = rms(q, "q") * (np.log(pos + 1) * self.tensor(p + "softmax_scaler"))[:, None]
        scores = np.einsum("hgd,thd->hgt", q.reshape(12, 4, 128), np.stack(keys)) / 128
        scores = 150 * np.tanh(scores / 150)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        o = np.einsum(
            "hgt,thd->hgd", probs / probs.sum(axis=-1, keepdims=True), np.stack(vals)
        )
        mixed = (o[:, :3] - sig(sm[120:, None, None]) * o[:, 3:]).ravel()
        gate = y[7168:] + 1.15
        return (mixed * gate * sig(gate)).astype(np.float32)

    def token(self, t, pos, last):
        emb = np.frombuffer(self.store.matrix("model.embedding", t, 1), np.uint8)
        sc = (emb[1536:].view("<u2").astype(np.uint32) << 16).view(np.float32)
        x = (emb[:1536].reshape(24, 64) * sc[:24, None] + sc[24:, None]).ravel()
        x /= np.linalg.norm(x)
        for layer in range(36):
            p = f"model.layers.{layer}."
            m = p + "mixer."
            y = self.mv(m + "in_proj", x)
            y = self.attention(y, x, m, pos) if len(y) == 11776 else self.mamba(y, m)
            x = self.geo(x, self.mv(p + "mixer_proj", y), p + "geodesic_mixer", layer)
            mlp = p + "mlp."
            scores = 1 / (1 + np.exp(-self.mv(mlp + "moe_gate", x)))
            selected = np.argsort(
                -(scores + self.tensor(mlp + "expert_bias")), kind="stable"
            )[:6]
            weights = scores[selected]
            weights = 2.45 * weights / weights.sum()
            h = self.mv(mlp + "in_cat", x)
            mix = np.zeros(384, np.float32)
            for w, i in zip(weights, selected):
                z = self.mv(mlp + "experts.experts", h[:384], i)
                mix += w * self.mv(
                    mlp + "experts.output_experts", np.maximum(z, 0) ** 2, i
                )
            y = self.mv(
                mlp + "out_cat", np.concatenate([mix, np.maximum(h[384:], 0) ** 2])
            )
            x = self.geo(x, y, p + "geodesic_mlp", layer)
        return self.mv("lm_head", x) if last else None


if __name__ == "__main__":
    model = Reference()
    ids = (
        [int(value) for value in sys.argv[2].split(",")]
        if len(sys.argv) > 2
        else [151643, 151644]
    )
    for pos, token in enumerate(ids):
        logits = model.token(token, pos, pos + 1 == len(ids))
    print("CPU top-1:", logits.argmax())
    if len(sys.argv) > 1:
        gpu = np.fromfile(sys.argv[1], "<f4")
        error = np.linalg.norm(gpu - logits) / np.linalg.norm(logits)
        print("GPU top-1:", gpu.argmax(), "relative L2:", float(error))
        assert (
            gpu.shape == logits.shape
            and gpu.argmax() == logits.argmax()
            and error < 1e-3
        )
