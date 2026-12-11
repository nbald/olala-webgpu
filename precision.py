"""Calibration profiles for routed experts. Fixed projections keep the MLX recipe."""

from array import array
from functools import lru_cache
from pathlib import Path
from threading import Lock
import argparse
import fcntl
import json
import struct
import sys

from model_store import remote_range, DIRECTORY, REV

BASE = "b40f8165ee2254c18601220e19842600c6d91794"
URL = f"https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/{BASE}"
SIZE = 13579677592
HEADER = None
LOCK = Lock()
SOURCE_DIGITS = struct.Struct("<I")
FLOAT = struct.Struct("<f")


@lru_cache(maxsize=65536)
def bf16(bits):
    return FLOAT.unpack(SOURCE_DIGITS.pack(bits << 16))[0]


def quantize(raw):
    values = array("H")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    packed = bytearray(len(values))
    scales, biases = array("H"), array("H")
    for start in range(0, len(values), 64):
        group = [bf16(x) for x in values[start : start + 64]]
        lo, hi = min(group), max(group)
        bias = SOURCE_DIGITS.unpack(FLOAT.pack(lo))[0] >> 16
        bits = SOURCE_DIGITS.unpack(FLOAT.pack((hi - lo) / 255))[0]
        scale = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        scales.append(scale)
        biases.append(bias)
        if scale:
            inv = 1 / bf16(scale)
            packed[start : start + 64] = bytes(
                min(255, max(0, round((v - lo) * inv))) for v in group
            )
    if sys.byteorder != "little":
        scales.byteswap()
        biases.byteswap()
    return bytes(packed) + scales.tobytes() + biases.tobytes()


def q8_expert(layer, expert):
    # Serialized materialization is rare and permits a bounded on-disk origin cache.
    global HEADER
    directory = DIRECTORY / ("q8-g64-v1-" + BASE)
    directory.mkdir(exist_ok=True)
    path = directory / f"{layer}-{expert}.pack"
    with LOCK, (directory / ".quantize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file() and path.stat().st_size == 626688:
            path.touch()
            return path.read_bytes()

        def fetch(a, n):
            return remote_range(a, n, root=URL, total=SIZE)

        if HEADER is None:
            length = struct.unpack("<Q", fetch(0, 8))[0]
            HEADER = 8 + length, json.loads(fetch(8, length))
        base, header = HEADER
        pieces = []
        for name in ("experts", "output_experts"):
            spec = header[f"model.layers.{layer}.mlp.experts.{name}.weight"]
            a, b = spec["data_offsets"]
            per = (b - a) // 256
            if spec["dtype"] != "BF16" or per != 768 * 384 * 2:
                raise ValueError("Unexpected expert shape")
            pieces.append(quantize(fetch(base + a + expert * per, per)))
        result = b"".join(pieces)
        temp = path.with_suffix(".part")
        temp.write_bytes(result)
        temp.replace(path)
        files = sorted(directory.glob("*.pack"), key=lambda p: p.stat().st_mtime)
        for old in files[:-200]:
            old.unlink(missing_ok=True)
        return result


def load_profile(path):
    data = json.loads(Path(path).read_text())
    layers = data.get("q8_layers", [])
    experts = data.get("q8_experts", {})
    selected = set()
    for layer in layers:
        if type(layer) is not int or not 0 <= layer < 36:
            raise ValueError("Couche Q8 invalide")
        selected.update(layer * 256 + i for i in range(256))
    for key, ids in experts.items():
        layer = int(key)
        if not 0 <= layer < 36 or any(
            type(i) is not int or not 0 <= i < 256 for i in ids
        ):
            raise ValueError("Expert Q8 invalide")
        selected.update(layer * 256 + i for i in ids)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Promouvoir en Q8 les experts dépassant le seuil L2 sur au moins un rapport BF16."
    )
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--threshold", type=float, default=0.04)
    args = parser.parse_args()
    selected = {}
    for path in args.reports:
        report = json.loads(path.read_text())
        if (
            report["baseRevision"] != BASE
            or report.get("mlxRevision") != REV
            or not report.get("quality")
        ):
            parser.error(f"Rapport BF16 incompatible: {path}")
        layer = str(report["layer"])
        chosen = selected.setdefault(layer, set())
        chosen.update(
            e["id"]
            for e in report["quality"]["experts"]
            if e["relativeL2"] > args.threshold
        )
    print(
        json.dumps(
            {
                "q8_layers": [],
                "q8_experts": {layer: sorted(ids) for layer, ids in selected.items()},
                "relative_l2_threshold": args.threshold,
                "reports": [p.name for p in args.reports],
            },
            indent=2,
        )
    )
