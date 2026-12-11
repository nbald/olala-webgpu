"""Immutable, range-readable MLX checkpoint used by the browser chat."""

from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from threading import Lock, local
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
    getproxies,
    urlopen,
)
import fcntl
import hashlib
import json
import os
import struct
import tempfile
import time

from host_memory import ram_memory

REV = "9878ae6397873e31547cde7e6daef5e7e3eb381b"
ROOT_URL = (
    f"https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/resolve/{REV}/q4e8"
)
SIZE = 4868688892
DIGEST = "0dae42c4aa07aacd591e6a477bdedf2af4c08291f5b2a65b1e66116ab9461a3b"
DIRECTORY = Path(
    os.environ.get(
        "OLALA_MODEL_DIR", Path(tempfile.gettempdir()) / f"olala-q4e8-{os.getuid()}"
    )
)
MODEL = DIRECTORY / f"{REV}.safetensors"


class CaptureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Reuse an unrestricted signed CDN URL and a TLS connection per I/O worker.
# Some networks use a proxy or an endpoint that signs each Range separately;
# the original Hub request remains the fallback in both cases.
_signed = {}
_signed_lock = Lock()
_connections = local()
_https_proxy = getproxies().get("https") or getproxies().get("all")


def signed_checkpoint(root):
    with _signed_lock:
        now = time.monotonic()
        url, deadline = _signed.get(root, (None, 0))
        if now >= deadline:
            url = None
            try:
                query = Request(
                    root + "/model.safetensors?download=true", method="HEAD"
                )
                with build_opener(CaptureRedirect()).open(query, timeout=15):
                    pass
            except HTTPError as err:
                with err:
                    dest = err.headers.get("Location", "")
                    if (
                        err.code in (301, 302, 303, 307)
                        and urlsplit(dest).scheme == "https"
                    ):
                        url = dest
            except OSError:
                pass
            _signed[root] = url, now + (900 if url else 30)
        return url


def verified_bytes(response, start, size, total):
    if (
        response.status != 206
        or response.headers.get("Content-Range")
        != f"bytes {start}-{start + size - 1}/{total}"
    ):
        raise OSError("Unexpected HTTP range")
    data = response.read(size + 1)
    if len(data) != size:
        raise OSError("Truncated weight range")
    return data


def remote_range(start, size, root=ROOT_URL, total=SIZE):
    end = start + size - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    url = None if _https_proxy else signed_checkpoint(root)
    if url:
        cdn = urlsplit(url)
        conn = getattr(_connections, "http", None)
        if not conn or conn.host != cdn.hostname:
            if conn:
                conn.close()
            conn = _connections.http = HTTPSConnection(
                cdn.hostname, port=cdn.port, timeout=90
            )
        # Reconnect immediately if the CDN discarded an idle connection.
        for attempt in range(2):
            try:
                conn.request("GET", cdn.path + "?" + cdn.query, headers=headers)
                with conn.getresponse() as response:
                    if response.status in (401, 403, 410):
                        # The cached signature expired; skip reconnecting to the
                        # same URL and resolve this range through the Hub below.
                        conn.close()
                        break
                    return verified_bytes(response, start, size, total)
            except (OSError, HTTPException):
                conn.close()
        with _signed_lock:
            if _signed.get(root, (None,))[0] == url:
                _signed[root] = None, time.monotonic() + 30
    source = f"{root}/model.safetensors?slice={start}-{end}"
    for attempt in range(5):
        try:
            with urlopen(Request(source, headers=headers), timeout=90) as response:
                return verified_bytes(response, start, size, total)
        except (OSError, HTTPException):
            if attempt == 4:
                raise
            time.sleep(0.5 * 2**attempt)


def report(phase, done, total, detail):
    print(f"{detail} · {done:,}/{total:,} octets", flush=True)


def download_spans(file, jobs, journal_path, progress, detail, base=0):
    """Journal complete ranges after writing them. A retry resumes at the last range."""
    total = base + sum(n for _, n in jobs)
    known = (
        set(journal_path.read_text().splitlines()) if journal_path.exists() else set()
    )
    pending = [(a, n) for a, n in jobs if str(a) not in known]
    done = total - sum(n for _, n in pending)
    progress("download", done, total, detail)

    def write(job):
        offset, size = job
        if os.pwrite(file.fileno(), remote_range(offset, size), offset) != size:
            raise OSError("Short weight write")
        return offset, size

    with journal_path.open("a") as journal, ThreadPoolExecutor(max_workers=6) as pool:
        for offset, size in pool.map(write, pending):
            print(offset, file=journal, flush=True)
            done += size
            progress("download", done, total, detail)


def prepare_fixed(progress=report):
    """Write only non-expert ranges into a sparse shard at their original offsets."""
    destination = MODEL.with_suffix(".fixed")
    if destination.exists() and destination.stat().st_size == SIZE:
        return destination
    prefix = remote_range(0, 8)
    length = struct.unpack("<Q", prefix)[0]
    header_bytes = remote_range(8, length)
    base = 8 + length
    spans = []
    for key, spec in json.loads(header_bytes).items():
        if key == "__metadata__" or ".mlp.experts." in key:
            continue
        a, b = spec["data_offsets"]
        spans.append((base + a, base + b))
    merged = []
    for a, b in sorted(spans):
        if merged and a == merged[-1][1]:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    chunk = 16 * 1024**2
    jobs = [(i, min(b - i, chunk)) for a, b in merged for i in range(a, b, chunk)]
    part = destination.with_suffix(".fixed-part")
    journal = destination.with_suffix(".fixed-ranges")
    if not part.exists():
        journal.unlink(missing_ok=True)
    with part.open("r+b" if part.exists() else "w+b") as f:
        f.truncate(SIZE)
        if os.pwrite(f.fileno(), prefix + header_bytes, 0) != base:
            raise OSError("Short weight header")
        download_spans(
            f, jobs, journal, progress, "Poids fixes depuis Hugging Face", base
        )
    part.replace(destination)
    journal.unlink(missing_ok=True)
    return destination


def prepare(stream=False, progress=report):
    DIRECTORY.mkdir(exist_ok=True, parents=True, mode=0o700)
    progress("starting", 0, 0, "Ouverture du cache local")
    with (DIRECTORY / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tokenizer = DIRECTORY / "tokenizer.json"
        if not tokenizer.exists():
            progress("download", 0, 0, "Tokeniseur depuis Hugging Face")
            with urlopen(ROOT_URL + "/tokenizer.json", timeout=90) as response:
                data = response.read(16 * 1024**2)
            if (
                hashlib.sha256(data).hexdigest()
                != "286ead4e29f85215a29ffc035c2529c635ed2dc390d101c8738ab7bcf8f984b5"
            ):
                raise ValueError("Tokenizer incomplet")
            tokenizer.with_suffix(".part").write_bytes(data)
            tokenizer.with_suffix(".part").replace(tokenizer)
        if MODEL.is_file() and MODEL.stat().st_size == SIZE:
            return MODEL
        if stream:
            progress("download", 0, 0, "Index des poids fixes depuis Hugging Face")
            return prepare_fixed(progress)
        part = MODEL.with_suffix(".part")
        journal = MODEL.with_suffix(".ranges")
        chunk = 16 * 1024**2
        jobs = [(offset, min(chunk, SIZE - offset)) for offset in range(0, SIZE, chunk)]
        if not part.exists():
            journal.unlink(missing_ok=True)
        with part.open("r+b" if part.exists() else "w+b") as out:
            out.truncate(SIZE)
            download_spans(
                out, jobs, journal, progress, "Checkpoint Q4 depuis Hugging Face"
            )
        progress("verify", SIZE, SIZE, "Vérification SHA-256 du checkpoint")
        with part.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
                journal.unlink(missing_ok=True)
                raise ValueError(
                    "SHA-256 incorrect. Relancer pour reprendre le téléchargement."
                )
        part.replace(MODEL)
        journal.unlink(missing_ok=True)
        print(f"Checkpoint vérifié · {MODEL}", flush=True)
        return MODEL


@dataclass
class FileSlices:
    fd: int
    spans: list

    def __post_init__(self):
        merged = []
        for start, size in self.spans:
            if merged and merged[-1][0] + merged[-1][1] == start:
                offset, previous = merged[-1]
                merged[-1] = offset, previous + size
            else:
                merged.append((start, size))
        self.spans = merged

    def __len__(self):
        return sum(size for _, size in self.spans)

    def read(self):
        return b"".join(os.pread(self.fd, size, offset) for offset, size in self.spans)


def source_name(stream):
    return "Hugging Face HTTPS" if stream else "Miroir HTTP local"


def available_memory_mib():
    ram = ram_memory()
    return ram["availableBytes"] // (1024**2) if ram is not None else None


def coalesced_ranges(ranges):
    """Merge nearby tensor ranges while bounding extra WAN bytes to at most 2x."""
    groups = []
    for index, (start, size) in sorted(enumerate(ranges), key=lambda r: r[1][0]):
        end = start + size
        if groups:
            a, b, useful, members = groups[-1]
            if start - b <= 256 * 1024 and end - a <= min(
                4 * 1024**2, 2 * (useful + size)
            ):
                members.append((index, start, size))
                groups[-1] = a, max(end, b), useful + size, members
                continue
        groups.append((start, end, size, [(index, start, size)]))
    return groups


# Binary layouts are described in 32-bit words for the WGSL storage buffers.
class ChatWeights:
    def __init__(self, path=MODEL, stream=False, q8=()):
        self.q8 = set(q8)
        self.stream = stream
        self.pool = ThreadPoolExecutor(max_workers=8) if stream else None
        self.complete = Path(path) == MODEL
        self.disk_cache = Path(path).parent / ("q4-stream-" + REV)
        self.fd = os.open(path, os.O_RDONLY)
        length = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.header = json.loads(os.pread(self.fd, length, 8))
        self.base = 8 + length
        self.layers = []
        self.ranges = []
        for layer in range(36):
            prefix = f"model.layers.{layer}."
            tensors = [
                (k.removeprefix(prefix), k)
                for k in self.header
                if k.startswith(prefix) and ".mlp.experts." not in k
            ]
            layout, ranges = {}, []
            offset = 0
            for short, key in sorted(tensors):
                a, b = self.header[key]["data_offsets"]
                assert (b - a) % 4 == 0
                layout[short] = offset // 4
                ranges.append((self.base + a, b - a))
                offset += b - a
            self.layers.append(layout)
            self.ranges.append(ranges)

    def span(self, key, index, count=1):
        spec = self.header[key]
        a, b = spec["data_offsets"]
        stride = (b - a) // spec["shape"][0]
        return self.base + a + index * stride, count * stride

    def part(self, key, index, count=1):
        start, size = self.span(key, index, count)
        return os.pread(self.fd, size, start)

    def matrix(self, name, first, count):
        return b"".join(
            self.part(name + "." + key, first, count)
            for key in ("weight", "scales", "biases")
        )

    def stream_ranges(self, ranges, disconnected):
        futures = [self.pool.submit(remote_range, *span) for span in ranges]
        pending = set(futures)
        try:
            while pending:
                if disconnected and disconnected():
                    raise ConnectionResetError("Client disconnected")
                finished, pending = wait(
                    pending, timeout=0.25, return_when=FIRST_EXCEPTION
                )
                for future in finished:
                    future.result()
            return b"".join(future.result() for future in futures)
        finally:
            for future in pending:
                future.cancel()

    def matrix_ranges(self, name, first, count=1):
        return [
            self.span(name + "." + key, first, count)
            for key in ("weight", "scales", "biases")
        ]

    def expert_ranges(self, layer, first, count=1):
        prefix = f"model.layers.{layer}.mlp.experts."
        return [
            span
            for name in ("experts", "output_experts")
            for span in self.matrix_ranges(prefix + name, first, count)
        ]

    def fetch_experts(self, layer, ids, disconnected):
        ranges = [span for i in ids for span in self.expert_ranges(layer, i)]
        groups = coalesced_ranges(ranges)
        raw = self.stream_ranges([(a, b - a) for a, b, _, _ in groups], disconnected)
        cursor = 0
        pieces = [None] * len(ranges)
        for a, b, _, members in groups:
            for index, offset, size in members:
                start = cursor + offset - a
                pieces[index] = memoryview(raw)[start : start + size]
            cursor += b - a
        return {i: b"".join(pieces[n * 6 : n * 6 + 6]) for n, i in enumerate(ids)}

    def streamed_experts(self, layer, ids, disconnected):
        directory = self.disk_cache / str(layer)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        chunks = {}
        cold = []
        packet_size = sum(size for _, size in self.expert_ranges(layer, ids[0]))
        # Acquire per-expert locks in the same order across clients and processes.
        # A mirror marker commits one verified WAN read. Sparse installs store the
        # actual immutable packet. Publish only complete packets via atomic rename.
        with ExitStack() as locks:
            for i in sorted(set(ids)):
                marker = directory / f"{i}.ok"
                packet = directory / f"{i}.pack"
                if self.complete and marker.exists():
                    continue
                if (
                    not self.complete
                    and packet.is_file()
                    and packet.stat().st_size == packet_size
                ):
                    chunks[i] = packet.read_bytes()
                    continue
                lock = locks.enter_context((directory / f"{i}.lock").open("a"))
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if disconnected and disconnected():
                            raise ConnectionResetError("Client disconnected")
                        time.sleep(0.05)
                if self.complete and marker.exists():
                    continue
                if packet.is_file() and packet.stat().st_size == packet_size:
                    chunks[i] = packet.read_bytes()
                else:
                    cold.append(i)
            if cold:
                chunks.update(self.fetch_experts(layer, cold, disconnected))
            for i, chunk in chunks.items():
                packet = directory / f"{i}.pack"
                if self.complete:
                    if (
                        FileSlices(self.fd, self.expert_ranges(layer, i)).read()
                        != chunk
                    ):
                        raise OSError("La tranche distante diffère du miroir vérifié")
                    (directory / f"{i}.ok").touch()
                    # A sparse server may still be serving this pack.
                elif i in cold:
                    tmp = packet.with_suffix(".part")
                    tmp.write_bytes(chunk)
                    tmp.replace(packet)
        if self.complete:
            data = FileSlices(
                self.fd, [span for i in ids for span in self.expert_ranges(layer, i)]
            )
        else:
            data = b"".join(chunks[i] for i in ids)
        headers = {
            "X-Olala-Origin-Hits": str(len(ids) - len(cold)),
            "X-Olala-Origin-Misses": str(len(cold)),
        }
        return data, headers

    def payload(self, route, disconnected=None):
        parts = route.strip("/").split("/")
        if parts == ["manifest"]:
            return (
                json.dumps(
                    {
                        "revision": REV,
                        "layers": self.layers,
                        "q8": sorted(self.q8),
                        "source": source_name(self.stream),
                        "availableMemoryMiB": available_memory_mib(),
                    }
                ).encode(),
                "application/json",
                {},
            )
        if parts == ["tokenizer"]:
            return (DIRECTORY / "tokenizer.json").read_bytes(), "application/json", {}
        headers = {}
        if len(parts) == 2 and parts[0] in ("fixed", "bank"):
            layer = int(parts[1])
            if not 0 <= layer < 36:
                raise ValueError("layer")
            if parts[0] == "bank" and self.stream:
                raise ValueError(
                    "La banque complète est disponible sur le miroir local"
                )
            spans = (
                self.ranges[layer]
                if parts[0] == "fixed"
                else self.expert_ranges(layer, 0, 256)
            )
            data = FileSlices(self.fd, spans)
        elif len(parts) == 3 and parts[0] in ("experts", "experts8"):
            layer = int(parts[1])
            ids = [int(x) for x in parts[2].split(",")]
            if not (
                0 <= layer < 36
                and 1 <= len(ids) <= 32
                and all(0 <= i < 256 for i in ids)
            ):
                raise ValueError("experts")
            if parts[0] == "experts8":
                from precision import q8_expert

                if not all(256 * layer + i in self.q8 for i in ids):
                    raise ValueError("Expert absent du profil Q8")
                data = b"".join(q8_expert(layer, i) for i in ids)
            elif self.stream:
                data, headers = self.streamed_experts(layer, ids, disconnected)
            else:
                data = FileSlices(
                    self.fd,
                    [span for i in ids for span in self.expert_ranges(layer, i)],
                )
        elif len(parts) == 2 and parts[0] == "embedding":
            token = int(parts[1])
            if not 0 <= token < 151936:
                raise ValueError("token")
            data = FileSlices(self.fd, self.matrix_ranges("model.embedding", token, 1))
        elif len(parts) == 2 and parts[0] == "head":
            first = int(parts[1])
            if not 0 <= first < 151936 or first % 8192:
                raise ValueError("head")
            data = FileSlices(
                self.fd, self.matrix_ranges("lm_head", first, min(8192, 151936 - first))
            )
        else:
            raise ValueError("route inconnue")
        return data, "application/octet-stream", headers

    def get(self, route, disconnected=None):
        data, kind, _ = self.payload(route, disconnected)
        return (data.read() if isinstance(data, FileSlices) else data), kind


if __name__ == "__main__":
    prepare()
