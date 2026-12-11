from io import BytesIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import os
import time
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_store
from host_memory import gpu_memory, ram_memory
from precision import quantize, load_profile


class MemoryTests(unittest.TestCase):
    def test_ram_uses_available_including_reclaimable_memory(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "meminfo"
            path.write_text("MemTotal: 20 kB\nMemFree: 3 kB\nMemAvailable: 8 kB\n")
            self.assertEqual(
                ram_memory(path), {"totalBytes": 20480, "availableBytes": 8192}
            )
            path.write_text("MemTotal: 20 kB\nMemFree: 3 kB\n")
            self.assertIsNone(ram_memory(path))

    def test_driver_memory_excludes_ambiguous_or_unreported_gpu_usage(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            drm = root / "drm"
            device = root / "0000:00:02.0"
            device.mkdir()
            render = drm / "renderD128"
            render.mkdir(parents=True)
            (render / "device").symlink_to(device)
            for name in ["i915", "amdgpu"]:
                (root / name).mkdir()
            driver = device / "driver"
            driver.symlink_to(root / "i915")
            self.assertEqual(gpu_memory(drm), (None, True))
            driver.unlink()
            driver.symlink_to(root / "amdgpu")
            (device / "mem_info_vram_total").write_text("1000")
            (device / "mem_info_vram_used").write_text("350")
            self.assertEqual(
                gpu_memory(drm),
                ({"totalBytes": 1000, "availableBytes": 650, "kind": "vram"}, None),
            )
            second = drm / "renderD129"
            second.mkdir()
            (second / "device").symlink_to(root)
            self.assertEqual(gpu_memory(drm), (None, None))


class StoreTests(unittest.TestCase):
    def test_expired_cdn_signature_falls_back_to_the_requested_hub_range(self):
        root = "https://huggingface.invalid/pinned"
        cdn = "https://storage.invalid/file?signature=expired"
        forbidden = BytesIO(b"")
        forbidden.status, forbidden.headers = 403, {}
        conn = Mock(host="storage.invalid")
        conn.getresponse.return_value = forbidden
        good = BytesIO(b"abcd")
        good.status, good.headers = 206, {"Content-Range": "bytes 30-33/40"}
        with (
            patch.object(model_store, "_https_proxy", None),
            patch.object(model_store, "_signed", {root: (cdn, time.monotonic() + 30)}),
            patch.object(model_store, "_connections", SimpleNamespace(http=conn)),
            patch.object(model_store, "urlopen", return_value=good) as hub,
        ):
            result = model_store.remote_range(30, 4, root, 40)
            self.assertEqual(result, b"abcd")
            self.assertIsNone(model_store._signed[root][0])
            conn.request.assert_called_once()
            req = hub.call_args.args[0]
            self.assertEqual(req.full_url, root + "/model.safetensors?slice=30-33")
            self.assertEqual(req.get_header("Range"), "bytes=30-33")

    def test_incomplete_or_invalid_upstream_ranges_retry_without_accepting_data(self):
        def response(status, span, data):
            data = BytesIO(data)
            data.status, data.headers = status, {"Content-Range": span}
            return data

        responses = [
            response(200, "", b"full file"),
            response(206, "bytes 1-4/10", b"bad!"),
            response(206, "bytes 0-3/10", b"ab"),
            response(206, "bytes 0-3/10", b"good"),
        ]
        with (
            patch.object(model_store, "_https_proxy", "http://proxy.invalid"),
            patch.object(model_store.time, "sleep"),
            patch.object(model_store, "urlopen", side_effect=responses) as hub,
        ):
            self.assertEqual(model_store.remote_range(0, 4, total=10), b"good")
            self.assertEqual(hub.call_count, 4)
        with (
            patch.object(model_store, "_https_proxy", "http://proxy.invalid"),
            patch.object(model_store.time, "sleep"),
            patch.object(
                model_store, "urlopen", side_effect=TimeoutError("dead link")
            ) as hub,
        ):
            with self.assertRaises(TimeoutError):
                model_store.remote_range(0, 4, total=10)
            self.assertEqual(hub.call_count, 5)

    def test_disconnect_while_waiting_does_not_cancel_other_clients(self):
        started, release = Event(), Event()
        calls = []

        def read(layer, ids, disconnected):
            calls.append(ids[0])
            if ids == [1]:
                started.set()
                self.assertTrue(release.wait(timeout=3))
            return {i: bytes([i]) * 6 for i in ids}

        with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as client:
            store = object.__new__(model_store.ChatWeights)
            store.disk_cache, store.complete = Path(tmp), False
            store.fetch_experts = read
            store.expert_ranges = lambda layer, i: [(0, 6)]
            primary = client.submit(store.streamed_experts, 0, [1], None)
            try:
                self.assertTrue(started.wait(timeout=2))
                with self.assertRaises(ConnectionResetError):
                    store.streamed_experts(0, [1], lambda: True)
                # A different expert in the same layer proceeds immediately.
                self.assertEqual(store.streamed_experts(0, [2], None)[0], b"\x02" * 6)
            finally:
                release.set()
            self.assertEqual(primary.result(timeout=2)[0], b"\x01" * 6)
            self.assertEqual(
                store.streamed_experts(0, [1], None)[1]["X-Olala-Origin-Misses"], "0"
            )
            self.assertEqual(calls, [1, 2])

    def test_disconnect_cancels_queued_remote_reads(self):
        started, release = Event(), Event()
        calls = []

        def read(offset, size):
            calls.append(offset)
            started.set()
            release.wait(timeout=2)
            return bytes(size)

        store = object.__new__(model_store.ChatWeights)
        with (
            ThreadPoolExecutor(max_workers=1) as store.pool,
            patch.object(model_store, "remote_range", read),
        ):
            try:
                with self.assertRaises(ConnectionResetError):
                    store.stream_ranges(
                        [(0, 1), (1, 1), (2, 1)], lambda: started.wait(timeout=2)
                    )
            finally:
                release.set()
        self.assertEqual(calls, [0])

    def test_sparse_preparation_omits_routed_weights(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.safetensors"
            header = {
                k: {"data_offsets": list(span)}
                for k, span in [
                    ("fixed1", (0, 4)),
                    ("model.layers.1.mlp.experts.w", (4, 16)),
                    ("fixed2", (16, 20)),
                ]
            }
            desc = json.dumps(header).encode()
            prefix = struct.pack("<Q", len(desc)) + desc
            src = prefix + b"abcd" + b"X" * 12 + b"efgh"
            calls = []

            def read(a, n):
                calls.append((a, n))
                return src[a : a + n]

            with patch.multiple(
                model_store, MODEL=path, SIZE=len(src), remote_range=read
            ):
                output = model_store.prepare_fixed()
            self.assertEqual(
                output.read_bytes(), prefix + b"abcd" + bytes(12) + b"efgh"
            )
            self.assertEqual(sum(n for _, n in calls), len(src) - 12)

    def test_stream_cache_survives_restart_and_coalesces_concurrent_misses(self):
        for mirror in (True, False):
            with self.subTest(mirror=mirror), TemporaryDirectory() as tmp:
                model = Path(tmp) / "test.safetensors"
                path = model if mirror else model.with_suffix(".fixed")
                header = {}
                slabs = bytearray()
                for m in ("experts", "output_experts"):
                    for s in ("weight", "scales", "biases"):
                        start = len(slabs)
                        slabs.extend(
                            bytes([start // 256 + i % 200 for i in range(256)])
                        )
                        header[f"model.layers.0.mlp.experts.{m}.{s}"] = {
                            "shape": [256, 1],
                            "data_offsets": [start, len(slabs)],
                        }
                spec = json.dumps(header).encode()
                prefix = struct.pack("<Q", len(spec)) + spec
                source = prefix + slabs
                path.write_bytes(source if mirror else prefix + bytes(len(slabs)))
                route = "experts/0/9,4,5"
                expected = bytes(
                    slabs[256 * j + i] for i in (9, 4, 5) for j in range(6)
                )
                with patch.object(model_store, "MODEL", model):
                    a = model_store.ChatWeights(path, stream=True)
                    b = model_store.ChatWeights(path, stream=True)
                    self.addCleanup(os.close, a.fd)
                    self.addCleanup(os.close, b.fd)
                    self.addCleanup(a.pool.shutdown)
                    self.addCleanup(b.pool.shutdown)
                    if mirror:
                        normal = model_store.ChatWeights(path)
                        self.addCleanup(os.close, normal.fd)
                        self.assertEqual(normal.get("bank/0")[0], slabs)

                    def run(repo):
                        data, _, headers = repo.payload(route)
                        if isinstance(data, model_store.FileSlices):
                            data = data.read()
                        self.assertEqual(data, expected)
                        return int(headers["X-Olala-Origin-Misses"])

                    with patch.object(
                        model_store,
                        "remote_range",
                        side_effect=lambda off, n: source[off : off + n],
                    ) as remote:
                        with ThreadPoolExecutor(max_workers=2) as clients:
                            self.assertEqual(sorted(clients.map(run, (a, b))), [0, 3])
                        self.assertLess(remote.call_count, 18)
                        self.assertEqual(
                            len(list(Path(tmp).rglob("*.pack"))), 0 if mirror else 3
                        )
                    c = model_store.ChatWeights(path, stream=True)
                    self.addCleanup(os.close, c.fd)
                    self.addCleanup(c.pool.shutdown)
                    with patch.object(
                        model_store,
                        "remote_range",
                        side_effect=AssertionError("unexpected WAN"),
                    ):
                        self.assertEqual(run(c), 0)
                    if not mirror:
                        next(Path(tmp).rglob("*.pack")).write_bytes(b"x")
                        with patch.object(
                            model_store,
                            "remote_range",
                            side_effect=lambda off, n: source[off : off + n],
                        ):
                            self.assertEqual(run(c), 1)

    def test_q8_affine_and_constant_group(self):
        group = [0xBF80, 0x3F80] * 32 + [0x4000] * 64
        raw = struct.pack("<128H", *group)
        packed = quantize(raw)
        self.assertEqual(len(packed), 136)
        self.assertEqual(min(packed[:64]), 0)
        self.assertGreaterEqual(max(packed[:64]), 254)
        self.assertEqual(packed[64:128], bytes(64))
        self.assertEqual(struct.unpack_from("<HH", packed, 132), (0xBF80, 0x4000))

    def test_profile_layer_and_expert(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text('{"q8_layers":[2],"q8_experts":{"0":[5,7]}}')
            self.assertEqual(load_profile(path), set(range(512, 768)) | {5, 7})
            path.write_text('{"q8_layers":[36]}')
            with self.assertRaises(ValueError):
                load_profile(path)


if __name__ == "__main__":
    unittest.main()
