"""Copy the browser application and its licenses into dist/ for static hosting."""

from pathlib import Path
from shutil import copyfile, rmtree
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
ASSETS = (
    "index.html",
    "chat.html",
    "chat.css",
    "chat.js",
    "chat-engine.js",
    "adapter.js",
    "model-panel.js",
    "memory-budget.js",
    "model-memory.js",
    "memory-onboarding.js",
    "memory-calibration.js",
    "memory-probe.js",
    "memory-probe-worker.js",
    "memory-gauges.js",
    "hf-model.js",
    "hf-quant.js",
    "hf-range.js",
    "hf-stage.js",
    "hf-storage.js",
    "hf-opfs.js",
    "hf-opfs-worker.js",
    "hf-opfs-coverage.js",
    "hf-coverage.js",
    "model-origin.js",
    "precision-profile.json",
    "prefix-cache.js",
    "tokenizer.js",
    "tokenizer-client.js",
    "tokenizer-worker.js",
    "shaders.js",
    "gpu-matvec.js",
    "bench.html",
    "style.css",
    "app.js",
    "cache.js",
    "gpu.js",
    "reference.js",
    "weights.js",
    "licenses/MLX-ENGINE-LICENSE",
    "licenses/MODEL-LICENSE",
    "licenses/MODEL-NOTICE",
)


def build():
    # Assemble the allowlisted files first. A missing asset keeps the previous
    # successful build usable, and stale files never enter the new artifact.
    with TemporaryDirectory(dir=ROOT) as temporary:
        staged = Path(temporary) / "site"
        staged.mkdir()
        for name in ASSETS:
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(ROOT / name, target)
        if DIST.exists():
            rmtree(DIST)
        staged.rename(DIST)
    size = sum((DIST / name).stat().st_size for name in ASSETS)
    print(f"dist/ · {len(ASSETS)} fichiers · {size:,} octets")


if __name__ == "__main__":
    build()
