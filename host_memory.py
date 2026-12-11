"""Read Linux memory counters for the local chat server."""

from pathlib import Path


def ram_memory(meminfo=Path("/proc/meminfo")):
    try:
        fields = {}
        for line in meminfo.read_text().splitlines():
            name, _, value = line.partition(":")
            if name in {"MemTotal", "MemAvailable"}:
                count, unit = value.split()
                if unit != "kB":
                    return None
                fields[name] = int(count) * 1024
        total, available = fields["MemTotal"], fields["MemAvailable"]
        if total > 0 and 0 <= available <= total:
            return {"totalBytes": total, "availableBytes": available}
    except (OSError, UnicodeError, KeyError, ValueError):
        pass
    return None


def gpu_memory(drm=Path("/sys/class/drm")):
    # WebGPU doesn't identify its render node. With multiple GPUs, assigning
    # counters from the first one could label an entirely different device.
    try:
        devices = {
            node.joinpath("device").resolve(strict=True)
            for node in drm.glob("renderD[0-9]*")
        }
        if len(devices) != 1:
            return None, None
        device = devices.pop()
        driver = (device / "driver").resolve(strict=True).name
        if driver in {"i915", "xe"} and device.name.endswith(":00:02.0"):
            # Intel's integrated display controller uses system memory. On
            # i915, unallocated_size for a SYSTEM region always equals its size.
            return None, True
        if driver == "amdgpu":
            total = int((device / "mem_info_vram_total").read_text())
            used = int((device / "mem_info_vram_used").read_text())
            if total > 0 and 0 <= used <= total:
                # This is the driver's VRAM pool, including a possible UMA carveout.
                return {
                    "totalBytes": total,
                    "availableBytes": total - used,
                    "kind": "vram",
                }, None
    except (OSError, UnicodeError, ValueError):
        pass
    return None, None


def host_memory():
    gpu, shared = gpu_memory()
    return {"ram": ram_memory(), "gpu": gpu, "gpuShared": shared}
