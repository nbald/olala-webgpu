"""Construire et servir la SPA Olala sur localhost pour les essais WebGPU."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import webbrowser

from build_site import DIST, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port de l’origine locale (8080 par défaut)",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--bench", action="store_true", help="Ouvrir le banc mono-couche"
    )
    args = parser.parse_args()
    build()
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), partial(SimpleHTTPRequestHandler, directory=str(DIST))
    ) as server:
        page = "bench.html" if args.bench else ""
        url = f"http://127.0.0.1:{server.server_port}/{page}"
        print(f"Olala WebGPU · {url}", flush=True)
        if not args.no_browser:
            chromium = shutil.which("chromium")
            if chromium and os.environ.get("DISPLAY") and not args.bench:
                user_data = Path(
                    os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
                )
                profile = user_data / "olala-webgpu" / "chromium"
                profile.mkdir(mode=0o700, parents=True, exist_ok=True)
                subprocess.Popen(
                    [
                        chromium,
                        "--user-data-dir=" + str(profile),
                        "--ozone-platform=x11",
                        "--enable-features=Vulkan",
                        "--use-angle=vulkan",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--app=" + url,
                    ],
                    start_new_session=True,
                )
            else:
                browser = (
                    webbrowser.BackgroundBrowser(chromium) if chromium else webbrowser
                )
                browser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
