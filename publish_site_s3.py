"""Publish the built Olala browser application at the root of the configured S3 bucket."""

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass

from build_site import ASSETS, DIST
from upload_s3 import ENV_FILE, UploadError, make_client, read_config, status_code


APP = "olala-webgpu-static-v1"
MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".css": "text/css; charset=utf-8",
}


@dataclass(frozen=True)
class Asset:
    key: str
    body: bytes
    mime: str
    sha256: str


def read_site():
    assets = []
    release = hashlib.sha256()
    # Load the complete, small build before opening the S3 client. Keep the
    # entrypoint last so its dependencies have been published when it changes.
    for key in sorted(
        ASSETS, key=lambda name: (name == "index.html", name.endswith(".html"), name)
    ):
        path = DIST / key
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(DIST.resolve())
        ):
            raise UploadError(
                f"Asset absent ou invalide · {key}. Générez dist/ avec build_site.py."
            )
        mime = (
            "text/plain; charset=utf-8"
            if key.startswith("licenses/")
            else MIME[path.suffix]
        )
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        assets.append(Asset(key, body, mime, digest))
        release.update(f"{key}\0{mime}\0{digest}\n".encode())
    return assets, release.hexdigest()


def write_condition(s3, bucket, asset):
    try:
        head = s3.head_object(Bucket=bucket, Key=asset.key)
    except Exception as error:
        if status_code(error) == 404:
            return {"IfNoneMatch": "*"}
        raise
    metadata = head.get("Metadata", {})
    if metadata.get("application") != APP or not re.fullmatch(
        "[0-9a-f]{64}", metadata.get("release", "")
    ):
        raise UploadError(f"Objet étranger ou sans version connue · {asset.key}")
    if (
        metadata.get("sha256") == asset.sha256
        and head.get("ContentLength") == len(asset.body)
        and head.get("ContentType") == asset.mime
        and head.get("CacheControl") == "no-cache"
    ):
        return None
    etag = head.get("ETag", "").strip('"')
    if not etag:
        raise UploadError(f"ETag absent pour la mise à jour · {asset.key}")
    return {"IfMatch": etag}


def publish(s3, bucket, assets, release):
    # Any collision with a foreign key blocks the whole publication before
    # changing objects. Conditional PUTs also protect against concurrent writes.
    pending = [(asset, write_condition(s3, bucket, asset)) for asset in assets]
    written = 0
    for asset, condition in pending:
        if condition is None:
            continue
        try:
            s3.put_object(
                Bucket=bucket,
                Key=asset.key,
                Body=asset.body,
                ContentType=asset.mime,
                CacheControl="no-cache",
                ACL="public-read",
                Metadata={
                    "application": APP,
                    "release": release,
                    "sha256": asset.sha256,
                },
                **condition,
            )
        except Exception as error:
            if status_code(error) in (409, 412):
                raise UploadError(
                    f"Objet modifié pendant la publication · {asset.key}. Relancez après vérification."
                ) from None
            raise
        written += 1
    print(f"{written} objet(s) publié(s) · {len(assets) - written} déjà à jour.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Lister les fichiers localement (défaut)."
    )
    mode.add_argument(
        "--publish",
        "--upload",
        action="store_true",
        help="Publier dist/ sur le bucket S3 configuré.",
    )
    args = parser.parse_args()
    assets, release = read_site()
    print(
        f"{len(assets)} fichiers · {sum(len(a.body) for a in assets):,} octets · version {release}"
    )
    if not args.publish:
        for asset in assets:
            print(f"{asset.key} · {asset.mime}")
        return
    config = read_config(ENV_FILE)
    publish(make_client(config), config["S3_BUCKET"], assets, release)


if __name__ == "__main__":
    try:
        main()
    except UploadError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("Publication interrompue.")
    except Exception as error:
        code = status_code(error)
        http = f" · HTTP {code}" if isinstance(code, int) else ""
        sys.exit(f"Échec de la publication · {type(error).__name__}{http}.")
