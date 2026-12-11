"""Verify and optionally publish the two immutable Olala artifacts to OVHcloud S3."""

import argparse
import base64
import hashlib
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from model_store import DIGEST, DIRECTORY, REV, SIZE


PREFIX = f"OVHaiLLM/Olala-v1.0-mini-7A1B-MLX/resolve/{REV}/q4e8/"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
CHUNK = 32 * 1024**2
REQUIRED = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_DEFAULT_REGION",
    "S3_ENDPOINT_URL",
    "S3_BUCKET",
)
OPTIONAL = ("AWS_SESSION_TOKEN", "S3_PUBLIC_BASE_URL")


class UploadError(Exception):
    """A message safe to display without revealing credentials."""


@dataclass(frozen=True)
class Artifact:
    filename: str
    local_name: str
    size: int
    sha256: str
    content_type: str
    prefix: str = PREFIX
    revision: str = REV

    @property
    def key(self):
        return self.prefix + self.filename


ARTIFACTS = (
    Artifact(
        "model.safetensors",
        f"{REV}.safetensors",
        SIZE,
        DIGEST,
        "application/octet-stream",
    ),
    Artifact(
        "tokenizer.json",
        "tokenizer.json",
        11421883,
        "286ead4e29f85215a29ffc035c2529c635ed2dc390d101c8738ab7bcf8f984b5",
        "application/json",
    ),
)

Q8_REVISION = "b40f8165ee2254c18601220e19842600c6d91794"
Q8_PREFIX = f"OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/{Q8_REVISION}/q8-g64-v1/"
Q8_ARTIFACTS = tuple(
    Artifact(
        f"0-{expert}.pack",
        f"q8-g64-v1-{Q8_REVISION}/0-{expert}.pack",
        626688,
        digest,
        "application/octet-stream",
        Q8_PREFIX,
        Q8_REVISION,
    )
    for expert, digest in (
        (3, "b6b962e77d8a9a5cc1e9793369906942406c490834b242e7d5b4269df4cfb750"),
        (66, "c848baa97c754145d0657deb037f2e6735b16345413c0710c14443b3b9aa3098"),
        (107, "ae86d6547e68a678558c1063a666c811129389c11382c645492c46fd1eb06f84"),
        (184, "555abd49046326a1765d11d6fa9aa83e6d0c111399c12539f558d0d71221274c"),
    )
)


def verify_local(artifact, path):
    if not path.is_file() or path.stat().st_size != artifact.size:
        raise UploadError(
            f"Fichier absent ou taille incorrecte : {artifact.local_name}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(data)
    if digest.hexdigest() != artifact.sha256:
        raise UploadError(f"Empreinte SHA-256 incorrecte : {artifact.local_name}")


def read_config(path):
    settings = {}
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        raise UploadError("Impossible de lire le fichier .env privé.") from None
    for number, line in enumerate(lines, 1):
        line = line.strip().removeprefix("export ").lstrip()
        key, sep, raw = line.partition("=")
        key = key.strip()
        if not sep or key not in REQUIRED + OPTIONAL:
            continue
        try:
            values = shlex.split(raw, comments=True)
        except ValueError:
            values = None
        if values is None or len(values) > 1:
            raise UploadError(f"Valeur mal formée dans .env à la ligne {number}.")
        settings[key] = values[0] if values else ""
    missing = [key for key in REQUIRED if not settings.get(key)]
    if missing:
        raise UploadError("Paramètres .env manquants : " + ", ".join(missing))
    for key in ("S3_ENDPOINT_URL", "S3_PUBLIC_BASE_URL"):
        if settings.get(key):
            parsed = urlsplit(settings[key])
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                raise UploadError(
                    f"{key} doit être une URL HTTPS sans identifiant ni paramètres."
                )
    return settings


def make_client(settings):
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise UploadError("L’envoi nécessite boto3 et botocore.") from None
    s3 = boto3.client(
        "s3",
        endpoint_url=settings["S3_ENDPOINT_URL"],
        region_name=settings["AWS_DEFAULT_REGION"],
        aws_access_key_id=settings["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=settings["AWS_SECRET_ACCESS_KEY"],
        aws_session_token=settings.get("AWS_SESSION_TOKEN") or None,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"mode": "standard", "total_max_attempts": 4},
            request_checksum_calculation="when_required",
        ),
    )
    operation = s3.meta.service_model.operation_model("CompleteMultipartUpload")
    if "IfNoneMatch" not in operation.input_shape.members:
        raise UploadError(
            "Mettez boto3 à jour pour la création conditionnelle des objets."
        )
    return s3


def status_code(error):
    return (
        getattr(error, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
    )


def exists(s3, bucket, item):
    try:
        head = s3.head_object(Bucket=bucket, Key=item.key)
    except Exception as error:
        if status_code(error) == 404:
            return False
        raise
    meta = head.get("Metadata", {})
    if (
        head.get("ContentLength") != item.size
        or meta.get("revision") != item.revision
        or meta.get("sha256") != item.sha256
    ):
        raise UploadError(
            f"Objet déjà présent avec une taille ou des métadonnées différentes : {item.key}"
        )
    return True


def upload_one(s3, bucket, item, path):
    target = {"Bucket": bucket, "Key": item.key}
    upload = s3.create_multipart_upload(
        **target,
        ContentType=item.content_type,
        CacheControl="public, max-age=31536000, immutable",
        Metadata={"sha256": item.sha256, "revision": item.revision},
    )
    multipart = {**target, "UploadId": upload["UploadId"]}
    complete = False
    try:
        parts = []
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for number, data in enumerate(iter(lambda: stream.read(CHUNK), b""), 1):
                size += len(data)
                if size > item.size:
                    raise UploadError(f"Le fichier local a changé : {item.local_name}")
                digest.update(data)
                checksum = base64.b64encode(
                    hashlib.md5(data, usedforsecurity=False).digest()
                ).decode("ascii")
                result = s3.upload_part(
                    **multipart, PartNumber=number, Body=data, ContentMD5=checksum
                )
                parts.append({"PartNumber": number, "ETag": result["ETag"]})
                if number % 8 == 0 or size == item.size:
                    print(
                        f"{item.filename} · {size:,} / {item.size:,} octets", flush=True
                    )
        if size != item.size or digest.hexdigest() != item.sha256:
            raise UploadError(f"Le fichier local a changé : {item.local_name}")
        try:
            s3.complete_multipart_upload(
                **multipart, MultipartUpload={"Parts": parts}, IfNoneMatch="*"
            )
            complete = True
        except Exception as error:
            if status_code(error) not in (409, 412) or not exists(s3, bucket, item):
                raise
        if not exists(s3, bucket, item):
            raise UploadError(f"Objet introuvable après l’envoi : {item.key}")
    finally:
        if not complete:
            try:
                s3.abort_multipart_upload(**multipart)
            except Exception as error:
                if status_code(error) != 404:
                    print(
                        f"Nettoyage de l’envoi multipart à vérifier pour {item.key}.",
                        file=sys.stderr,
                    )


def allow_public_read(s3, bucket, key):
    target = {"Bucket": bucket, "Key": key}
    acl = s3.get_object_acl(**target)
    grants = acl["Grants"]
    everyone = "http://acs.amazonaws.com/groups/global/AllUsers"
    if any(
        grant.get("Permission") == "READ" and grant["Grantee"].get("URI") == everyone
        for grant in grants
    ):
        return
    s3.put_object_acl(
        **target,
        AccessControlPolicy={
            "Owner": acl["Owner"],
            "Grants": [
                *grants,
                {"Grantee": {"Type": "Group", "URI": everyone}, "Permission": "READ"},
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--plan",
        action="store_true",
        help="Vérifier et lister les fichiers localement (défaut).",
    )
    action.add_argument(
        "--upload",
        action="store_true",
        help="Publier les objets absents dans le bucket configuré.",
    )
    parser.add_argument(
        "--q8-only",
        action="store_true",
        help="Traiter exclusivement les quatre experts Q8 préquantifiés du profil.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DIRECTORY,
        help="Répertoire contenant le checkpoint et le tokenizer.",
    )
    parser.add_argument(
        "--public-read",
        action="store_true",
        help="Autoriser la lecture anonyme des seuls objets vérifiés.",
    )
    args = parser.parse_args()
    if args.public_read and not args.upload:
        parser.error("--public-read nécessite --upload")
    artifacts = Q8_ARTIFACTS if args.q8_only else ARTIFACTS
    for item in artifacts:
        verify_local(item, args.model_dir / item.local_name)
        print(f"{item.key}\n  {item.size:,} octets · SHA-256 {item.sha256}", flush=True)
    if not args.upload:
        return
    settings = read_config(ENV_FILE)
    bucket = settings["S3_BUCKET"]
    s3 = make_client(settings)
    # Check both destinations before publishing either file.
    missing = [item for item in artifacts if not exists(s3, bucket, item)]
    for item in missing:
        upload_one(s3, bucket, item, args.model_dir / item.local_name)
    if args.public_read:
        for item in artifacts:
            allow_public_read(s3, bucket, item.key)
    print(f"{len(artifacts)} objets vérifiés sur S3 · {len(missing)} envoi(s).")


if __name__ == "__main__":
    try:
        main()
    except UploadError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("Envoi interrompu.")
    except Exception as error:
        # Third-party exceptions sometimes include signed URLs or request details.
        code = status_code(error)
        http = f" · HTTP {code}" if isinstance(code, int) else ""
        sys.exit(
            f"Échec de la préparation ou de l’envoi : {type(error).__name__}{http}."
        )
