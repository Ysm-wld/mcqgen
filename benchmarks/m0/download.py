"""Download and verify the M0 benchmark assets listed in assets.json.

    uv run python benchmarks/m0/download.py [--only id1,id2]

Files go under mcqgen.settings.models_dir() (git-ignored). Every file with a published
sha256 is verified; for the rest the observed hash is written to models/manifest.json so
later runs can detect changes. Archives are extracted into their own empty directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import mcqgen  # noqa: F401  (sets HF_HOME before huggingface_hub is imported)
from mcqgen.settings import models_dir

HERE = Path(__file__).parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:  # URLs come from assets.json
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)


def get(asset: dict, root: Path) -> Path:
    kind = asset["kind"]
    if kind == "hf-snapshot":
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(asset["repo"], revision=asset["revision"]))
    if kind == "hf":
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(asset["repo"], asset["filename"], revision=asset["revision"],
                                    repo_type=asset.get("repo_type", "model"),
                                    local_dir=root / asset["path"]))
    dest = root / asset["path"]
    if kind == "zip":
        archive = root / "downloads" / Path(asset["url"]).name
        if not archive.exists():
            fetch_url(asset["url"], archive)
        verify(asset, archive)
        if not dest.exists():
            dest.mkdir(parents=True)
            with zipfile.ZipFile(archive) as z:
                z.extractall(dest)
        return archive
    if not dest.exists():
        fetch_url(asset["url"], dest)
    return dest


def verify(asset: dict, path: Path) -> str:
    digest = sha256(path)
    if asset.get("sha256") and digest != asset["sha256"]:
        path.unlink()
        raise SystemExit(f"{asset['id']}: sha256 mismatch ({digest}); file deleted")
    return digest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated asset ids")
    args = ap.parse_args()
    root = models_dir()
    assets = json.loads((HERE / "assets.json").read_text(encoding="utf-8"))["files"]
    if args.only:
        wanted = set(args.only.split(","))
        assets = [a for a in assets if a["id"] in wanted]

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for asset in assets:
        print(f"[{asset['id']}] {asset.get('size', 0) / 1e6:,.0f} MB ...", flush=True)
        path = get(asset, root)
        digest = None if asset["kind"] == "hf-snapshot" else verify(asset, path)
        known = manifest.get(asset["id"], {}).get("sha256")
        if known and digest and known != digest:
            raise SystemExit(f"{asset['id']}: hash changed since first download ({known} -> {digest})")
        manifest[asset["id"]] = {"path": str(path), "sha256": digest, "license": asset["license"]}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"[{asset['id']}] ok {path}", flush=True)


if __name__ == "__main__":
    main()
