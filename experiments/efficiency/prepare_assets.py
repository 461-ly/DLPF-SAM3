"""Prepare upstream repositories and open pretrained assets as an explicit step."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

from specification import ROOT, SOURCES, CLIP_URL, CLIP_SHA, DINO_URL, WORDNET_URL


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def verify_checkout(path, commit):
    if git(path, "rev-parse", "HEAD") != commit or git(path, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"UPSTREAM_CHECKOUT_NOT_PINNED_OR_CLEAN:{path}")


def checkout(path, url, commit):
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(path)], check=True)
    try:
        verify_checkout(path, commit)
    except subprocess.CalledProcessError:
        subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", url, commit], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD"], check=True)
    verify_checkout(path, commit)
    print(f"SOURCE_READY {path} {commit}", flush=True)


def download(path, url, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"DOWNLOAD {url} -> {path}", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".download-", delete=False) as temporary:
            temp = Path(temporary.name)
            try:
                with urllib.request.urlopen(url, timeout=90) as response:
                    shutil.copyfileobj(response, temporary, length=1024**2)
                temporary.close()
                if expected and sha(temp) != expected:
                    raise ValueError(f"CHECKPOINT_HASH:{path}")
                temp.rename(path)
            finally:
                temp.unlink(missing_ok=True)
    digest = sha(path)
    if not path.stat().st_size or (expected and digest != expected):
        raise ValueError(f"EXISTING_ASSET_INVALID:{path}")
    print(f"ASSET_READY {path} {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "efficiency_baselines_assets_20261124")
    parser.add_argument("--methods", choices=(*SOURCES, "activesam"), nargs="+",
                        default=("cass", "segearth", "activesam"))
    args = parser.parse_args()
    for method in args.methods:
        if method in SOURCES:
            checkout(args.assets / method, *SOURCES[method])
        if method == "cass":
            download(args.assets / "weights/ViT-B-16.pt", CLIP_URL, CLIP_SHA)
            download(args.assets / "weights/dino_vitbase8_pretrain.pth", DINO_URL)
        if method == "activesam":
            download(args.assets / "nltk_data/corpora/wordnet.zip", WORDNET_URL)


if __name__ == "__main__":
    main()
