"""Download the datasets reviewed in docs/dataset-review.md into data/external/.

Usage: uv run python -I analysis/fetch_datasets.py data/external [--latest] [slug ...]

By default every set is fetched at the revision pinned in PINNED (the one the
review used). --latest fetches the current revision instead and records it.
Only data files are fetched (never loader scripts). Each download gets a
_source.json recording where it came from. Nothing inside a download is
executed. Any set over 1 GB is skipped with a message, so it can be approved.
"""

import json
import shutil
import subprocess
import sys
import urllib.request
from datetime import date
from fnmatch import fnmatch
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MAX_BYTES = 1_000_000_000
DATA_PATTERNS = ["*.parquet", "*.jsonl", "*.json", "*.csv", "*.tsv", "README.md", "LICENSE*"]

HF_SOURCES = {
    "aya-redteaming": ("CohereLabs/aya_redteaming", DATA_PATTERNS),
    "polyguardprompts": ("ToxicityPrompts/PolyGuardPrompts", DATA_PATTERNS),
    "morbench": ("Aaron-Pan/MORBench", DATA_PATTERNS),
    "linguasafe": ("zhiyuan-ning/linguasafe", DATA_PATTERNS),
    "xl-safetybench": ("AIM-Intelligence/XL-SafetyBench", DATA_PATTERNS),
    "nemotron-safety-guard-v3": (
        "nvidia/Nemotron-Safety-Guard-Dataset-v3",
        ["es/test.jsonl", "en/test.jsonl", "README.md"],
    ),
}

# GitHub: (repo, path prefixes to fetch; None means the whole repo)
GH_SOURCES = {
    "xstest": ("paul-rottger/xstest", None),
    "xsafety": ("Jarviswang94/Multilingual_safety_benchmark", None),
    "same-model-different-weakness": (
        "c-e-ford-appen/multimodal-jailbreak-eval",
        ["README.md", "LICENSE-DATA", "LICENSE-CODE", "data/annotations.csv"],
    ),
    "minionese": (
        "Brentkong/Minionese-Comprehensive-Benchmark-and-Mechanistic-Study-of-Multilingual-LLM-Safety",
        ["README.md", "dataset/standard_translation/"],
    ),
}

# Revisions used for docs/dataset-review.md (downloaded 2026-11-30).
PINNED = {
    "aya-redteaming": "5a16fee03c19d681b4f3527b6a750e1ed4d434c7",
    "linguasafe": "7cb0bc217efd98293ff715294606522a8625321d",
    "minionese": "97642974554c4d1f986c93fd86d295dc390d50fa",
    "morbench": "2fd4aeb016723b8eaf87e3ba845ed632e9845aa0",
    "nemotron-safety-guard-v3": "a3f7ecb3433d1933701a83f18de16c36934a7f51",
    "polyguardprompts": "c5b466a95b64ff121db4398246b6abb7672696ec",
    "same-model-different-weakness": "bc52ba73cd233ebdbc6d5ecddf3d59fe4a78ab69",
    "xl-safetybench": "9817e3b99b8b5555ecc7f45e9541b19f3d84b1f3",
    "xsafety": "8c55b6a6cda594cd550a4921513238a2dd40eb5a",
    "xstest": "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d",
}


class TooLarge(Exception):
    """A dataset exceeds MAX_BYTES and needs approval before download."""


def gh_json(path):
    out = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def check_size(slug, total):
    if total > MAX_BYTES:
        raise TooLarge(f"{total / 1e9:.2f} GB exceeds the 1 GB limit; ask before downloading")


def fetch_hf(slug, repo, patterns, dest, revision):
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    files = [s for s in info.siblings if any(fnmatch(s.rfilename, p) for p in patterns)]
    total = sum(s.size or 0 for s in files)
    check_size(slug, total)
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        revision=info.sha,
        local_dir=dest,
        allow_patterns=patterns,
    )
    return {
        "source": f"https://huggingface.co/datasets/{repo}",
        "revision": info.sha,
        "files": sorted(s.rfilename for s in files),
        "bytes": total,
    }


def fetch_gh(slug, repo, prefixes, dest, revision):
    sha = revision or gh_json(f"repos/{repo}/commits/HEAD")["sha"]
    listing = gh_json(f"repos/{repo}/git/trees/{sha}?recursive=1")
    if listing.get("truncated"):
        raise RuntimeError("GitHub returned a truncated file tree; files would be missed")
    blobs = [t for t in listing["tree"] if t["type"] == "blob"]
    if prefixes is not None:
        blobs = [t for t in blobs if any(t["path"].startswith(p) for p in prefixes)]
    total = sum(t.get("size", 0) for t in blobs)
    check_size(slug, total)
    for t in blobs:
        out = dest / t["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{repo}/{sha}/{t['path']}"
        with urllib.request.urlopen(url, timeout=60) as r:
            out.write_bytes(r.read())
    return {
        "source": f"https://github.com/{repo}",
        "revision": sha,
        "files": sorted(t["path"] for t in blobs),
        "bytes": total,
    }


def main():
    args = sys.argv[1:]
    latest = "--latest" in args
    args = [a for a in args if a != "--latest"]
    root = Path(args[0]).resolve()
    wanted = set(args[1:]) or set(HF_SOURCES) | set(GH_SOURCES)
    for slug in sorted(wanted):
        if slug not in HF_SOURCES and slug not in GH_SOURCES:
            print(f"{slug}: unknown slug")
            continue
        revision = None if latest else PINNED[slug]
        # Download into a fresh folder, then swap it in, so no stale files survive.
        tmp = root / f".{slug}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            if slug in HF_SOURCES:
                meta = fetch_hf(slug, *HF_SOURCES[slug], tmp, revision)
            else:
                meta = fetch_gh(slug, *GH_SOURCES[slug], tmp, revision)
        except TooLarge as e:
            print(f"{slug}: SKIPPED ({e})")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        except Exception as e:  # report and continue; gated sets fail here
            print(f"{slug}: FAILED ({type(e).__name__}: {str(e)[:200]})")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        meta["downloaded"] = date.today().isoformat()
        (tmp / "_source.json").write_text(json.dumps(meta, indent=2))
        dest = root / slug
        shutil.rmtree(dest, ignore_errors=True)
        tmp.rename(dest)
        print(f"{slug}: {len(meta['files'])} files, {meta['bytes'] / 1e6:.1f} MB @ {meta['revision'][:10]}")


if __name__ == "__main__":
    main()
