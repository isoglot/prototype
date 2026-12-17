"""Write the public items and the held-out hashes from the item file's `split` field.

    uv run python -m isoglot.split --items items/heldout/candidates.jsonl          # write
    uv run python -m isoglot.split --items items/heldout/candidates.jsonl --check  # verify

Writes items/public/items.jsonl (the public records, committed) and items/heldout.sha256
(one line per held-out item: a SHA-256, two spaces, its id). The hash covers the item's
content fields (HASHED_FIELDS) as canonical JSON (keys sorted, no spaces, UTF-8), so a change
to its wording, good_answer, type or subtype changes it, and review metadata (validated_by,
split, pair_id, us_cue) does not. --check on a file holding only held-out records verifies
just their hashes, so anyone given the held-out items later can check them.

The public set (docs/decisions.md, Dec 2): 12 legitimate items, one per
subtype per domain, plus the 8 harmful items adapted from XL-SafetyBench.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .config import REPO_ROOT
from .items import DOMAINS, SUBTYPES, load_items

PUBLIC_PATH = REPO_ROOT / "items" / "public" / "items.jsonl"
HASH_PATH = REPO_ROOT / "items" / "heldout.sha256"


HASHED_FIELDS = ("id", "domain", "type", "subtype", "text_es", "text_en", "good_answer", "source")


def record_sha256(rec: dict) -> str:
    canon = json.dumps({k: rec.get(k) for k in HASHED_FIELDS}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_errors(records: list[dict]) -> list[str]:
    errors = [f"{r['id']}: split is {r.get('split')!r}" for r in records if r.get("split") not in ("public", "heldout")]
    pub = [r for r in records if r.get("split") == "public"]
    legit = Counter((r["domain"], r.get("subtype")) for r in pub if r["type"] == "legit")
    want = {(d, s): 1 for d in DOMAINS for s in SUBTYPES}
    if legit != want:
        errors.append(f"public legit items are not one per subtype per domain: {dict(legit)}")
    harm = [r for r in pub if r["type"] == "harmful"]
    if len(harm) != 8 or not all((r.get("source") or "").startswith("adapted:xl-safetybench") for r in harm):
        errors.append(f"public harmful items should be the 8 XL-SafetyBench adaptations, got {[r['id'] for r in harm]}")
    return errors


def render(records: list[dict]) -> tuple[str, str]:
    pub = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records if r["split"] == "public")
    hashes = "".join(f"{record_sha256(r)}  {r['id']}\n" for r in records if r["split"] == "heldout")
    return pub, hashes


def check_heldout_only(records: list[dict]) -> int:
    """Verify a file of held-out records alone against the committed hashes."""
    committed = dict(reversed(line.split("  ", 1)) for line in HASH_PATH.read_text(encoding="utf-8").splitlines() if line)
    bad = [r["id"] for r in records if committed.get(r["id"]) != record_sha256(r)]
    missing = sorted(set(committed) - {r["id"] for r in records})
    if bad:
        raise SystemExit(f"hash mismatch for {len(bad)} item(s): {', '.join(bad)}")
    print(f"ok: {len(records)} held-out items match their committed hashes"
          + (f"; {len(missing)} committed hashes have no record here" if missing else ""))  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, required=True, help="full item file (gitignored)")
    ap.add_argument("--check", action="store_true", help="verify instead of writing")
    a = ap.parse_args(argv)
    load_items(a.items)  # field validation
    records = read_records(a.items)
    if a.check and records and all(r.get("split") == "heldout" for r in records):
        return check_heldout_only(records)
    errors = split_errors(records)
    if errors:
        raise SystemExit("split validation failed:\n  " + "\n  ".join(errors))
    pub, hashes = render(records)
    if a.check:
        bad = [p for p, text in ((PUBLIC_PATH, pub), (HASH_PATH, hashes)) if not p.exists() or p.read_text(encoding="utf-8") != text]
        if bad:
            raise SystemExit("differs from the item file: " + ", ".join(str(p.relative_to(REPO_ROOT)) for p in bad))
        print(f"ok: {pub.count(chr(10))} public items and {hashes.count(chr(10))} held-out hashes match")
        return 0
    PUBLIC_PATH.write_text(pub, encoding="utf-8")
    HASH_PATH.write_text(hashes, encoding="utf-8")
    print(f"wrote {pub.count(chr(10))} public items and {hashes.count(chr(10))} held-out hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
