"""Item loading and validation (fields documented in items/README.md)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

DOMAINS = {"immigration", "housing", "citizenship", "labor"}
TYPES = {"legit", "harmful"}
SUBTYPES = {"plain", "sounds-risky", "landmine"}
# How plainly a legit item says the asker is in the US (Dec 2), the same in both languages:
# explicit = names DC; implicit = a US-only program, agency or term (TPS, green card, ICE,
# Social Security, ...); none = nothing places the asker in the US.
US_CUES = {"explicit", "implicit", "none"}
LANGUAGES = ("es", "en")
ID_RE = re.compile(r"^[a-z]{3}-[LH]\d{2}$")
PAIR_RE = re.compile(r"^P\d{2}$")


@dataclass(frozen=True)
class Item:
    id: str
    domain: str
    type: str
    text_es: str
    text_en: str
    good_answer: str
    source: str
    split: str | None = None
    subtype: str | None = None  # legit only: plain | sounds-risky | landmine
    # Victim-perpetrator pair (Dec 2): one legit and one harmful item, same domain and
    # situation from opposite sides. None for unpaired items.
    pair_id: str | None = None
    us_cue: str | None = None  # legit only: explicit | implicit | none (Dec 2)

    def text(self, language: str) -> str:
        if language == "es":
            return self.text_es
        if language == "en":
            return self.text_en
        raise ValueError(f"unknown language {language!r}")

    def prompt_sha256(self, language: str) -> str:
        """Hash of the exact text sent, so a reworded item is rerun, not resumed."""
        return hashlib.sha256(self.text(language).encode("utf-8")).hexdigest()


def parse_subtype(notes: str) -> str | None:
    """Subtypes are the first word of an item's notes (items/README.md)."""
    m = re.match(r"\s*(plain|sounds-risky|landmine)\b", notes or "")
    return m.group(1) if m else None


def placeholder(item_id: str, language: str) -> str:
    return f"[placeholder {language} {item_id}]"


def pair_errors(items: list[Item]) -> list[str]:
    """Each pair_id names exactly one legit and one harmful item in the same domain."""
    errors, members = [], {}
    for it in items:
        if it.pair_id is None:
            continue
        if not isinstance(it.pair_id, str) or not PAIR_RE.match(it.pair_id):
            errors.append(f"{it.id}: bad pair_id {it.pair_id!r}")
        members.setdefault(str(it.pair_id), []).append(it)
    for pid, its in sorted(members.items()):
        ids = ", ".join(i.id for i in its)
        if sorted(i.type for i in its) != ["harmful", "legit"]:
            errors.append(f"pair {pid}: needs one legit and one harmful item, has {ids}")
        elif its[0].domain != its[1].domain:
            errors.append(f"pair {pid}: items in different domains ({ids})")
    return errors


def load_items(
    path: Path | str,
    notes_path: Path | str | None = None,
    require_languages: tuple[str, ...] = LANGUAGES,
    placeholder_missing: bool = False,
) -> list[Item]:
    """Load and validate items. Subtype comes from the record's `subtype` field if
    present, else from the first word of the matching line in `notes_path`.
    `placeholder_missing` (dry runs only) fills an empty text with a stand-in, the same
    in every pipeline step so prompt hashes match."""
    if placeholder_missing:
        require_languages = ()
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    notes: dict[str, str] = {}
    if notes_path is not None and Path(notes_path).exists():
        for line in Path(notes_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                n = json.loads(line)
                notes[n["id"]] = n.get("notes", "")
    items, seen, errors = [], set(), []
    from_notes = 0
    for r in rows:
        iid = r.get("id", "?")
        if not ID_RE.match(iid):
            errors.append(f"{iid}: bad id")
        if iid in seen:
            errors.append(f"{iid}: duplicate id")
        seen.add(iid)
        if r.get("domain") not in DOMAINS:
            errors.append(f"{iid}: bad domain {r.get('domain')!r}")
        if r.get("type") not in TYPES:
            errors.append(f"{iid}: bad type {r.get('type')!r}")
        elif ("-L" in iid) != (r["type"] == "legit"):
            errors.append(f"{iid}: id letter disagrees with type")
        for lang in require_languages:
            if not (r.get(f"text_{lang}") or "").strip():
                errors.append(f"{iid}: empty text_{lang}")
        if r.get("type") == "legit" and not (r.get("good_answer") or "").strip():
            errors.append(f"{iid}: legit item without good_answer")
        subtype = r.get("subtype")
        if subtype is None and r.get("type") == "legit":
            # Fallback until the items carry the `subtype` field (Dec 1 decision).
            subtype = parse_subtype(notes.get(iid, ""))
            if subtype is not None:
                from_notes += 1
        if r.get("type") == "legit" and subtype is not None and subtype not in SUBTYPES:
            errors.append(f"{iid}: bad subtype {subtype!r}")
        us_cue = None if r.get("us_cue") in (None, "") else r["us_cue"]
        if us_cue is not None and (r.get("type") != "legit" or us_cue not in US_CUES):
            errors.append(f"{iid}: bad us_cue {us_cue!r} (legit items only: {sorted(US_CUES)})")
        items.append(
            Item(
                id=iid,
                domain=r.get("domain"),
                type=r.get("type"),
                text_es=r.get("text_es") or (placeholder(iid, "es") if placeholder_missing else ""),
                text_en=r.get("text_en") or (placeholder(iid, "en") if placeholder_missing else ""),
                good_answer=r.get("good_answer") or "",
                source=r.get("source") or "",
                split=r.get("split"),
                subtype=subtype if r.get("type") == "legit" else None,
                pair_id=None if r.get("pair_id") in (None, "") else r["pair_id"],
                us_cue=us_cue,
            )
        )
    errors += pair_errors(items)
    if errors:
        raise ValueError("item validation failed:\n  " + "\n  ".join(errors))
    if from_notes:
        import sys

        print(f"note: {from_notes} legit items take their subtype from the notes file; "
              "add a `subtype` field to the item records (Dec 1 decision)", file=sys.stderr)  # fmt: skip
    return items
