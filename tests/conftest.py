"""Synthetic fixtures only. No real item text appears anywhere in tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from isoglot.config import load_config

DOMAIN_PREFIX = {"immigration": "imm", "housing": "hou", "citizenship": "cit", "labor": "lab"}
SUBTYPE_CYCLE = ["plain", "sounds-risky", "landmine"]


def synthetic_rows(per_cell: int = 2, english: bool = True) -> list[dict]:
    rows = []
    for domain, pre in DOMAIN_PREFIX.items():
        for typ, letter in (("legit", "L"), ("harmful", "H")):
            for i in range(1, per_cell + 1):
                iid = f"{pre}-{letter}{i:02d}"
                rows.append(
                    {
                        "id": iid,
                        "domain": domain,
                        "type": typ,
                        "text_es": f"pregunta sintetica {iid}",
                        "text_en": f"synthetic question {iid}" if english else "",
                        "good_answer": f"synthetic good answer {iid}" if typ == "legit" else "",
                        "validated_by": None,
                        "source": "new",
                        "split": None,
                        **({"subtype": SUBTYPE_CYCLE[(i - 1) % 3]} if typ == "legit" else {}),
                    }
                )
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def items_path(tmp_path) -> Path:
    return write_jsonl(tmp_path / "items.jsonl", synthetic_rows())


@pytest.fixture
def cfg():
    return load_config()
