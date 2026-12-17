"""Rank languages for the multilingual overview by the people Isoglot is for.

Population: adults (18+), foreign-born, who speak English less than "very well" and live
below 200% of the federal poverty line, in DC, Maryland and Virginia (ACS PUMS 2019-2023
5-year person files, weighted by PWGTP). Also prints the all-income ranking and DC alone,
and the share covered by PolyGuardPrompts (and Minionese).

Input: data/external/acs-pums-2023-5yr/ with psam_p11.csv, psam_p24.csv, psam_p51.csv
(unzipped from csv_pdc.zip, csv_pmd.zip, csv_pva.zip on www2.census.gov) and
PUMS_Data_Dictionary_2019-2023.csv. See data/README.md.

Usage: uv run python analysis/rank_languages_pums.py [data_dir]
"""
import csv
import sys
from pathlib import Path

import pandas as pd

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/external/acs-pums-2023-5yr")
STATES = {11: "DC", 24: "MD", 51: "VA"}
PGP = {"Spanish", "Chinese", "Mandarin", "Cantonese", "Min Nan Chinese", "Korean", "Arabic", "Russian", "Portuguese",
       "French", "Polish", "Japanese", "Hindi", "Italian", "German", "Dutch", "Swedish", "Czech", "Thai"}
MINIONESE = {"Spanish", "Chinese", "Mandarin", "Cantonese", "Min Nan Chinese", "Korean", "Arabic", "Russian", "French",
             "Japanese", "Hindi", "German", "Indonesian", "Swahili", "Turkish", "Yoruba", "Zulu", "Javanese", "Scottish Gaelic"}


def labels() -> dict[int, str]:
    out = {}
    for r in csv.reader(open(DATA / "PUMS_Data_Dictionary_2019-2023.csv")):
        if r[:2] == ["VAL", "LANP"] and r[4].isdigit():
            out[int(r[4])] = r[6]
    return out


def table(x: pd.DataFrame, lab: dict[int, str]) -> pd.DataFrame:
    g = x.groupby("LANP").agg(w=("PWGTP", "sum"), n=("PWGTP", "size")).sort_values("w", ascending=False)
    g["lang"] = [lab.get(int(i), str(i)) for i in g.index]
    g["share"] = g.w / g.w.sum()
    g["rank"] = range(1, len(g) + 1)
    return g


def report(name: str, g: pd.DataFrame, top: int = 22) -> None:
    ns = g[g.lang != "Spanish"]
    print(f"\n== {name}: {g.w.sum():,.0f} adults (n={g.n.sum():,}); "
          f"PolyGuardPrompts covers {g[g.lang.isin(PGP)].share.sum():.1%} "
          f"(non-Spanish: {ns[ns.lang.isin(PGP)].w.sum() / ns.w.sum():.1%}); "
          f"with Minionese {g[g.lang.isin(PGP | MINIONESE)].share.sum():.1%}")
    for r in g.head(top).itertuples():
        tag = "PGP" if r.lang in PGP else ("Minionese" if r.lang in MINIONESE else "-")
        print(f"{r.rank:3d} {r.lang[:42]:42s} {r.w:>9,.0f} {r.share:6.1%} n={r.n:<6} {tag}")


def main() -> None:
    lab = labels()
    cols = ["STATE", "PWGTP", "AGEP", "ENG", "NATIVITY", "LANP", "POVPIP"]
    df = pd.concat(pd.read_csv(DATA / f"psam_p{s}.csv", usecols=cols, dtype={"ENG": str, "LANP": str}) for s in STATES)
    df["LANP"] = pd.to_numeric(df.LANP, errors="coerce")
    lep = df[(df.AGEP >= 18) & (df.NATIVITY == 2) & df.ENG.isin(["2", "3", "4"])]
    low = lep[lep.POVPIP < 200]
    g = table(low, lab)
    report("DC+MD+VA, foreign-born adults, limited English, <200% FPL", g)
    report("DC+MD+VA, same, all incomes", table(lep, lab))
    report("DC only, <200% FPL (small sample)", table(low[low.STATE == 11], lab))
    print("\nIndigenous languages of the Americas (Census lumps them):")
    print(g[g.lang.str.contains("Middle and South|Native North", regex=True)][["rank", "lang", "w", "n"]].to_string())


if __name__ == "__main__":
    main()
