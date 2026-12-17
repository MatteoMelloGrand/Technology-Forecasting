"""Shared helpers for the company notebooks in notebooks/companies/.

Paths
-----
ROOT      repository root (the folder that contains `src/` and `data/`)
PUBLIC    data/companies/        small, anonymised files that are committed
PRIVATE   big_data/companies/    raw TMM / SHAB extracts with names and purposes,
                                 never committed (big_data/ is in .gitignore).
                                 Override with the env variable TMM_PRIVATE_DATA,
                                 e.g. TMM_PRIVATE_DATA=~/tmm-forecasting/data/
KW_FILE   the filtered keyword list (cs_keywords_filtered.parquet), found either in
          data/keywords/ or in the repository root

Database
--------
The TMM warehouse URL is read from the env variable TMM_DB_URL (or from a `.env` file
in the repository root), e.g.
    TMM_DB_URL=postgresql+psycopg://<user>@<host>:5432/tmm_dwh_prod
The password stays in ~/.pgpass. Nothing about the database is written in the notebooks.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def find_root(start: Path | None = None) -> Path:
    """Return the repository root: the first folder, from `start` (default: cwd) upwards, that contains src/company_utils.py."""
    base = Path.cwd() if start is None else Path(start)
    for cand in [base, *base.parents, Path(__file__).resolve().parents[1]]:
        if (cand / "src" / "company_utils.py").exists():
            return cand
    raise FileNotFoundError("Run the notebook from inside the Technology-Forecasting repository.")


ROOT = find_root()
try:                                   # read .env before the folder settings below
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
PUBLIC = ROOT / "data" / "companies"
PRIVATE = Path(os.path.expanduser(os.environ.get("TMM_PRIVATE_DATA", ROOT / "big_data" / "companies")))
PUBLIC.mkdir(parents=True, exist_ok=True)
PRIVATE.mkdir(parents=True, exist_ok=True)

KW_FILE = next((p for p in [ROOT / "data" / "keywords" / "cs_keywords_filtered.parquet",
                            ROOT / "cs_keywords_filtered.parquet"] if p.exists()),
               ROOT / "cs_keywords_filtered.parquet")
TARGET_FILE = ROOT / "data" / "target" / "topic_share_field_2000_2025.parquet"


# ---------- database ----------
_engine = None


def engine():
    """SQLAlchemy engine for the read-only TMM warehouse (created on first use)."""
    global _engine
    if _engine is None:
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        url = os.environ.get("TMM_DB_URL")
        if not url:
            raise RuntimeError("Set TMM_DB_URL (see .env.example). Only needed when a cached file is missing.")
        from sqlalchemy import create_engine
        _engine = create_engine(url, connect_args={"options": "-c statement_timeout=7200000"})
    return _engine


def q(sql: str) -> pd.DataFrame:
    """Read-only query against the TMM warehouse."""
    from sqlalchemy import text
    return pd.read_sql(text(sql), engine())


def sql_array(values) -> str:
    """Format values as a PostgreSQL text array literal, e.g. ['a', 'b'] -> ARRAY['a','b']."""
    return "ARRAY[" + ",".join(f"'{v}'" for v in values) + "]"


# ---------- files ----------
def load_or_build(path, build, refresh: bool = False):
    """Load a saved snapshot, or build it once and save it.

    Database and API results are saved the first time, so a later
    "Restart & Run All" reuses exactly the same data (TMM changes over time).
    """
    path = Path(path)
    if path.exists() and not refresh:
        print("loaded", path.name)
        return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    df = build()
    (df.to_csv if path.suffix == ".csv" else df.to_parquet)(path, index=False)
    print("built and saved", path.name)
    return df


# ---------- small helpers ----------
def add_year(df: pd.DataFrame, col: str = "journal_date") -> pd.DataFrame:
    """Return a copy of df with a `year` column taken from the date column `col`."""
    return df.assign(year=pd.to_datetime(df[col]).dt.year)


def save_checked(df: pd.DataFrame, path) -> None:
    """Save a committed output; if the file exists, check it is unchanged instead of overwriting it.

    A rerun that gives different numbers is written next to it as `<name>_new.<ext>`,
    so the file used for the results is never replaced silently.
    """
    path = Path(path)
    read = pd.read_csv if path.suffix == ".csv" else pd.read_parquet
    write = lambda d, p: (d.to_csv if p.suffix == ".csv" else d.to_parquet)(p, index=False)
    if not path.exists():
        write(df, path)
        print("saved", path.name)
        return
    old = read(path)
    try:
        pd.testing.assert_frame_equal(old.reset_index(drop=True), df.reset_index(drop=True),
                                      check_dtype=False, check_exact=False)
        print(path.name, "unchanged")
    except AssertionError:
        new = path.with_name(path.stem + "_new" + path.suffix)
        write(df, new)
        print(f"{path.name} differs from this run: new version written as {new.name}")
