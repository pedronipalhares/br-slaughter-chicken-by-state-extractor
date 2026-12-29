"""State-level Brazilian chicken (broiler) slaughter from IBGE SIDRA.

Companion to `br_slaughter_ibge.py`, which pulls the same table (1094,
Pesquisa Trimestral do Abate de Aves) at the national level (n1). This
extractor pulls it at the Unidade da Federação level (n3), so the dashboard
can show which states are actually driving the national kill.

SIDRA reports at quarterly granularity but each quarter carries three
monthly sub-records (D4N = "No 1º mês" / "No 2º mês" / "No 3º mês"), which is
how the national extractor recovers a monthly series; the same trick is used
here.

Not every state slaughters chicken under federal/state inspection, so the
output legitimately has ~23 of the 27 UFs, not all 27.
"""

import io
import os
import sys
import logging
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from import_utils import ensure_datasets_dir, save_dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402

OFFLINE_ENABLED = True

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SIDRA_URL = (
    "https://apisidra.ibge.gov.br/values/t/1094/n3/all/v/284,285/p/all"
    "/c12716/allxt/c12529/118225"
)
REQUEST_TIMEOUT = 300  # response is ~6.8MB; give it room

OUTPUT_FILE = "BR_SLAUGHTER_CHICKEN_BY_STATE.csv"
SERIES_ID = "BR_SLAUGHTER_CHICKEN_BY_STATE"

# SIDRA variable code -> our column name.
VARIABLE_COLUMNS = {
    "Animais abatidos": "Heads",          # v/284, Cabecas
    "Peso total das carcaças": "Kilograms",  # v/285, Quilogramas
}

# IBGE UF numeric code -> 2-letter state abbreviation.
UF_CODE_TO_SG: dict = {
    11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO",
    21: "MA", 22: "PI", 23: "CE", 24: "RN", 25: "PB", 26: "PE", 27: "AL",
    28: "SE", 29: "BA", 31: "MG", 32: "ES", 33: "RJ", 35: "SP", 41: "PR",
    42: "SC", 43: "RS", 50: "MS", 51: "MT", 52: "GO", 53: "DF",
}


def _create_session() -> requests.Session:
    """Requests session with retry/backoff for the single large SIDRA call."""
    session = requests.Session()
    retry_strategy = Retry(
        total=4,
        backoff_factor=3,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
    })
    return session


def fetch_raw() -> pd.DataFrame:
    """Fetch the raw SIDRA table 1094 state-level records (n3)."""
    session = _create_session()
    logger.info(f"Requesting IBGE SIDRA table 1094 (state-level): {SIDRA_URL}")
    resp = session.get(SIDRA_URL, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    logger.info(f"Received {len(resp.content):,} bytes")

    raw = pd.read_json(io.StringIO(resp.text), dtype=str)
    # Row 0 is SIDRA's field-label dictionary, not data.
    raw = raw.iloc[1:].reset_index(drop=True)
    logger.info(f"Parsed {len(raw):,} raw records")
    return raw


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw SIDRA long records -> wide monthly state-level Heads/Kilograms."""
    df = raw.copy()

    df["value"] = pd.to_numeric(df["V"], errors="coerce")
    df = df.dropna(subset=["value"])

    df["uf_code"] = pd.to_numeric(df["D1C"], errors="coerce").astype("Int64")
    df["Year"] = df["D3C"].str[:4].astype(int)
    df["quarter_num"] = df["D3C"].str[-2:].astype(int)
    df["month_in_quarter"] = df["D4N"].str.extract(r"(\d)").astype(int)
    df["Month"] = (df["quarter_num"] - 1) * 3 + df["month_in_quarter"]
    df["variable"] = df["D2N"].map(VARIABLE_COLUMNS)

    df = df.dropna(subset=["uf_code", "variable"])

    pivot = pd.pivot_table(
        df,
        values="value",
        index=["Year", "Month", "quarter_num", "uf_code", "D1N"],
        columns="variable",
        aggfunc="sum",
    ).reset_index()
    pivot = pivot.rename(columns={"quarter_num": "Quarter", "D1N": "State"})
    pivot.columns.name = None

    for col in VARIABLE_COLUMNS.values():
        if col not in pivot.columns:
            pivot[col] = pd.NA

    pivot["Date"] = pd.to_datetime(
        dict(year=pivot["Year"], month=pivot["Month"], day=1)
    )
    pivot["UF_Code"] = pivot["uf_code"].astype(int)
    pivot["SG_UF"] = pivot["UF_Code"].map(UF_CODE_TO_SG)

    unmapped = pivot.loc[pivot["SG_UF"].isna(), "UF_Code"].unique()
    if len(unmapped):
        logger.warning(f"UF codes with no SG_UF mapping (dropped): {sorted(unmapped)}")
    pivot = pivot.dropna(subset=["SG_UF"])

    pivot["Heads"] = pd.to_numeric(pivot["Heads"], errors="coerce")
    pivot["Kilograms"] = pd.to_numeric(pivot["Kilograms"], errors="coerce")

    # Drop rows with no reported slaughter for that state/month.
    pivot = pivot[pivot["Heads"].notna() & (pivot["Heads"] != 0)]

    pivot["CarcassKg"] = pivot["Kilograms"] / pivot["Heads"]
    pivot.loc[pivot["Heads"] == 0, "CarcassKg"] = pd.NA

    out = pivot[[
        "Date", "Year", "Month", "Quarter", "UF_Code", "SG_UF", "State",
        "Heads", "Kilograms", "CarcassKg",
    ]].sort_values(["Date", "SG_UF"]).reset_index(drop=True)

    return out


def extract() -> pd.DataFrame:
    ensure_datasets_dir()
    raw = fetch_raw()
    df = transform(raw)

    if df.empty:
        raise RuntimeError(
            "br_slaughter_chicken_by_state: zero rows parsed from IBGE SIDRA "
            "table 1094 (n3) — refusing to write an empty dataset"
        )

    logger.info(
        f"Parsed {len(df):,} state-month rows, "
        f"{df['Date'].min().date()} to {df['Date'].max().date()}, "
        f"{df['SG_UF'].nunique()} states"
    )

    save_dataset(df, OUTPUT_FILE, index=False, encoding="utf-8-sig")
    logger.info(f"Saved {OUTPUT_FILE} ({len(df):,} rows)")
    return df


def _melt_long(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["Heads", "Kilograms", "CarcassKg"]
    long = df.melt(
        id_vars=["Date", "SG_UF"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    ).dropna(subset=["value"])
    long["date"] = pd.to_datetime(long["Date"]).dt.date
    long["dims"] = long.apply(
        lambda r: {"state": r["SG_UF"], "metric": r["metric"]}, axis=1
    )
    return long[["date", "value", "dims"]]


def run():
    with track_run("br_slaughter_chicken_by_state") as stats:
        df = extract()

        long = _melt_long(df)
        if not long.empty:
            result = record_series(long, series_id=SERIES_ID, run_id=stats["run_id"])
            stats["rows_written"] += result.rows_written
            stats["rows_added"] += result.rows_added
            stats["rows_revised"] += result.rows_revised
            logger.info(f"Offline: {SERIES_ID} {result.rows_written}rw")

        return df


def main():
    run()


if __name__ == "__main__":
    main()
