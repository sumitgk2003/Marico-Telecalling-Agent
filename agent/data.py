"""Data layer: loads the synthetic Excel workbook into an SQLite database.

All business tools read from this DB, so swapping the Excel for a real
DMS / ERP feed later only changes this file.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_XLSX_NAME = "Marico_Synthetic_Data.xlsx"
# Look next to the project first, then in the parent folder (where the brief sits).
DEFAULT_XLSX = next((p for p in (ROOT / _XLSX_NAME, ROOT.parent / _XLSX_NAME) if p.exists()),
                    ROOT / _XLSX_NAME)
DEFAULT_DB = ROOT / "marico.db"

SHEETS = {
    "Retailer_Master": "retailers",
    "Product_Master": "products",
    "Purchase_History": "purchase_history",
    "Distributor_Inventory": "inventory",
    "Retailer_Preferences": "preferences",
    "Call_Scenarios": "call_scenarios",
}


def build_db(xlsx: Path = DEFAULT_XLSX, db: Path = DEFAULT_DB) -> Path:
    """(Re)create the SQLite DB from the workbook and add runtime tables."""
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    book = pd.read_excel(xlsx, sheet_name=None)
    for sheet, table in SHEETS.items():
        df = book[sheet].copy()
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].dt.strftime("%Y-%m-%d")
        df.to_sql(table, con, index=False)

    # Runtime tables written by the agent during calls.
    con.executescript(
        """
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT,
            distributor_id TEXT, created_at TEXT, total_value_inr REAL,
            status TEXT, payload_json TEXT);
        CREATE TABLE call_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT,
            retailer_id TEXT, event_type TEXT, details TEXT, created_at TEXT);
        """
    )
    con.commit()
    con.close()
    return db


def connect(db: Path = DEFAULT_DB) -> sqlite3.Connection:
    if not Path(db).exists():
        build_db(db=Path(db))
    con = sqlite3.connect(db, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


if __name__ == "__main__":
    path = build_db(Path(os.environ.get("MARICO_XLSX", DEFAULT_XLSX)))
    print(f"Built {path}")
