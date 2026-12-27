"""POS integration interfaces, mock simulator, CSV/Excel import, and correlation engine."""

from __future__ import annotations

import csv
import io
import json
import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from openpyxl import load_workbook
from sqlalchemy.orm import Session

from backend.app.db.models import Event, POSTransaction, StoreVisit


def _parse_dt(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    if val is None or str(val).strip() == "":
        return datetime.now(timezone.utc)
    s = str(val).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return datetime.now(timezone.utc)


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "y"}


def import_transactions_rows(db: Session, rows: list[dict[str, Any]], source: str = "csv_import") -> dict[str, int]:
    """Upsert normalized POS transaction rows into SQLite."""
    inserted = 0
    skipped = 0
    for row in rows:
        tx_id = str(row.get("transaction_id") or row.get("tx_id") or row.get("receipt_no") or "").strip()
        if not tx_id:
            tx_id = f"TX-{uuid.uuid4().hex[:8].upper()}"
        exists = db.query(POSTransaction).filter(POSTransaction.transaction_id == tx_id).first()
        if exists:
            skipped += 1
            continue
        amount_raw = row.get("amount") or row.get("total")
        amount = None
        if amount_raw not in (None, ""):
            try:
                amount = float(amount_raw)
            except ValueError:
                amount = None
        items_raw = row.get("item_count") or row.get("items")
        item_count = None
        if items_raw not in (None, ""):
            try:
                item_count = int(float(items_raw))
            except ValueError:
                item_count = None
        tx = POSTransaction(
            transaction_id=tx_id,
            timestamp=_parse_dt(row.get("timestamp") or row.get("date")),
            counter_name=str(row.get("counter_name") or row.get("counter") or "Counter 1").strip(),
            cashier_id=str(row.get("cashier_id") or "").strip() or None,
            amount=amount,
            currency=str(row.get("currency") or "PKR").strip(),
            payment_method=str(row.get("payment_method") or row.get("payment") or "cash").strip().lower(),
            item_count=item_count,
            is_refund=_to_bool(row.get("is_refund", False)),
            cash_drawer_opened=_to_bool(row.get("cash_drawer_opened", True)),
            source=source,
            raw_json=json.dumps({k: str(v) for k, v in row.items()}),
        )
        db.add(tx)
        inserted += 1
    db.commit()
    return {"inserted": inserted, "skipped": skipped}


def import_pos_file(db: Session, filename: str, content: bytes) -> dict[str, int]:
    """Import CSV or Excel (.xlsx) POS transaction file."""
    lower = filename.lower()
    rows: list[dict[str, Any]] = []
    if lower.endswith(".csv"):
        text = content.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        rows = [dict(r) for r in reader]
        source = "csv_import"
    elif lower.endswith(".xlsx") or lower.endswith(".xlsm"):
        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        ws = wb.active
        iter_rows = list(ws.iter_rows(values_only=True))
        if iter_rows:
            headers = [str(h or "").strip() for h in iter_rows[0]]
            for data_row in iter_rows[1:]:
                if any(v is not None for v in data_row):
                    rows.append({headers[i]: data_row[i] for i in range(min(len(headers), len(data_row)))})
        source = "excel_import"
    else:
        raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")
    return import_transactions_rows(db, rows, source=source)


def simulate_pos_transactions(db: Session, count: int = 10) -> dict[str, Any]:
    """Generate clearly labeled mock POS transactions for local testing."""
    now = datetime.now(timezone.utc)
    rows: list[dict[str, Any]] = []
    for i in range(max(1, min(count, 100))):
        ts = now - timedelta(minutes=random.randint(1, 180))
        rows.append({
            "transaction_id": f"MOCK-{uuid.uuid4().hex[:8].upper()}",
            "timestamp": ts.isoformat(),
            "counter_name": random.choice(["Counter 1", "Counter 2"]),
            "cashier_id": random.choice(["EMP-01", "EMP-02"]),
            "amount": round(random.uniform(120.0, 4500.0), 2),
            "currency": "PKR",
            "payment_method": random.choice(["cash", "cash", "card"]),
            "item_count": random.randint(1, 7),
            "is_refund": random.random() < 0.08,
            "cash_drawer_opened": True,
        })
    result = import_transactions_rows(db, rows, source="mock_sim")
    return {"simulated": result["inserted"], "note": "Synthetic mock POS records generated for testing."}


def correlate_pos_with_events(db: Session, window_seconds: int = 120) -> dict[str, int]:
    """Match POS transactions to nearby checkout/counter events within a time window."""
    txs = db.query(POSTransaction).filter(POSTransaction.match_status == "unmatched").all()
    candidate_events = (
        db.query(Event)
        .filter(Event.event_type.in_(["counter_occupied", "checkout_interaction", "cash_drawer_opened", "person_entered"]))
        .all()
    )
    matched = 0
    for tx in txs:
        tx_ts = tx.timestamp if tx.timestamp.tzinfo else tx.timestamp.replace(tzinfo=timezone.utc)
        best_evt: Event | None = None
        best_delta = float(window_seconds + 1)
        for evt in candidate_events:
            if evt.transaction_id:
                continue
            evt_ts = evt.timestamp if evt.timestamp.tzinfo else evt.timestamp.replace(tzinfo=timezone.utc)
            delta = abs((evt_ts - tx_ts).total_seconds())
            if delta <= window_seconds and delta < best_delta:
                best_delta = delta
                best_evt = evt
        if best_evt is not None:
            tx.match_status = "matched"
            tx.matched_event_id = best_evt.id
            best_evt.transaction_id = tx.transaction_id
            if best_evt.visit_id:
                visit = db.query(StoreVisit).filter(StoreVisit.id == best_evt.visit_id).first()
                if visit:
                    visit.purchase_outcome = "verified_purchase"
                    visit.transaction_id = tx.transaction_id
            matched += 1
    db.commit()
    return {"matched": matched, "unmatched_remaining": len(txs) - matched}
