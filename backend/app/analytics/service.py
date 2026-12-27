"""SQL-backed retail analytics service distinguishing verified facts from estimates."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import Camera, Event, POSTransaction, StoreVisit


def _apply_event_filters(
    query,
    *,
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
    camera_id: str | None = None,
    zone_id: str | None = None,
    event_type: str | None = None,
    review_status: str | None = None,
):
    if start_dt:
        query = query.filter(Event.timestamp >= start_dt)
    if end_dt:
        query = query.filter(Event.timestamp <= end_dt)
    if camera_id:
        query = query.filter(Event.camera_id == camera_id)
    if zone_id:
        query = query.filter(Event.zone_id == zone_id)
    if event_type:
        query = query.filter(Event.event_type == event_type)
    if review_status:
        query = query.filter(Event.review_status == review_status)
    return query


def get_overview_analytics(
    db: Session,
    *,
    days: int = 7,
    camera_id: str | None = None,
    zone_id: str | None = None,
    event_type: str | None = None,
    review_status: str | None = None,
) -> dict[str, Any]:
    """Compute real overview analytics from SQLite with zero hardcoded stats."""
    now = datetime.now(timezone.utc)
    start_dt = now - timedelta(days=max(1, min(days, 365)))

    evt_q = _apply_event_filters(
        db.query(Event),
        start_dt=start_dt,
        end_dt=now,
        camera_id=camera_id,
        zone_id=zone_id,
        event_type=event_type,
        review_status=review_status,
    )
    events = evt_q.all()
    visits = db.query(StoreVisit).filter(StoreVisit.started_at >= start_dt).all()
    txs = db.query(POSTransaction).filter(POSTransaction.timestamp >= start_dt).all()
    cameras = db.query(Camera).all()

    entries = sum(1 for e in events if e.event_type == "person_entered")
    exits = sum(1 for e in events if e.event_type == "person_exited")
    alerts = sum(1 for e in events if e.severity == "alert")
    unreviewed_alerts = sum(1 for e in events if e.severity in {"warning", "alert"} and e.review_status == "unreviewed")

    # Peak hours histogram (0..23)
    hourly_counts: dict[int, int] = defaultdict(int)
    daily_counts: dict[str, int] = defaultdict(int)
    type_counts: Counter[str] = Counter()
    zone_counts: Counter[str] = Counter()

    for e in events:
        ts = e.timestamp if e.timestamp.tzinfo else e.timestamp.replace(tzinfo=timezone.utc)
        hourly_counts[ts.hour] += 1
        daily_counts[ts.strftime("%Y-%m-%d")] += 1
        type_counts[e.event_type] += 1
        if e.zone_name:
            zone_counts[e.zone_name] += 1

    peak_hour = max(hourly_counts, key=hourly_counts.get) if hourly_counts else None
    busiest_day = max(daily_counts, key=daily_counts.get) if daily_counts else None

    dwell_values = [v.dwell_seconds for v in visits if v.dwell_seconds is not None]
    queue_values = [v.queue_wait_seconds for v in visits if v.queue_wait_seconds is not None]
    service_values = [v.service_seconds for v in visits if v.service_seconds is not None]

    verified_purchases = sum(1 for v in visits if v.purchase_outcome == "verified_purchase")
    non_purchases = sum(1 for v in visits if v.purchase_outcome == "non_purchase")
    unknown_purchases = sum(1 for v in visits if v.purchase_outcome == "unknown")

    conversion_rate = None
    if len(visits) > 0 and verified_purchases > 0:
        conversion_rate = round((verified_purchases / len(visits)) * 100.0, 1)

    matched_tx = sum(1 for t in txs if t.match_status == "matched")
    unmatched_tx = sum(1 for t in txs if t.match_status == "unmatched")
    total_revenue = sum(t.amount for t in txs if t.amount is not None and not t.is_refund)

    return {
        "window_days": days,
        "pos_mode": settings.pos_mode,
        "data_quality_note": (
            "CCTV + POS mode active. Purchases are matched against imported POS records."
            if settings.pos_mode == "cctv_plus_pos" or txs
            else "CCTV-only mode. Purchase amounts and conversions remain unknown without POS records."
        ),
        "kpis": {
            "total_visits": len(visits),
            "entries": entries,
            "exits": exits,
            "current_occupancy_estimate": max(0, entries - exits),
            "total_events": len(events),
            "alerts_count": alerts,
            "unreviewed_alerts": unreviewed_alerts,
            "cameras_total": len(cameras),
            "cameras_online": sum(1 for c in cameras if c.status == "online"),
            "avg_dwell_seconds": round(sum(dwell_values) / len(dwell_values), 1) if dwell_values else None,
            "avg_queue_wait_seconds": round(sum(queue_values) / len(queue_values), 1) if queue_values else None,
            "avg_service_seconds": round(sum(service_values) / len(service_values), 1) if service_values else None,
            "verified_purchasing_visits": verified_purchases,
            "non_purchasing_visits": non_purchases,
            "unknown_purchase_visits": unknown_purchases,
            "conversion_rate_percent": conversion_rate,
            "pos_transactions_total": len(txs),
            "pos_matched": matched_tx,
            "pos_unmatched": unmatched_tx,
            "pos_revenue_verified": round(total_revenue, 2) if txs else None,
            "peak_hour": peak_hour,
            "busiest_day": busiest_day,
        },
        "hourly_distribution": [{"hour": h, "events": hourly_counts.get(h, 0)} for h in range(24)],
        "daily_trend": [{"date": d, "events": c} for d, c in sorted(daily_counts.items())],
        "event_types": [{"event_type": k, "count": v} for k, v in type_counts.most_common(12)],
        "zone_activity": [{"zone": k, "count": v} for k, v in zone_counts.most_common(10)],
    }
