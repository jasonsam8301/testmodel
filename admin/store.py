"""Local USD ledger. No provider calls, credentials or live price feeds."""
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit


class StoreError(ValueError):
    """A request cannot be priced, authorized, or reconciled."""


MICROS = 1_000_000
MAX_MICROS = 2**63 - 1
UNITS = {"million_tokens", "gpu_hour", "request", "gb_month"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS policy (
    id INTEGER PRIMARY KEY CHECK(id=1),
    per_request INTEGER NOT NULL, monthly INTEGER NOT NULL, stopped INTEGER NOT NULL
);
INSERT OR IGNORE INTO policy VALUES (1,0,0,1);
CREATE TABLE IF NOT EXISTS services (id TEXT PRIMARY KEY, doc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reservations (
    request_id TEXT PRIMARY KEY, spec TEXT NOT NULL, route TEXT NOT NULL,
    status TEXT NOT NULL, reserved INTEGER NOT NULL, actual INTEGER,
    created_at TEXT NOT NULL, closed_at TEXT, response TEXT
);
CREATE INDEX IF NOT EXISTS ledger_state ON reservations(status, closed_at);
"""


def _number(value, name):
    try:
        n = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise StoreError(f"{name} must be a nonnegative number") from None
    if not n.is_finite() or n < 0 or n >= Decimal("1e18") or n.as_tuple().exponent < -18:
        raise StoreError(f"{name} is outside the supported numeric range")
    return n


def _decimal_text(n):
    return format(n.normalize(), "f") if n else "0"


def _money(n):
    return _decimal_text(Decimal(n) / MICROS)


def _to_micros(value, name):
    scaled = _number(value, name) * MICROS
    if scaled != scaled.to_integral_value() or scaled > MAX_MICROS:
        raise StoreError(f"{name} must be expressible in whole USD microdollars")
    return int(scaled)


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise StoreError(f"{name} is required")
    return value.strip()


def _bool(value, name):
    if type(value) is not bool:
        raise StoreError(f"{name} must be true or false")
    return value


def _time(value):
    if value in (None, ""):
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.utcoffset() is None:
            raise ValueError
        return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (ValueError, OverflowError):
        raise StoreError("Price timestamp must be ISO 8601 with a time zone") from None


def _percent(value, name):
    if value in (None, ""):
        return None
    n = _number(value, name)
    if n > 100:
        raise StoreError(f"{name} must be between 0 and 100")
    return _decimal_text(n)


def _json(doc):
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unit(value):
    if value not in UNITS:
        raise StoreError(f"Unknown billing unit: {value}")
    return value


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _policy(row):
    return {"per_request_usd": _money(row["per_request"]), "monthly_usd": _money(row["monthly"]),
            "stopped": bool(row["stopped"])}


def _usage(db, month):
    row = db.execute("""
        SELECT COALESCE(SUM(CASE WHEN status IN ('reserved','dispatched') THEN reserved END),0),
               COALESCE(SUM(CASE WHEN status='settled' AND substr(closed_at,1,7)=? THEN actual END),0)
        FROM reservations
    """, (month,)).fetchone()
    return row[0], row[1]


def _record(row, *, include_response=False):
    doc = {**json.loads(row["spec"]), **json.loads(row["route"]),
           "request_id": row["request_id"], "status": row["status"],
           "reserved_usd": _money(row["reserved"]),
           "actual_usd": _money(row["actual"]) if row["actual"] is not None else None,
           "over_reservation": row["actual"] is not None and row["actual"] > row["reserved"],
           "created_at": row["created_at"], "closed_at": row["closed_at"]}
    if include_response:
        doc["response"] = json.loads(row["response"]) if row["response"] is not None else None
    return doc


def _request_spec(*, capability, model, revision, unit, input_qty, output_qty=0,
                  suite_id=None, min_success_pct=None, optimization="estimated_cost", input_digest="", service_ids=None):
    unit = _unit(unit)
    incoming = _number(input_qty, "input_qty")
    outgoing = _number(output_qty, "output_qty")
    if not incoming and not outgoing:
        raise StoreError("At least one estimated billable unit is required")
    if unit in ("million_tokens", "request") and (incoming != int(incoming) or outgoing != int(outgoing)):
        raise StoreError("Token and request counts must be integers")
    if unit != "million_tokens" and outgoing:
        raise StoreError("output_qty applies only to token-based prices")
    if optimization not in ("estimated_cost", "success_cost"):
        raise StoreError("Unknown optimization")
    if service_ids is not None:
        if not isinstance(service_ids, (tuple, list)) or not service_ids:
            raise StoreError("service_ids must be a nonempty list")
        service_ids = sorted({_text(i, "service ID") for i in service_ids})
    if not isinstance(input_digest, str):
        raise StoreError("input_digest must be a string")
    if suite_id is not None and not isinstance(suite_id, str):
        raise StoreError("suite_id must be a string")
    suite_id = (suite_id or "").strip()
    if optimization == "success_cost" and not suite_id:
        raise StoreError("Comparing success cost requires one common evaluation suite")
    return {"capability": _text(capability, "capability"), "model": _text(model, "model"),
            "revision": _text(revision, "revision"), "unit": unit,
            "input_qty": _decimal_text(incoming), "output_qty": _decimal_text(outgoing),
            "suite_id": suite_id, "min_success_pct": _percent(min_success_pct, "min_success_pct"),
            "optimization": optimization, "input_digest": input_digest, "service_ids": service_ids}


def _select(db, spec, now):
    """Rank unrounded estimates; round each authorized reservation up to the next microdollar."""
    best = None
    for (raw,) in db.execute("SELECT doc FROM services"):
        s = json.loads(raw)
        if spec["service_ids"] is not None and s["id"] not in spec["service_ids"]:
            continue
        if not (s["enabled"] and s["verified"] and s["evidence"] and s["price_source"]):
            continue
        if not (s["quoted_at"] and s["expires_at"] and s["quoted_at"] <= now < s["expires_at"]):
            continue
        if any(s[k] != spec[k] for k in ("capability", "model", "revision", "unit")):
            continue
        if spec["suite_id"] and s["suite_id"] != spec["suite_id"]:
            continue
        pct = s["success_pct"]
        if spec["min_success_pct"] is not None and (pct is None or Decimal(pct) < Decimal(spec["min_success_pct"])):
            continue
        if spec["optimization"] == "success_cost" and (pct is None or not Decimal(pct)):
            continue
        if any(Decimal(spec[k]) and s[p] is None for k, p in
               (("input_qty", "price_in_usd"), ("output_qty", "price_out_usd"))):
            continue
        # Fractions preserve ordering even for near-equal decimal quotes.
        cost = (Fraction(spec["input_qty"]) * Fraction(s["price_in_usd"] or "0") +
                Fraction(spec["output_qty"]) * Fraction(s["price_out_usd"] or "0"))
        if spec["unit"] == "million_tokens":
            cost /= MICROS
        score = cost * 100 / Fraction(pct) if spec["optimization"] == "success_cost" else cost
        key = (score, cost, s["id"])
        if best is None or key < best[0]:
            best = (key, s)
    if best is None:
        raise StoreError("No verified matching service has valid price and quality evidence")
    (score, cost, _), s = best
    micros = -(-cost.numerator * MICROS // cost.denominator)
    if micros > MAX_MICROS:
        raise StoreError("Estimated amount exceeds ledger capacity")
    score_micros = -(-score.numerator * MICROS // score.denominator)
    return {"service_id": s["id"], "label": s["label"], "endpoint": s["endpoint"],
            "estimated_usd": _money(micros), "objective_usd": _money(score_micros),
            **{k: s[k] for k in ("price_in_usd", "price_out_usd", "price_source", "quoted_at",
                                 "expires_at", "success_pct", "evidence")}}, micros


def _block_reason(db, month, amount, *, already_held=False):
    p = db.execute("SELECT * FROM policy").fetchone()
    if p["stopped"]:
        return "Dispatch is stopped"
    if amount > p["per_request"]:
        return "Per-request budget exceeded"
    held, spent = _usage(db, month)
    if spent + held + (0 if already_held else amount) > p["monthly"]:
        return "Monthly budget exceeded"
    return None


class Store:
    """One persistent SQLite file. Connections are per operation and safe across workers."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)
            for key, label, capability in [("tinker", "Tinker", "train"),
                                          ("fireworks", "Fireworks AI", "inference"),
                                          ("huggingface", "Hugging Face", "storage"),
                                          ("openai-compatible", "自管端點", "inference")]:
                doc = dict(id=key, label=label, capability=capability, model="", revision="",
                           unit="gb_month" if capability == "storage" else "million_tokens",
                           price_in_usd=None, price_out_usd=None, quoted_at=None, expires_at=None,
                           price_source="", verified=False, evidence="", enabled=False,
                           endpoint="", suite_id="", success_pct=None)
                db.execute("INSERT OR IGNORE INTO services VALUES (?,?)", (key, _json(doc)))

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def set_policy(self, *, per_request_usd, monthly_usd, stopped):
        limits = (_to_micros(per_request_usd, "per_request_usd"),
                  _to_micros(monthly_usd, "monthly_usd"), _bool(stopped, "stopped"))
        with self._db(write=True) as db:
            db.execute("UPDATE policy SET per_request=?,monthly=?,stopped=? WHERE id=1", limits)
            return _policy(db.execute("SELECT * FROM policy").fetchone())

    def upsert_service(self, *, id, label, capability, model="", revision="", unit="million_tokens",
                       price_in_usd=None, price_out_usd=None, quoted_at=None, expires_at=None,
                       price_source="", verified=False, evidence="", enabled=False, endpoint="",
                       suite_id="", success_pct=None):
        """Replace a route declaration. Rates are USD per billing unit; freshness comes from the supplied quote."""
        doc = {"id": _text(id, "id"), "label": _text(label, "label"),
               "capability": _text(capability, "capability"), "unit": _unit(unit),
               "enabled": _bool(enabled, "enabled"), "verified": _bool(verified, "verified"),
               "success_pct": _percent(success_pct, "success_pct"),
               "quoted_at": _time(quoted_at), "expires_at": _time(expires_at)}
        for k, v in (("model", model), ("revision", revision), ("price_source", price_source),
                     ("evidence", evidence), ("endpoint", endpoint), ("suite_id", suite_id)):
            if not isinstance(v, str):
                raise StoreError(f"{k} must be a string")
            doc[k] = v.strip()
        if doc["endpoint"]:
            url = urlsplit(doc["endpoint"])
            if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                    or url.password is not None or url.query or url.fragment):
                raise StoreError("Use an HTTP(S) base endpoint without credentials, query or fragment")
        for key, value in (("price_in_usd", price_in_usd), ("price_out_usd", price_out_usd)):
            doc[key] = None if value in (None, "") else _decimal_text(_number(value, key))
        if doc["quoted_at"] and doc["expires_at"] and doc["quoted_at"] >= doc["expires_at"]:
            raise StoreError("expires_at must follow quoted_at")
        if doc["success_pct"] is not None and not doc["suite_id"]:
            raise StoreError("A success percentage requires an evaluation suite")
        with self._db(write=True) as db:
            db.execute("INSERT INTO services VALUES (?,?) ON CONFLICT(id) DO UPDATE SET doc=excluded.doc",
                       (doc["id"], _json(doc)))
        return doc

    def snapshot(self):
        with self._db() as db:
            month = _now()[:7]
            p = db.execute("SELECT * FROM policy").fetchone()
            held, spent = _usage(db, month)
            return {"policy": _policy(p),
                    "usage": {"month": month, "spent_usd": _money(spent),
                              "reserved_usd": _money(held), "remaining_usd": _money(max(0, p["monthly"]-spent-held))},
                    "services": [json.loads(r[0]) for r in db.execute("SELECT doc FROM services ORDER BY id")],
                    "reservations": [_record(r) for r in db.execute(
                        "SELECT * FROM reservations ORDER BY created_at DESC,rowid DESC LIMIT 100")]}

    def quote(self, **request):
        spec = _request_spec(**request)
        with self._db() as db:
            now = _now()
            route, amount = _select(db, spec, now)
            reason = _block_reason(db, now[:7], amount)
            return {**spec, **route, "can_reserve": reason is None, "reason": reason}

    def get_request(self, *, request_id):
        """Read an existing entry without needing an available provider or an unexpired quote."""
        with self._db() as db:
            row = db.execute("SELECT * FROM reservations WHERE request_id=?",
                             (_text(request_id, "request_id"),)).fetchone()
            return _record(row, include_response=True) if row is not None else None

    def reserve(self, *, request_id, **request):
        request_id = _text(request_id, "request_id")
        spec = _request_spec(**request)
        serialized = _json(spec)
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM reservations WHERE request_id=?", (request_id,)).fetchone()
            new = row is None
            if new:
                now = _now()
                route, amount = _select(db, spec, now)
                reason = _block_reason(db, now[:7], amount)
                if reason:
                    raise StoreError(reason)
                db.execute("""INSERT INTO reservations
                              (request_id,spec,route,status,reserved,created_at)
                              VALUES (?,?,?,'reserved',?,?)""",
                           (request_id, serialized, _json(route), amount, now))
                row = db.execute("SELECT * FROM reservations WHERE request_id=?", (request_id,)).fetchone()
            elif row["spec"] != serialized:
                raise StoreError("Request ID already used with different parameters")
            return {**_record(row, include_response=True), "newly_reserved": new}

    def claim_dispatch(self, *, request_id):
        """Claim a single external attempt before I/O. Uncertain outcomes remain held."""
        request_id = _text(request_id, "request_id")
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM reservations WHERE request_id=?", (request_id,)).fetchone()
            if row is None:
                raise StoreError("Unknown request ID")
            claimed = row["status"] == "reserved"
            if claimed:
                now = _now()
                spec = json.loads(row["spec"])
                route = json.loads(row["route"])
                spec["service_ids"] = [route["service_id"]]
                current, amount = _select(db, spec, now)
                if current != route:
                    raise StoreError("Route or quote changed after reservation")
                reason = _block_reason(db, now[:7], amount, already_held=True)
                if reason:
                    raise StoreError(reason)
                db.execute("UPDATE reservations SET status='dispatched' WHERE request_id=?", (request_id,))
                row = db.execute("SELECT * FROM reservations WHERE request_id=?", (request_id,)).fetchone()
            return {**_record(row, include_response=True), "newly_dispatched": claimed}

    def settle(self, *, request_id, actual_usd, response=None):
        amount = _to_micros(actual_usd, "actual_usd")
        payload = None if response is None else _json(response)
        if payload is not None and len(payload.encode("utf-8")) > 128 * 1024:
            raise StoreError("Cached response exceeds 128 KiB")
        return self._close(request_id, "settled", amount, payload)

    def cancel(self, *, request_id):
        return self._close(request_id, "cancelled", None, None)

    def _close(self, request_id, status, amount, payload):
        request_id = _text(request_id, "request_id")
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM reservations WHERE request_id=?", (request_id,)).fetchone()
            if row is None:
                raise StoreError("Unknown request ID")
            if row["status"] == "dispatched" and status == "cancelled":
                raise StoreError("Dispatched request requires reconciliation before releasing funds")
            if row["status"] in ("reserved", "dispatched"):
                db.execute("UPDATE reservations SET status=?,actual=?,response=?,closed_at=? WHERE request_id=?",
                           (status, amount, payload, _now(), request_id))
                if amount is not None and amount > row["reserved"]:
                    db.execute("UPDATE policy SET stopped=1 WHERE id=1")
                row = db.execute("SELECT * FROM reservations WHERE request_id=?", (request_id,)).fetchone()
            elif (row["status"], row["actual"], row["response"]) != (status, amount, payload):
                raise StoreError("Request already closed with a different outcome")
            return _record(row, include_response=True)
