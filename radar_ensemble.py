import csv
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (EnsembleRadar/3.0-V2)"}
CSV_FILE = "paper_trades.csv"
INITIAL_BANKROLL_USD = 100.0
KELLY_FRACTION = 0.10  # Kelly conservador al 10% sobre banca viva

CITIES = [
    {"slug": "nyc", "name": "New York (KLGA)", "lat": 40.7769, "lon": -73.8740, "unit": "fahrenheit", "sigma": 2.2},
    {"slug": "chicago", "name": "Chicago (KORD)", "lat": 41.9742, "lon": -87.9073, "unit": "fahrenheit", "sigma": 2.3},
    {"slug": "miami", "name": "Miami (KMIA)", "lat": 25.7959, "lon": -80.2870, "unit": "fahrenheit", "sigma": 1.8},
    {"slug": "dallas", "name": "Dallas (KDAL)", "lat": 32.8471, "lon": -96.8518, "unit": "fahrenheit", "sigma": 2.3},
    {"slug": "atlanta", "name": "Atlanta (KATL)", "lat": 33.6407, "lon": -84.4277, "unit": "fahrenheit", "sigma": 2.2},
    {"slug": "seattle", "name": "Seattle (KSEA)", "lat": 47.4502, "lon": -122.3088, "unit": "fahrenheit", "sigma": 2.0},
    {"slug": "london", "name": "London (EGLC)", "lat": 51.5048, "lon": 0.0495, "unit": "celsius", "sigma": 1.2},
]

CSV_FIELDS = [
    "timestamp_utc", "city_slug", "city_name", "target_date", "bucket",
    "market_id", "n_scenarios", "model_prob", "clob_ask", "edge_net",
    "depth_usd", "stake_usd", "status", "outcome", "pnl_usd",
    "brier_model", "brier_market"
]


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def ensemble_gaussian_prob(members, lower, upper, sigma):
    """Integra cada uno de los 82 escenarios con incertidumbre gaussiana real sobre [lower-0.5, upper+0.5]."""
    if not members:
        return 0.0
    total_p = 0.0
    for m in members:
        p_hi = 1.0 if upper >= 900 else norm_cdf((upper + 0.5 - m) / sigma)
        p_lo = 0.0 if lower <= -900 else norm_cdf((lower - 0.5 - m) / sigma)
        total_p += max(0.0, p_hi - p_lo)
    return total_p / len(members)


def parse_iso(date_str):
    if not date_str:
        return None
    try:
        return datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
    except Exception:
        return None


def parse_bucket(label):
    t = label.lower().replace("–", "-").replace("°f", "").replace("°c", "").strip()
    if "below" in t or "lower" in t or "under" in t or "or less" in t or "<" in t:
        m = re.search(r"-?\d+", t)
        return (-999, int(m.group())) if m else None
    if "higher" in t or "above" in t or "over" in t or "or more" in t or ">" in t:
        m = re.search(r"-?\d+", t)
        return (int(m.group()), 999) if m else None
    m_range = re.search(r"(-?\d+)\s*-\s*(-?\d+)", t)
    if m_range:
        a, b = int(m_range.group(1)), int(m_range.group(2))
        return (min(a, b), max(a, b))
    m_single = re.search(r"-?\d+", t)
    if m_single:
        val = int(m_single.group())
        return (val, val)
    return None


def get_combined_ensemble(lat, lon, unit, target_date_str):
    """Descarga los 82 escenarios físicos (GFS 31 + ECMWF 51) sin sesgo artificial."""
    url = (
        f"https://ensemble-api.open-meteo.com/v1/ensemble"
        f"?latitude={lat}&longitude={lon}"
        f"&daily=temperature_2m_max"
        f"&models=gfs_seamless,ecmwf_ifs025"
        f"&temperature_unit={unit}"
        f"&forecast_days=4"
        f"&timezone=auto"
    )
    r = requests.get(url, headers=HEADERS, timeout=25)
    r.raise_for_status()
    daily = r.json().get("daily", {})
    dates = daily.get("time", [])
    if target_date_str not in dates:
        return []

    idx = dates.index(target_date_str)
    members = []
    for key, values in daily.items():
        if key.startswith("temperature_2m_max") and idx < len(values) and values[idx] is not None:
            members.append(float(values[idx]))
    return members


def get_polymarket_event(city_slug, dt):
    month_name = dt.strftime("%B").lower()
    slug = f"highest-temperature-in-{city_slug}-on-{month_name}-{dt.day}-{dt.year}"
    url = f"https://gamma-api.polymarket.com/events?slug={slug}"
    r = requests.get(url, headers=HEADERS, timeout=15)
    if r.status_code != 200:
        return None
    events = r.json()
    return events[0] if events else None


def get_clob_best_ask(token_id):
    try:
        url = f"https://clob.polymarket.com/book?token_id={token_id}"
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return None, 0.0
        asks = r.json().get("asks", [])
        if not asks:
            return None, 0.0
        asks_sorted = sorted(asks, key=lambda x: float(x["price"]))
        best_price = float(asks_sorted[0]["price"])
        depth_usd = sum(
            float(a["price"]) * float(a["size"])
            for a in asks_sorted
            if float(a["price"]) <= best_price + 0.02
        )
        return best_price, depth_usd
    except Exception:
        return None, 0.0


def load_trades():
    if not os.path.exists(CSV_FILE):
        return []
    with open(CSV_FILE, mode="r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_trades(rows):
    with open(CSV_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def settle_resolved_trades(rows):
    updated = 0
    for row in rows:
        if row["status"] != "OPEN":
            continue
        dt = datetime.strptime(row["target_date"], "%Y-%m-%d").date()
        event = get_polymarket_event(row["city_slug"], dt)
        if not event:
            continue

        for m in event.get("markets", []):
            if str(m.get("id")) != str(row["market_id"]):
                continue
            if not m.get("closed"):
                break
            prices = m.get("outcomePrices")
            if isinstance(prices, str):
                prices = json.loads(prices)
            if not prices:
                break

            yes_final = float(prices[0])
            if yes_final >= 0.99 or yes_final <= 0.01:
                outcome = 1 if yes_final >= 0.99 else 0
                entry = float(row["clob_ask"])
                stake = float(row["stake_usd"])
                p_mod = float(row["model_prob"])

                pnl = (stake / entry - stake) if outcome == 1 else -stake
                row["status"] = "WON" if outcome == 1 else "LOST"
                row["outcome"] = str(outcome)
                row["pnl_usd"] = f"{pnl:.2f}"
                row["brier_model"] = f"{(p_mod - outcome) ** 2:.4f}"
                row["brier_market"] = f"{(entry - outcome) ** 2:.4f}"
                updated += 1
            break
    if updated:
        print(f"-> Operaciones liquidadas automáticamente: {updated}")


def main():
    now_utc = datetime.now(timezone.utc)
    rows = load_trades()
    settle_resolved_trades(rows)

    existing_keys = {(r["city_slug"], r["target_date"], r["bucket"]) for r in rows}
    target_dates = [now_utc.date(), (now_utc + timedelta(days=1)).date()]

    new_signals = 0
    print(f"Escaneando V2 (82 escenarios + suavizado gaussiano) en {len(CITIES)} ciudades...\n")

    for dt in target_dates:
        date_str = dt.strftime("%Y-%m-%d")
        for city in CITIES:
            event = get_polymarket_event(city["slug"], dt)
            if not event or event.get("closed"):
                continue

            end_dt = parse_iso(event.get("endDate"))
            if end_dt and (end_dt - now_utc).total_seconds() < 8 * 3600:
                continue

            members = get_combined_ensemble(city["lat"], city["lon"], city["unit"], date_str)
            if not members:
                continue

            n_total = len(members)
            closed_pnl = sum(float(r["pnl_usd"]) for r in rows if r["status"] in ("WON", "LOST") and r["pnl_usd"])
            open_exposure = sum(float(r["stake_usd"]) for r in rows if r["status"] == "OPEN" and r["stake_usd"])
            live_bankroll = max(20.0, INITIAL_BANKROLL_USD + closed_pnl - open_exposure)

            for m in event.get("markets", []):
                if m.get("closed"):
                    continue
                label = (m.get("groupItemTitle") or m.get("question") or "").strip()
                bounds = parse_bucket(label)
                if not bounds:
                    continue

                prices = m.get("outcomePrices")
                tokens = m.get("clobTokenIds")
                if isinstance(prices, str):
                    prices = json.loads(prices)
                if isinstance(tokens, str):
                    tokens = json.loads(tokens)
                if not prices or not tokens:
                    continue

                poly_mid = float(prices[0])
                model_prob = ensemble_gaussian_prob(members, bounds[0], bounds[1], city["sigma"])

                # Filtro preliminar: descartar cuotas extremas y ventajas irreales (>25%)
                if model_prob < 0.25 or not (0.20 <= poly_mid <= 0.78):
                    continue
                if not (0.08 <= (model_prob - poly_mid) <= 0.25):
                    continue

                best_ask, depth_usd = get_clob_best_ask(tokens[0])
                if not best_ask or not (0.22 <= best_ask <= 0.78) or depth_usd < 20.0:
                    continue

                edge_net = model_prob - best_ask
                if not (0.08 <= edge_net <= 0.22):
                    continue

                kelly_full = (model_prob - best_ask) / (1.0 - best_ask)
                stake = round(min(live_bankroll * KELLY_FRACTION * kelly_full, live_bankroll * 0.08, depth_usd), 2)
                if stake < 1.0:
                    continue

                print(
                    f"[SEÑAL V2] {city['name']} ({date_str}) | {label} | "
                    f"Modelo Gauss: {model_prob*100:.1f}% vs Ask: {best_ask*100:.1f}% | "
                    f"Edge: +{edge_net*100:.1f}% | Stake: ${stake:.2f} (Banca viva: ${live_bankroll:.2f})"
                )

                key = (city["slug"], date_str, label)
                if key not in existing_keys:
                    rows.append({
                        "timestamp_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                        "city_slug": city["slug"],
                        "city_name": city["name"],
                        "target_date": date_str,
                        "bucket": label,
                        "market_id": str(m.get("id")),
                        "n_scenarios": str(n_total),
                        "model_prob": f"{model_prob:.4f}",
                        "clob_ask": f"{best_ask:.4f}",
                        "edge_net": f"{edge_net:.4f}",
                        "depth_usd": f"{depth_usd:.2f}",
                        "stake_usd": f"{stake:.2f}",
                        "status": "OPEN",
                        "outcome": "",
                        "pnl_usd": "",
                        "brier_model": "",
                        "brier_market": "",
                    })
                    existing_keys.add(key)
                    new_signals += 1

    save_trades(rows)
    closed = [r for r in rows if r["status"] in ("WON", "LOST")]
    total_pnl = sum(float(r["pnl_usd"]) for r in closed) if closed else 0.0
    print(f"\nResumen V2: {new_signals} señales nuevas | Total histórico: {len(rows)} | Cerradas: {len(closed)} | PnL simulado: ${total_pnl:+.2f}")


if __name__ == "__main__":
    main()