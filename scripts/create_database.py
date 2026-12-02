"""Create the SQLite database and populate it with synthetic sample data.

Mirrors 01_db_setup.ipynb so the project can be set up without Jupyter.

Usage:
    python scripts/create_database.py                 # 30 days into data/energy_data.db
    python scripts/create_database.py --reset --seed 42
"""
import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.energy import Base, DatabaseManager, EnergyUsage, SolarGeneration  # noqa: E402

DEVICE_TYPES = {
    "EV": {"base_kwh": 10, "variation": 5, "peak_hours": [18, 19, 20, 21]},
    "HVAC": {"base_kwh": 2, "variation": 1, "peak_hours": [12, 13, 14, 15, 16, 17]},
    "appliance": {"base_kwh": 1.5, "variation": 0.5, "peak_hours": [19, 20, 21, 22]},
}
APPLIANCES = ["Dishwasher", "Washing Machine", "Dryer"]
WEATHER_CONDITIONS = {
    "sunny": {"multiplier": 1.0, "probability": 0.4},
    "partly_cloudy": {"multiplier": 0.6, "probability": 0.3},
    "cloudy": {"multiplier": 0.3, "probability": 0.2},
    "rainy": {"multiplier": 0.1, "probability": 0.1},
}


def generate_usage(start: datetime, days: int, rng: random.Random) -> list[EnergyUsage]:
    records = []
    for day in range(days):
        current = start + timedelta(days=day)
        for hour in range(24):
            timestamp = current.replace(hour=hour, minute=0, second=0, microsecond=0)
            for device_type, config in DEVICE_TYPES.items():
                peak = hour in config["peak_hours"]
                variation = rng.uniform(-config["variation"], config["variation"])
                consumption = max(0, (config["base_kwh"] + variation) * (1.5 if peak else 0.8))
                device_name = {
                    "EV": "Tesla Model 3",
                    "HVAC": "Main AC Unit",
                    "appliance": rng.choice(APPLIANCES),
                }[device_type]
                records.append(EnergyUsage(
                    timestamp=timestamp,
                    consumption_kwh=consumption,
                    device_type=device_type,
                    device_name=device_name,
                    cost_usd=consumption * (0.15 if peak else 0.10),
                ))
    return records


def generate_solar(start: datetime, days: int, rng: random.Random) -> list[SolarGeneration]:
    records = []
    names = list(WEATHER_CONDITIONS)
    weights = [WEATHER_CONDITIONS[name]["probability"] for name in names]
    for day in range(days):
        current = start + timedelta(days=day)
        weather = rng.choices(names, weights=weights)[0]
        multiplier = WEATHER_CONDITIONS[weather]["multiplier"]
        for hour in range(6, 19):
            hour_factor = 1 - abs(hour - 12) / 6
            generation = max(0, 5.0 * hour_factor * multiplier * rng.uniform(0.8, 1.2))
            base_temp = 20 + rng.uniform(-5, 5)
            records.append(SolarGeneration(
                timestamp=current.replace(hour=hour, minute=0, second=0, microsecond=0),
                generation_kwh=generation,
                weather_condition=weather,
                temperature_c=base_temp * (1.0 if 15 <= base_temp <= 35 else 0.9),
                solar_irradiance=800 * hour_factor * multiplier if generation > 0 else 0,
            ))
    return records


def create_database(db_path: str, days: int = 30, seed: int | None = None, reset: bool = False) -> tuple[int, int]:
    """Create tables and insert sample data. Returns (usage_count, solar_count)."""
    if days <= 0:
        raise ValueError("days must be positive")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    db = DatabaseManager(db_path)
    try:
        if reset:
            Base.metadata.drop_all(bind=db.engine)
        db.create_tables()
        rng = random.Random(seed)
        start = datetime.now() - timedelta(days=days)
        usage = generate_usage(start, days, rng)
        solar = generate_solar(start, days, rng)
        with db.get_session() as session:
            session.add_all(usage + solar)
            session.commit()
        return len(usage), len(solar)
    finally:
        db.engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-path", default="data/energy_data.db")
    parser.add_argument("--days", type=int, default=30, help="Days of history ending yesterday (default: 30)")
    parser.add_argument("--seed", type=int, help="Random seed for reproducible data")
    parser.add_argument("--reset", action="store_true", help="Drop existing tables first (avoids duplicate records)")
    args = parser.parse_args()
    usage, solar = create_database(args.db_path, args.days, args.seed, args.reset)
    print(f"Created {usage} energy usage records and {solar} solar generation records in {args.db_path}")


if __name__ == "__main__":
    main()
