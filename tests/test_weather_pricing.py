import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import tools
from models.energy import DatabaseManager


class WeatherAndPricingTests(unittest.TestCase):
    def test_weather_has_labeled_hourly_examples_for_each_day(self):
        forecast = tools.get_weather_forecast.invoke({"location": "Example", "days": 2})
        self.assertIn("synthetic", forecast["source"].lower())
        self.assertEqual(len(forecast["hourly"]), 48)
        self.assertEqual(len({entry["date"] for entry in forecast["hourly"]}), 2)
        self.assertEqual(forecast["hourly"][0]["solar_irradiance"], 0)
        self.assertGreater(forecast["hourly"][12]["solar_irradiance"], 0)
        for days in (0, 8):
            with self.assertRaises(ValueError):
                tools.get_weather_forecast.invoke({"location": "Example", "days": days})
        with self.assertRaises(ValueError):
            tools.get_weather_forecast.invoke({"location": " ", "days": 1})

    def test_pricing_has_labeled_rates_and_validates_date(self):
        prices = tools.get_electricity_prices.invoke({"date": "2026-12-02"})
        self.assertIn("synthetic", prices["source"].lower())
        self.assertEqual(len(prices["hourly_rates"]), 24)
        self.assertEqual(prices["hourly_rates"][15]["period"], "off_peak")
        self.assertEqual(prices["hourly_rates"][16]["period"], "peak")
        self.assertEqual(prices["hourly_rates"][21]["period"], "off_peak")
        self.assertGreater(prices["hourly_rates"][16]["rate"], prices["hourly_rates"][15]["rate"])
        with self.assertRaises(ValueError):
            tools.get_electricity_prices.invoke({"date": "not-a-date"})


class SummaryDateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = DatabaseManager(str(Path(temp.name) / "energy.db"))
        self.addCleanup(self.db.engine.dispose)
        self.db.create_tables()
        self.db.add_usage_record(datetime(2026, 12, 1, 23, 59), 2, "EV", "car", 0.4)
        self.db.add_usage_record(datetime(2026, 12, 2), 5, "EV", "car", 1.0)
        self.db.add_generation_record(datetime(2026, 12, 1, 12), 4, "rainy", 20, 200)
        self.db.add_generation_record(datetime(2026, 12, 2), 7, "sunny", 20, 200)
        self.database = patch.object(tools, "db_manager", self.db)
        self.database.start()
        self.addCleanup(self.database.stop)

    def test_inclusive_date_query_excludes_following_midnight(self):
        query = {"start_date": "2026-12-01", "end_date": "2026-12-01"}
        usage = tools.query_energy_usage.invoke(query)
        solar = tools.query_solar_generation.invoke(query)
        self.assertEqual(usage["total_consumption_kwh"], 2)
        self.assertEqual(solar["total_generation_kwh"], 4)
        self.assertEqual(solar["average_daily_generation"], 4)

    def test_reversed_date_range_reports_error(self):
        query = {"start_date": "2026-12-02", "end_date": "2026-12-01"}
        self.assertIn("error", tools.query_energy_usage.invoke(query))
        self.assertIn("error", tools.query_solar_generation.invoke(query))

    def test_recent_weather_uses_records_not_a_fixed_value(self):
        now = datetime.now().replace(microsecond=0)
        self.db.add_generation_record(now, 1, "rainy", 20, 100)
        self.db.add_generation_record(now, 2, "rainy", 20, 100)
        self.db.add_generation_record(now, 1, "cloudy", 20, 100)
        summary = tools.get_recent_energy_summary.invoke({"hours": 1})
        self.assertEqual(summary["generation"]["average_weather"], "rainy")
        self.assertIn("error", tools.get_recent_energy_summary.invoke({"hours": 0}))


if __name__ == "__main__":
    unittest.main()
