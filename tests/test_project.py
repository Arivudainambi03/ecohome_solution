import json
import re
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage

import agent
import tools
from models.energy import DatabaseManager


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name) / "energy.db"
        db = DatabaseManager(str(path))
        db.create_tables()
        self.addCleanup(db.engine.dispose)
        self.database_patch = patch.object(tools, "db_manager", db)
        self.database_patch.start()
        self.addCleanup(self.database_patch.stop)
        self.now = datetime.now().replace(microsecond=0)
        db.add_usage_record(self.now, 10, "EV", "car", 3)
        db.add_generation_record(self.now, 4, "sunny", 20, 600)
        db.add_usage_record(self.now - timedelta(days=2), 5, "HVAC", "AC", 1)

    def test_inclusive_dates_and_summary(self):
        day = self.now.date().isoformat()
        usage = tools.query_energy_usage.invoke({"start_date": day, "end_date": day})
        solar = tools.query_solar_generation.invoke({"start_date": day, "end_date": day})
        summary = tools.get_recent_energy_summary.invoke({"hours": 24})
        self.assertEqual((usage["total_records"], usage["total_consumption_kwh"]), (1, 10))
        self.assertEqual((solar["total_records"], solar["average_daily_generation"]), (1, 4))
        self.assertEqual(summary["generation"]["average_weather"], "sunny")
        self.assertIn("error", tools.query_energy_usage.invoke({"start_date": day, "end_date": "2000-01-01"}))

    def test_samples_and_savings(self):
        weather = tools.get_weather_forecast.invoke({"location": "Anywhere", "days": 1})
        prices = tools.get_electricity_prices.invoke({"date": "2026-01-01"})
        self.assertIn("synthetic", weather["source"])
        self.assertEqual(weather["hourly"][12]["solar_irradiance"], 800)
        self.assertIn("synthetic", prices["source"])
        self.assertEqual(prices["hourly_rates"][16]["rate"], 0.30)
        result = tools.calculate_energy_savings.invoke({
            "device_type": "EV", "current_usage_kwh": 10, "optimized_usage_kwh": 10,
            "price_per_kwh": 0.3, "optimized_price_per_kwh": 0.1,
            "period_days": 1, "investment_usd": 365, "current_emissions_kg_per_kwh": 0.4,
        })
        self.assertEqual(result["savings_usd"], 2)
        self.assertEqual(result["savings_kwh"], 0)
        self.assertEqual(result["emissions_savings_kg"], 0)
        self.assertEqual(result["payback_years"], 0.5)
        self.assertEqual(result["first_year_roi_percent"], 100)
        one_off = tools.calculate_energy_savings.invoke({
            "device_type": "EV", "current_usage_kwh": 10, "optimized_usage_kwh": 10,
            "price_per_kwh": 0.3, "optimized_price_per_kwh": 0.1,
        })
        self.assertIsNone(one_off["annual_savings_usd"])
        with self.assertRaises(ValueError):
            tools.calculate_energy_savings.invoke({
                "device_type": "EV", "current_usage_kwh": -1, "optimized_usage_kwh": 0,
            })
        with self.assertRaises(ValueError):
            tools.calculate_energy_savings.invoke({
                "device_type": "EV", "current_usage_kwh": 1, "optimized_usage_kwh": 1,
                "investment_usd": 0,
            })
        with self.assertRaises(ValueError):
            tools.calculate_energy_savings.invoke({
                "device_type": "EV", "current_usage_kwh": 1, "optimized_usage_kwh": 1,
                "investment_usd": 100,
            })
        increased = tools.calculate_energy_savings.invoke({
            "device_type": "EV", "current_usage_kwh": 10, "optimized_usage_kwh": 10,
            "price_per_kwh": 0.1, "optimized_price_per_kwh": 0.3,
            "period_days": 7, "investment_usd": 100,
            "current_emissions_kg_per_kwh": 0.4,
            "optimized_emissions_kg_per_kwh": 0.2,
        })
        self.assertEqual(increased["savings_usd"], -2)
        self.assertIsNone(increased["payback_years"])
        self.assertLess(increased["first_year_roi_percent"], 0)
        self.assertEqual(increased["emissions_savings_kg"], 2)
        with self.assertRaises(ValueError):
            tools.calculate_energy_savings.invoke({
                "device_type": "EV", "current_usage_kwh": 1, "optimized_usage_kwh": 1,
                "period_days": 0,
            })

    def test_agent_passes_context_and_current_date(self):
        llm = MagicMock()
        llm.bind_tools.return_value.invoke.return_value = AIMessage(content="Advice")
        with patch.object(agent, "create_llm", return_value=llm):
            advisor = agent.Agent("Test instructions", model="deployment")
            response = advisor.invoke("When?", "Location: example")
        messages = response["messages"]
        self.assertIn(datetime.now().date().isoformat(), messages[0].content)
        self.assertIn("Location: example", messages[1].content)
        self.assertEqual(messages[-1].content, "Advice")
        self.assertEqual(set(advisor.graph.get_graph().nodes), {"__start__", "agent", "tools", "__end__"})

    def test_real_graph_can_be_created_without_network(self):
        settings = {"OPENAI_API_KEY": "test", "OPENAI_BASE_URL": "https://example.invalid",
                    "OPENAI_CHAT_MODEL": "test", "PYTHON_DOTENV_DISABLED": "1"}
        with patch.dict("os.environ", settings, clear=True):
            advisor = agent.Agent("Test instructions")
        self.assertIsNotNone(advisor.graph)

    def test_graph_executes_tool_and_returns_result(self):
        llm = MagicMock()
        llm.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{
                "name": "calculate_energy_savings", "id": "call-1",
                "args": {"device_type": "EV", "current_usage_kwh": 10,
                         "optimized_usage_kwh": 10, "price_per_kwh": 0.3,
                         "optimized_price_per_kwh": 0.1},
            }]),
            AIMessage(content="You save $2.00."),
        ]
        with patch.object(agent, "create_llm", return_value=llm):
            messages = agent.Agent("Test instructions").invoke("Calculate savings")["messages"]
        result = next(message for message in messages if getattr(message, "tool_call_id", None))
        self.assertEqual(json.loads(result.content)["savings_usd"], 2.0)
        self.assertEqual(messages[-1].content, "You save $2.00.")

    def test_notebook_evaluators_and_error_reporting(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] / "03_run_and_evaluate.ipynb").read_text(encoding="utf-8"))
        cells = {cell.get("id"): "".join(cell["source"]) for cell in notebook["cells"]}
        namespace = {"json": json, "re": re, "datetime": datetime, "timedelta": timedelta}
        for cell_id in ("031e858d", "7e0dc154", "9c3df271"):
            exec(cells[cell_id], namespace)
        messages = [
            AIMessage(content="", tool_calls=[{
                "name": "calculate_energy_savings", "args": {}, "id": "1",
            }]),
            ToolMessage(content='{"savings_usd": 0.0}', name="calculate_energy_savings", tool_call_id="1"),
            AIMessage(content="You save $2.00."),
        ]
        namespace["test_results"] = [
            {"test_id": "savings_1", "question": "How much?", "expected_response": [["$2"]],
             "expected_tools": ["calculate_energy_savings"], "timestamp": self.now.isoformat(),
             "accuracy_patterns": [r"\$2\.00"], "response": {"messages": messages}},
            {"test_id": "failed", "error": "API unavailable"},
        ]
        report = namespace["generate_evaluation_report"]()
        self.assertEqual(report["cases"][0]["tool_check"]["completeness"]["score"], 1)
        self.assertEqual(report["cases"][0]["response_check"]["accuracy"]["score"], 0.5)
        self.assertEqual(report["cases"][1]["error"], "API unavailable")
        unchecked = namespace["evaluate_response"]("What?", "solar", {"groups": [["solar"]]})
        self.assertIsNone(unchecked["accuracy"]["score"])
        cases = {}
        exec(cells["5f086892"], cases)
        savings_case = next(case for case in cases["test_cases"] if case["id"] == "savings_1")
        for answer, expected in (("You save $2.00.", 1), ("You save $2.01.", 0), ("You save $20.", 0)):
            actual = namespace["evaluate_response"](
                savings_case["question"], answer,
                {"groups": savings_case["expected_response"], "accuracy_patterns": savings_case["accuracy_patterns"]},
            )
            self.assertEqual(actual["accuracy"]["score"], expected)
        date_call = AIMessage(content="", tool_calls=[{
            "name": "query_solar_generation", "id": "2",
            "args": {"start_date": (self.now.date() - timedelta(days=7)).isoformat(),
                     "end_date": (self.now.date() - timedelta(days=1)).isoformat()},
        }])
        namespace["test_results"] = [{
            "test_id": "solar_2", "question": "Summarize solar", "timestamp": self.now.isoformat(),
            "expected_tools": ["query_solar_generation"], "expected_response": [["solar"]],
            "response": {"messages": [date_call, ToolMessage(
                content='{"total_records": 2, "total_generation_kwh": 134.28}',
                name="query_solar_generation", tool_call_id="2",
            ), AIMessage(content="No solar generation was recorded.")]}
        }]
        accuracy = namespace["generate_evaluation_report"]()["cases"][0]["response_check"]["accuracy"]
        self.assertEqual(accuracy["score"], 0.5)


if __name__ == "__main__":
    unittest.main()
