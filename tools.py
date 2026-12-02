"""
Tools for EcoHome Energy Advisor Agent
"""
import math
from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, Any
from langchain_core.tools import tool
from models.energy import DatabaseManager
from rag import VECTORSTORE_DIR, build_vectorstore, open_vectorstore

db_manager = DatabaseManager()

@tool
def get_weather_forecast(location: str, days: int = 3) -> Dict[str, Any]:
    """Return synthetic hourly weather examples, not an actual forecast.

    Location is a label only. Days must be 1 through 7; each day contains
    24 example hours in the system's local time, including earlier hours today.
    Solar irradiance is in W/m2 and wind speed in m/s.
    """
    if not location.strip():
        raise ValueError("location must not be empty")
    if not 1 <= days <= 7:
        raise ValueError("days must be between 1 and 7")
    now = datetime.now()
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    hourly = []
    for offset in range(days * 24):
        timestamp = start + timedelta(hours=offset)
        daylight = max(0.0, 1.0 - abs(timestamp.hour - 12) / 6)
        hourly.append({
            "date": timestamp.date().isoformat(),
            "hour": timestamp.hour,
            "temperature_c": round(16 + 6 * daylight, 1),
            "condition": "sunny",
            "solar_irradiance": round(800 * daylight),
            "humidity": 50,
            "wind_speed": 3,
        })
    return {
        "location": location,
        "forecast_days": days,
        "source": "synthetic example, not a real weather forecast",
        "time_basis": "system local time; location does not affect the example",
        "current": hourly[now.hour],
        "hourly": hourly,
    }


@tool
def get_electricity_prices(date: str = None) -> Dict[str, Any]:
    """Return a synthetic time-of-use example, not actual utility prices.

    Date is YYYY-MM-DD and defaults to today. Rates exclude taxes and other
    charges and are not tied to a location or utility.
    """
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    parsed_date = datetime.strptime(date, "%Y-%m-%d")
    if date != parsed_date.strftime("%Y-%m-%d"):
        raise ValueError("date must use YYYY-MM-DD format")
    return {
        "date": date,
        "source": "synthetic example, not an actual electricity tariff",
        "pricing_type": "time_of_use",
        "currency": "USD",
        "unit": "per_kWh",
        "hourly_rates": [
            {"hour": hour, "rate": 0.30 if 16 <= hour < 21 else 0.10,
             "period": "peak" if 16 <= hour < 21 else "off_peak"}
            for hour in range(24)
        ],
    }


def _inclusive_date_range(start_date: str, end_date: str) -> tuple[datetime, datetime, int]:
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    if start_date != start.strftime("%Y-%m-%d") or end_date != end.strftime("%Y-%m-%d"):
        raise ValueError("dates must use YYYY-MM-DD format")
    if end < start:
        raise ValueError("end_date must not be before start_date")
    days = (end - start).days + 1
    return start, end + timedelta(days=1) - timedelta(microseconds=1), days

@tool
def query_energy_usage(start_date: str, end_date: str, device_type: str = None) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        device_type (str): Optional device type filter (e.g., "EV", "HVAC", "appliance")
    
    Returns:
        Dict[str, Any]: Energy usage data with consumption details
    """
    try:
        start_dt, end_dt, _ = _inclusive_date_range(start_date, end_date)
        
        records = db_manager.get_usage_by_date_range(start_dt, end_dt)
        
        if device_type:
            records = [r for r in records if r.device_type == device_type]
        
        usage_data = {
            "start_date": start_date,
            "end_date": end_date,
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(sum(r.consumption_kwh for r in records), 2),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in records), 2),
            "records": []
        }
        
        for record in records:
            usage_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "consumption_kwh": record.consumption_kwh,
                "device_type": record.device_type,
                "device_name": record.device_name,
                "cost_usd": record.cost_usd
            })
        
        return usage_data
    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}

@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
    
    Returns:
        Dict[str, Any]: Solar generation data with production details
    """
    try:
        start_dt, end_dt, days = _inclusive_date_range(start_date, end_date)
        
        records = db_manager.get_generation_by_date_range(start_dt, end_dt)
        
        generation_data = {
            "start_date": start_date,
            "end_date": end_date,
            "total_records": len(records),
            "total_generation_kwh": round(sum(r.generation_kwh for r in records), 2),
            "average_daily_generation": round(sum(r.generation_kwh for r in records) / days, 2),
            "records": []
        }
        
        for record in records:
            generation_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "generation_kwh": record.generation_kwh,
                "weather_condition": record.weather_condition,
                "temperature_c": record.temperature_c,
                "solar_irradiance": record.solar_irradiance
            })
        
        return generation_data
    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}

@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.
    
    Args:
        hours (int): Number of hours to look back (default 24)
    
    Returns:
        Dict[str, Any]: Summary of recent energy data
    """
    try:
        if hours <= 0:
            raise ValueError("hours must be positive")
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)
        weather_counts = Counter(r.weather_condition for r in generation_records if r.weather_condition)
        
        summary = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": round(sum(r.consumption_kwh for r in usage_records), 2),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
                "device_breakdown": {}
            },
            "generation": {
                "total_generation_kwh": round(sum(r.generation_kwh for r in generation_records), 2),
                "average_weather": weather_counts.most_common(1)[0][0] if weather_counts else "unknown"
            }
        }
        
        # Calculate device breakdown
        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                    "records": 0
                }
            summary["usage"]["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0
            summary["usage"]["device_breakdown"][device]["records"] += 1
        
        # Round the breakdown values
        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)
        
        return summary
    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}

@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search for energy-saving tips and best practices using RAG.
    
    Args:
        query (str): Search query for energy tips
        max_results (int): Maximum number of results to return
    
    Returns:
        Dict[str, Any]: Relevant energy tips and best practices
    """
    try:
        if (VECTORSTORE_DIR / "chroma.sqlite3").exists():
            vectorstore = open_vectorstore()
        else:
            vectorstore, _ = build_vectorstore()
        docs = vectorstore.similarity_search(query, k=max_results)
        
        results = {
            "query": query,
            "total_results": len(docs),
            "tips": []
        }
        
        for i, doc in enumerate(docs):
            results["tips"].append({
                "rank": i + 1,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "relevance_score": "high" if i < 2 else "medium" if i < 4 else "low"
            })
        
        return results
    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}

@tool
def calculate_energy_savings(
    device_type: str,
    current_usage_kwh: float,
    optimized_usage_kwh: float,
    price_per_kwh: float = 0.12,
    optimized_price_per_kwh: float | None = None,
    period_days: float | None = None,
    investment_usd: float | None = None,
    current_emissions_kg_per_kwh: float | None = None,
    optimized_emissions_kg_per_kwh: float | None = None,
) -> Dict[str, Any]:
    """Calculate energy, cost, optional payback and emissions savings.

    Usage values cover the same period. price_per_kwh is the current rate;
    optimized_price_per_kwh is the new rate (defaults to the current rate).
    Annual estimates require period_days, the duration over which the usage
    repeats. Provide investment_usd and period_days for payback and first-year ROI. Provide
    current_emissions_kg_per_kwh for emissions; the optimized factor defaults
    to the same factor unless explicitly supplied.
    """
    values = {
        "current_usage_kwh": current_usage_kwh,
        "optimized_usage_kwh": optimized_usage_kwh,
        "price_per_kwh": price_per_kwh,
        "optimized_price_per_kwh": optimized_price_per_kwh,
        "investment_usd": investment_usd,
        "current_emissions_kg_per_kwh": current_emissions_kg_per_kwh,
        "optimized_emissions_kg_per_kwh": optimized_emissions_kg_per_kwh,
    }
    for name, value in values.items():
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite non-negative number")
    if period_days is not None and (not math.isfinite(period_days) or period_days <= 0):
        raise ValueError("period_days must be a finite positive number")
    if investment_usd == 0:
        raise ValueError("investment_usd must be positive when provided")
    if investment_usd is not None and period_days is None:
        raise ValueError("period_days is required to calculate ROI and payback")
    if optimized_emissions_kg_per_kwh is not None and current_emissions_kg_per_kwh is None:
        raise ValueError("current_emissions_kg_per_kwh is required for emissions comparisons")

    optimized_price = price_per_kwh if optimized_price_per_kwh is None else optimized_price_per_kwh
    current_cost = current_usage_kwh * price_per_kwh
    optimized_cost = optimized_usage_kwh * optimized_price
    savings_kwh = current_usage_kwh - optimized_usage_kwh
    savings_usd = current_cost - optimized_cost
    savings_percentage = (savings_kwh / current_usage_kwh) * 100 if current_usage_kwh > 0 else 0
    annual_savings = savings_usd * 365 / period_days if period_days is not None else None

    result = {
        "device_type": device_type,
        "current_usage_kwh": current_usage_kwh,
        "optimized_usage_kwh": optimized_usage_kwh,
        "current_cost_usd": round(current_cost, 2),
        "optimized_cost_usd": round(optimized_cost, 2),
        "savings_kwh": round(savings_kwh, 2),
        "savings_usd": round(savings_usd, 2),
        "savings_percentage": round(savings_percentage, 1),
        "price_per_kwh": price_per_kwh,
        "optimized_price_per_kwh": optimized_price,
        "period_days": period_days,
        "annual_savings_usd": round(annual_savings, 2) if annual_savings is not None else None,
    }
    if investment_usd is not None and annual_savings is not None:
        result["investment_usd"] = investment_usd
        result["payback_years"] = round(investment_usd / annual_savings, 2) if annual_savings > 0 else None
        result["first_year_roi_percent"] = round((annual_savings - investment_usd) / investment_usd * 100, 1)
    if current_emissions_kg_per_kwh is not None:
        optimized_factor = (
            current_emissions_kg_per_kwh if optimized_emissions_kg_per_kwh is None
            else optimized_emissions_kg_per_kwh
        )
        result["current_emissions_kg_per_kwh"] = current_emissions_kg_per_kwh
        result["optimized_emissions_kg_per_kwh"] = optimized_factor
        result["emissions_savings_kg"] = round(
            current_usage_kwh * current_emissions_kg_per_kwh - optimized_usage_kwh * optimized_factor, 2
        )
    return result


TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings
]
