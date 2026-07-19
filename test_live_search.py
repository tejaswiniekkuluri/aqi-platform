from src.live_city_search import get_live_city_data

result = get_live_city_data("Hyderabad")

if result.get("error"):
    print(f"ERROR: {result['error']}")
else:
    print(f"City searched: {result['city_searched']}")
    print(f"Resolved to: {result['resolved_location']}, {result['admin1']}")
    print(f"Station: {result['station_name']}")
    print(f"Current PM2.5: {result['current_pm25']}")
    print(f"Current time: {result['current_time']}")
    print(f"Forecast method: {result['forecast_method']}")
    print(f"Forecasts: {result['forecasts']}")
    print(f"Weather: {result['weather']}")