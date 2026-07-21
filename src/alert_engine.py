"""
Alert rules for public-health and municipal AQI actions.

These alerts are deterministic thresholds for the demo UI. They are not official
government warnings.
"""


def get_alert_level(pm25_value):
    if pm25_value <= 60:
        return "Watch", "Conditions are acceptable for most residents."
    if pm25_value <= 90:
        return "Advisory", "Sensitive groups should reduce prolonged outdoor exertion."
    if pm25_value <= 120:
        return "Action", "Limit outdoor exertion and prepare local mitigation steps."
    if pm25_value <= 250:
        return "Emergency Watch", "Avoid outdoor activity; municipal dust and traffic controls are recommended."
    return "Emergency", "Stay indoors where possible; urgent public-health messaging is recommended."


def generate_alerts(current_pm25, forecast_results):
    alerts = []
    level, message = get_alert_level(current_pm25)
    alerts.append(
        {
            "level": level,
            "when": "Now",
            "message": message,
            "pm25": round(float(current_pm25), 1),
        }
    )

    for forecast in forecast_results:
        f_pm25 = forecast["pm25"]
        if f_pm25 >= 90:
            f_level, f_message = get_alert_level(f_pm25)
            alerts.append(
                {
                    "level": f_level,
                    "when": f"+{forecast['horizon']}h",
                    "message": f"Forecast reaches {forecast['category']}. {f_message}",
                    "pm25": round(float(f_pm25), 1),
                }
            )

    return alerts
