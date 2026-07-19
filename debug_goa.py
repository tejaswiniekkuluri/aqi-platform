import requests

for query in ["Goa", "Panaji", "Panjim", "Margao"]:
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": query, "count": 10, "language": "en"}
    response = requests.get(url, params=params)
    results = response.json().get("results", [])
    print(f"\nQuery: '{query}' -> {len(results)} results")
    for r in results:
        print(f"  {r.get('name')}, {r.get('admin1')}, country_code={r.get('country_code')}, feature_code={r.get('feature_code')}")