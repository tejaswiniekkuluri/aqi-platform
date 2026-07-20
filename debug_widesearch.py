import os
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAQ_API_KEY")
HEADERS = {"X-API-Key": API_KEY}

url = "https://api.openaq.org/v3/locations"
params = {"countries_id": 9, "limit": 1000}
response = requests.get(url, headers=HEADERS, params=params)
print("Status:", response.status_code)
data = response.json()
if response.status_code != 200:
    print("Error body:", data)
else:
    print("Found:", len(data.get("results", [])), "stations")