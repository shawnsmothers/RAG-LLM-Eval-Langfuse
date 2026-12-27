"""Tools the agent can call."""

from langchain_core.tools import tool
from ddgs import DDGS

from src.vectorstore import get_collection

import requests
from langfuse import get_client


@tool(response_format="content_and_artifact")
def search_knowledge_base(query: str, n_results: int = 4) -> tuple[str, list[str]]:
    """Search the internal knowledge base (CRM exports, projects, revenue,
    proposal documents) for information relevant to the query.

    Use this for any question about company data, accounts, opportunities,
    sales reps, projects, revenue, or proposals.

    Prioritize this tool for internal company-related questions.
    """

    collection = get_collection()

    if collection.count() == 0:
        return "The knowledge base is empty.", []

    with get_client().start_as_current_observation(
        name="knowledge-base-search", as_type="retriever", input=query
    ) as retrieval:
        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, collection.count())
        )
        documents = results.get("documents", [[]])[0]
        retrieval.update(output={"count": len(documents), "ids": results["ids"][0]})

    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return "No relevant information found in the knowledge base.", []

    formatted = []
    paths = []
    for text, meta in zip(documents, metadatas):
        source = (meta or {}).get("source")
        if not source:
            formatted.append(text)
            continue
        path = "datasets/" + source.replace("\\", "/").removeprefix("datasets/")
        paths.append(path)
        formatted.append(f"[source: {path}]\n{text}")

    return "\n\n---\n\n".join(formatted), paths



@tool
def get_weather(location: str) -> str:
    """Get real current weather information for a given city.

    Use this tool for questions about current weather,
    temperature, humidity, wind speed, precipitation,
    and today's high and low temperatures.

    Weather information is retrieved from Open-Meteo.
    """

    try:
        # Step 1: Convert city name into coordinates
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"

        geo_params = {
            "name": location,
            "count": 1,
            "language": "en",
            "format": "json"
        }

        geo_response = requests.get(
            geo_url,
            params=geo_params,
            timeout=10
        )

        geo_response.raise_for_status()
        geo_data = geo_response.json()

        if not geo_data.get("results"):
            return f"No location found for {location}."

        place = geo_data["results"][0]

        latitude = place["latitude"]
        longitude = place["longitude"]

        city = place["name"]
        state = place.get("admin1", "")
        country = place.get("country", "")

        # Step 2: Retrieve weather information
        weather_url = "https://api.open-meteo.com/v1/forecast"

        weather_params = {
            "latitude": latitude,
            "longitude": longitude,

            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "precipitation",
                "weather_code",
                "wind_speed_10m"
            ],

            "daily": [
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_probability_max"
            ],

            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
            "timezone": "auto",
            "forecast_days": 1
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10
        )

        weather_response.raise_for_status()
        weather_data = weather_response.json()

        current = weather_data["current"]
        daily = weather_data["daily"]

        # Step 3: Translate weather codes
        weather_codes = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Fog",
            48: "Freezing fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Heavy drizzle",
            56: "Light freezing drizzle",
            57: "Heavy freezing drizzle",
            61: "Light rain",
            63: "Moderate rain",
            65: "Heavy rain",
            66: "Light freezing rain",
            67: "Heavy freezing rain",
            71: "Light snow",
            73: "Moderate snow",
            75: "Heavy snow",
            77: "Snow grains",
            80: "Light rain showers",
            81: "Moderate rain showers",
            82: "Heavy rain showers",
            85: "Light snow showers",
            86: "Heavy snow showers",
            95: "Thunderstorm",
            96: "Thunderstorm with hail",
            99: "Thunderstorm with heavy hail"
        }

        condition = weather_codes.get(
            current["weather_code"],
            "Unknown weather condition"
        )

        # Step 4: Format results for the LLM
        return (
            f"Weather in {city}, {state}, {country}\n"
            f"Local time: {current['time']}\n"
            f"Conditions: {condition}\n"
            f"Temperature: {current['temperature_2m']}°F\n"
            f"Feels like: {current['apparent_temperature']}°F\n"
            f"Humidity: {current['relative_humidity_2m']}%\n"
            f"Wind speed: {current['wind_speed_10m']} mph\n"
            f"Precipitation: {current['precipitation']} inches\n"
            f"Today's high: {daily['temperature_2m_max'][0]}°F\n"
            f"Today's low: {daily['temperature_2m_min'][0]}°F\n"
            f"Chance of precipitation today: "
            f"{daily['precipitation_probability_max'][0]}%\n"
            f"Source: https://open-meteo.com/"
        )

    except Exception as e:
        return f"Unable to retrieve weather information: {str(e)}"


@tool
def search_web(query: str, max_results: int = 8) -> str:
    """Search the public internet for current and external information.

    Always use this tool for questions requiring current information,
    including:

    - Current events and news
    - Local events and activities
    - Sports schedules, scores, and upcoming games
    - Movie listings and showtimes
    - Restaurants and local businesses
    - Industry trends and market research
    - Products, pricing, and availability
    - Public company information
    - Recent technology developments

    Use this tool when the user's question is outside the scope
    of the internal knowledge base and requires external research.

    Never send confidential company or customer information
    to the external search engine.
    """

    print(f"[WEB SEARCH] Query: {query}", flush=True)

    try:
        with DDGS() as ddgs:

            results = list(
                ddgs.text(
                    query,
                    max_results=max_results
                )
            )

        print(
            f"[WEB SEARCH] Results found: {len(results)}",
            flush=True
        )

        if not results:
            return (
                f"No web search results found for: {query}. "
                "Try reformulating the search query."
            )

        formatted = []

        for index, result in enumerate(results, start=1):

            title = result.get("title", "Unknown title")
            source = result.get("href", "Unknown source")
            content = result.get("body", "No content available.")

            formatted.append(
                f"Result {index}\n"
                f"Title: {title}\n"
                f"Source: {source}\n"
                f"Description: {content}"
            )

        return "\n\n---\n\n".join(formatted)

    except Exception as e:

        print(
            f"[WEB SEARCH ERROR] {type(e).__name__}: {e}",
            flush=True
        )

        return (
            f"Web search failed: {type(e).__name__}: {e}. "
            "Try another search query if appropriate."
        )


ALL_TOOLS = [
    search_knowledge_base,
    get_weather,
    search_web
]

