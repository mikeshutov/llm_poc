from datetime import date

from integrations.open_meteo.client import OpenMeteoClient
from integrations.open_meteo.models import GeocodedLocation


def test_forecast_uses_current_open_meteo_daily_field_names_and_parses_values() -> None:
    client = OpenMeteoClient()
    client.geocode_city = lambda _: GeocodedLocation(
        name="Toronto", country="Canada", latitude=43.65, longitude=-79.38, timezone="America/Toronto"
    )
    captured: dict = {}

    def get_json(_url, params):
        captured.update(params)
        return {
            "daily": {
                "time": ["2026-12-07"],
                "weather_code": [3],
                "temperature_2m_max": [4.5],
                "temperature_2m_min": [-1.25],
                "precipitation_sum": [0.4],
                "wind_speed_10m_max": [22.0],
            }
        }

    client._http.get = get_json
    location, forecast = client.get_forecast_for_location(
        "Toronto", start_date=date(2026, 12, 7), end_date=date(2026, 12, 7)
    )

    assert location.name == "Toronto"
    assert captured["daily"] == "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"
    assert forecast.weathercode == [3]
    assert forecast.temperature_2m_max == [4.5]
    assert forecast.temperature_2m_min == [-1.25]
    assert forecast.windspeed_10m_max == [22.0]


def test_current_maps_open_meteo_current_object_and_units() -> None:
    client = OpenMeteoClient()
    client._http.get = lambda _url, _params: {
        "latitude": 43.65,
        "longitude": -79.38,
        "timezone": "America/Toronto",
        "elevation": 76.0,
        "current": {
            "time": "2026-12-07T12:00",
            "temperature_2m": 2.5,
            "wind_speed_10m": 18.0,
            "wind_direction_10m": 270,
            "weather_code": 1,
            "is_day": 1,
        },
        "current_units": {
            "temperature_2m": "°C",
            "wind_speed_10m": "km/h",
            "wind_direction_10m": "°",
        },
    }

    current = client.get_current(43.65, -79.38)

    assert current.temperature == 2.5
    assert current.windspeed == 18.0
    assert current.weathercode == 1
    assert current.is_day is True
    assert current.units["temperature"] == "°C"
