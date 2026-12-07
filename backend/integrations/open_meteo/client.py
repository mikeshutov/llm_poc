from __future__ import annotations

import calendar
from datetime import date, datetime
from typing import Any

from datetime import timedelta

from common.http import HttpClient, HttpClientError, DEFAULT_TTL
from integrations.open_meteo.errors import (
    WeatherArchiveError,
    WeatherGeocodingError,
    WeatherNotFoundError,
)
from integrations.open_meteo.models import CurrentWeather, DailyWeather, GeocodedLocation, MonthlyWeatherSummary

OPEN_METEO_WEBSITE_URL = "https://open-meteo.com/"
OPEN_METEO_ARCHIVE_API_BASE_URL = "https://archive-api.open-meteo.com/v1"
OPEN_METEO_FORECAST_API_BASE_URL = "https://api.open-meteo.com/v1"
OPEN_METEO_GEOCODING_API_BASE_URL = "https://geocoding-api.open-meteo.com/v1"


class OpenMeteoClient:
    def __init__(
        self,
        base_url_weather: str = OPEN_METEO_ARCHIVE_API_BASE_URL,
        base_url_forecast: str = OPEN_METEO_FORECAST_API_BASE_URL,
        base_url_geo: str = OPEN_METEO_GEOCODING_API_BASE_URL,
        timeout_s: float = 20.0,
        ttl: timedelta = DEFAULT_TTL,
    ):
        self.base_url_weather = base_url_weather.rstrip("/")
        self.base_url_forecast = base_url_forecast.rstrip("/")
        self.base_url_geo = base_url_geo.rstrip("/")
        self._http = HttpClient(timeout_s=timeout_s, ttl=ttl)

    def _get_json(self, url: str, params: dict[str, Any], error_cls: type[Exception]) -> dict[str, Any]:
        try:
            payload = self._http.get(url, params)
        except HttpClientError as e:
            raise error_cls(str(e)) from e
        if not isinstance(payload, dict):
            raise error_cls(f"Unexpected non-object response from {url}")
        return payload

    def geocode_city(self, city: str) -> GeocodedLocation:
        city_norm = (city or "").strip()
        if not city_norm:
            raise WeatherGeocodingError("City must be a non-empty string.")

        url = f"{self.base_url_geo}/search"
        payload = self._get_json(
            url,
            params={
                "name": city_norm,
                "count": 1,
                "language": "en",
                "format": "json",
            },
            error_cls=WeatherGeocodingError,
        )
        results = payload.get("results")
        if not isinstance(results, list) or not results:
            raise WeatherNotFoundError(f"No geocoding result found for city '{city_norm}'.")

        first = results[0] if isinstance(results[0], dict) else None
        if not first:
            raise WeatherGeocodingError("Malformed geocoding response (first result is not an object).")

        first.setdefault("name", city_norm)
        try:
            return GeocodedLocation.model_validate(first)
        except Exception as exc:
            raise WeatherGeocodingError(f"Malformed geocoding result payload: {exc}") from exc

    def get_historical_month(self, city: str, year: int, month: int) -> MonthlyWeatherSummary:
        city_norm = (city or "").strip()
        if not city_norm:
            raise WeatherArchiveError("City must be a non-empty string.")
        if month < 1 or month > 12:
            raise WeatherArchiveError("Month must be between 1 and 12.")

        today = datetime.utcnow().date()
        current_year = today.year
        if year < 1940 or year > current_year:
            raise WeatherArchiveError(f"Year must be between 1940 and {current_year}.")
        if year == current_year and month > today.month:
            raise WeatherArchiveError(
                f"Month must not be in the future. Today is {today.isoformat()}."
            )

        geocoded = self.geocode_city(city_norm)
        last_day = calendar.monthrange(year, month)[1]
        start = date(year, month, 1)
        end = date(year, month, last_day)
        if year == today.year and month == today.month:
            end = today
        start_date = start.isoformat()
        end_date = end.isoformat()

        url = f"{self.base_url_weather}/archive"
        payload = self._get_json(
            url,
            params={
                "latitude": geocoded.latitude,
                "longitude": geocoded.longitude,
                "start_date": start_date,
                "end_date": end_date,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                "timezone": "auto",
            },
            error_cls=WeatherArchiveError,
        )

        daily_payload = payload.get("daily")
        if not isinstance(daily_payload, dict):
            raise WeatherArchiveError("Malformed archive response: missing 'daily' object.")

        dates = daily_payload.get("time")
        temp_max = daily_payload.get("temperature_2m_max")
        temp_min = daily_payload.get("temperature_2m_min")
        precip = daily_payload.get("precipitation_sum")
        wind = daily_payload.get("wind_speed_10m_max")

        if not all(isinstance(v, list) for v in [dates, temp_max, temp_min, precip, wind]):
            raise WeatherArchiveError("Malformed archive response: one or more daily arrays are missing.")

        length = len(dates)
        if not all(len(v) == length for v in [temp_max, temp_min, precip, wind]):
            raise WeatherArchiveError("Malformed archive response: daily array lengths do not match.")

        daily = DailyWeather(
            date=[str(v) for v in dates],
            temperature_2m_max=[_to_float_or_none(v) for v in temp_max],
            temperature_2m_min=[_to_float_or_none(v) for v in temp_min],
            precipitation_sum=[_to_float_or_none(v) for v in precip],
            windspeed_10m_max=[_to_float_or_none(v) for v in wind],
        )

        avg_temp_max = _avg(daily.temperature_2m_max)
        avg_temp_min = _avg(daily.temperature_2m_min)
        total_precip = _sum(daily.precipitation_sum)
        avg_wind = _avg(daily.windspeed_10m_max)

        return MonthlyWeatherSummary(
            city=geocoded.name,
            country=geocoded.country,
            year=year,
            month=month,
            days_count=length,
            avg_temp_max_c=avg_temp_max,
            avg_temp_min_c=avg_temp_min,
            total_precip_mm=total_precip,
            avg_wind_max_kmh=avg_wind,
            daily=daily,
        )


    def get_current(self, latitude: float, longitude: float, timezone: str = "auto") -> CurrentWeather:
        data = self._get_json(
            f"{self.base_url_forecast}/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,wind_speed_10m,wind_direction_10m,weather_code,is_day",
                "timezone": timezone,
            },
            error_cls=WeatherArchiveError,
        )
        current = data.get("current")
        if not isinstance(current, dict):
            raise WeatherArchiveError("Malformed current weather response: missing 'current' object.")
        current_units = data.get("current_units")
        units = current_units if isinstance(current_units, dict) else {}
        return CurrentWeather(
            latitude=float(data["latitude"]),
            longitude=float(data["longitude"]),
            timezone=str(data.get("timezone") or timezone),
            elevation=float(data.get("elevation") or 0),
            time=str(current["time"]),
            temperature=float(current["temperature_2m"]),
            windspeed=float(current["wind_speed_10m"]),
            winddirection=float(current["wind_direction_10m"]),
            weathercode=int(current["weather_code"]),
            is_day=bool(current["is_day"]),
            units={
                "temperature": str(units.get("temperature_2m", "°C")),
                "windspeed": str(units.get("wind_speed_10m", "km/h")),
                "winddirection": str(units.get("wind_direction_10m", "°")),
            },
        )

    def get_current_for_location(self, location_name: str) -> tuple[GeocodedLocation, CurrentWeather] | None:
        try:
            loc = self.geocode_city(location_name)
        except WeatherNotFoundError:
            return None
        weather = self.get_current(loc.latitude, loc.longitude, timezone=loc.timezone or "auto")
        return loc, weather

    def get_forecast_for_location(
        self,
        location_name: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> tuple[GeocodedLocation, DailyWeather] | None:
        """Return a daily forecast for a location, defaulting to the next seven days."""
        try:
            loc = self.geocode_city(location_name)
        except WeatherNotFoundError:
            return None

        start = start_date or datetime.utcnow().date()
        end = end_date or (start + timedelta(days=6))
        if end < start:
            raise WeatherArchiveError("Forecast end date must not precede the start date.")
        if (end - start).days > 15:
            raise WeatherArchiveError("Forecast range must not exceed 16 days.")

        payload = self._get_json(
            f"{self.base_url_forecast}/forecast",
            params={
                "latitude": loc.latitude,
                "longitude": loc.longitude,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                "timezone": loc.timezone or "auto",
            },
            error_cls=WeatherArchiveError,
        )
        daily_payload = payload.get("daily")
        if not isinstance(daily_payload, dict):
            raise WeatherArchiveError("Malformed forecast response: missing 'daily' object.")

        values = [
            daily_payload.get("time"),
            daily_payload.get("weather_code"),
            daily_payload.get("temperature_2m_max"),
            daily_payload.get("temperature_2m_min"),
            daily_payload.get("precipitation_sum"),
            daily_payload.get("wind_speed_10m_max"),
        ]
        if not all(isinstance(value, list) for value in values):
            raise WeatherArchiveError("Malformed forecast response: one or more daily arrays are missing.")
        length = len(values[0])
        if length == 0 or not all(len(value) == length for value in values[1:]):
            raise WeatherArchiveError("Malformed forecast response: daily array lengths do not match.")

        return loc, DailyWeather(
            date=[str(value) for value in values[0]],
            weathercode=[_to_int_or_none(value) for value in values[1]],
            temperature_2m_max=[_to_float_or_none(value) for value in values[2]],
            temperature_2m_min=[_to_float_or_none(value) for value in values[3]],
            precipitation_sum=[_to_float_or_none(value) for value in values[4]],
            windspeed_10m_max=[_to_float_or_none(value) for value in values[5]],
        )


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _avg(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 2)


def _sum(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present), 2)
