import math
import os
from typing import Any
from datetime import datetime

import requests
from dotenv import load_dotenv


load_dotenv()

TRANSITLAND_API_KEY = os.getenv("TRANSITLAND_API_KEY")

STREET_ROUTING_URL = (
    "https://transit.land/api/v2/routing/valhalla/route"
)

TRANSIT_ROUTING_URL = (
    "https://transit.land/api/v2/routing/otp/plan"
)

STOPS_URL = (
    "https://transit.land/api/v2/rest/stops"
)

REQUEST_TIMEOUT = 30

FALLBACK_STOP_LIMIT = 25

FALLBACK_STOP_RADIUS_METERS = 5000


def _check_api_key() -> None:
    if not TRANSITLAND_API_KEY:
        raise ValueError(
            "TRANSITLAND_API_KEY is not set. "
            "Add it to your .env file."
        )


def _seconds_to_minutes(
    seconds: float | int | None,
) -> float | None:
    if seconds is None:
        return None

    return round(float(seconds) / 60, 1)


def _meters_to_miles(
    meters: float | int | None,
) -> float | None:
    if meters is None:
        return None

    return round(float(meters) / 1609.344, 1)


def _haversine_miles(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    radius_miles = 3958.7613

    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)

    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_rad)
        * math.cos(lat2_rad)
        * math.sin(delta_lon / 2) ** 2
    )

    return radius_miles * 2 * math.asin(math.sqrt(a))


def get_driving_route(
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> dict[str, Any]:

    _check_api_key()

    request_body = {
        "locations": [
            {
                "lat": origin_lat,
                "lon": origin_lon,
            },
            {
                "lat": destination_lat,
                "lon": destination_lon,
            },
        ],
        "costing": "auto",
        "units": "miles",
    }

    response = requests.post(
        STREET_ROUTING_URL,
        headers={
            "apikey": TRANSITLAND_API_KEY,
            "Content-Type": "application/json",
        },
        json=request_body,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()
    trip = data.get("trip", {})
    summary = trip.get("summary", {})

    return {
        "available": True,
        "duration_minutes": _seconds_to_minutes(
            summary.get("time")
        ),
        "distance_miles": summary.get("length"),
    }


def _parse_transit_legs(
    itinerary: dict[str, Any],
) -> list[dict[str, Any]]:

    legs = []

    for leg in itinerary.get("legs", []):
        mode = leg.get("mode")

        leg_data = {
            "mode": mode,
            "duration_minutes": _seconds_to_minutes(
                leg.get("duration")
            ),
            "distance_miles": _meters_to_miles(
                leg.get("distance")
            ),
        }

        if mode not in {"WALK", "BICYCLE", "CAR"}:
            leg_data["route"] = (
                leg.get("route")
                or leg.get("routeShortName")
                or leg.get("routeLongName")
            )

        legs.append(leg_data)

    return legs

def _merge_consecutive_walking_legs(
    legs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = []

    for leg in legs:
        if (
            merged
            and merged[-1]["mode"] == "WALK"
            and leg["mode"] == "WALK"
        ):
            merged[-1]["duration_minutes"] = round(
                (
                    merged[-1]["duration_minutes"] or 0
                )
                + (
                    leg["duration_minutes"] or 0
                ),
                1,
            )

            merged[-1]["distance_miles"] = round(
                (
                    merged[-1]["distance_miles"] or 0
                )
                + (
                    leg["distance_miles"] or 0
                ),
                2,
            )

            if leg.get("route"):
                merged[-1]["route"] = leg["route"]

        else:
            merged.append(dict(leg))

    return merged

def _build_transit_result(
    itinerary: dict[str, Any],
) -> dict[str, Any]:
    legs = _parse_transit_legs(itinerary)

    walking_minutes = 0.0
    walking_miles = 0.0
    transit_leg_count = 0

    for leg in legs:
        if leg["mode"] == "WALK":
            walking_minutes += leg["duration_minutes"] or 0
            walking_miles += leg["distance_miles"] or 0

        elif leg["mode"] not in {
            "BICYCLE",
            "CAR",
        }:
            transit_leg_count += 1

    transfers = max(transit_leg_count - 1, 0)

    return {
        "available": transit_leg_count > 0,
        "duration_minutes": _seconds_to_minutes(
            itinerary.get("duration")
        ),
        "transfers": transfers if transit_leg_count > 0 else None,
        "walking_minutes": round(walking_minutes, 1),
        "walking_miles": round(walking_miles, 1),
        "legs": legs,
    }


def _get_walking_route(
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> dict[str, Any] | None:
    request_body = {
        "locations": [
            {
                "lat": origin_lat,
                "lon": origin_lon,
            },
            {
                "lat": destination_lat,
                "lon": destination_lon,
            },
        ],
        "costing": "pedestrian",
        "units": "miles",
    }

    response = requests.post(
        STREET_ROUTING_URL,
        headers={
            "apikey": TRANSITLAND_API_KEY,
            "Content-Type": "application/json",
        },
        json=request_body,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()
    trip = data.get("trip", {})
    summary = trip.get("summary", {})

    if not summary:
        return None

    if summary.get("time") is None or summary.get("length") is None:
        return None

    return {
        "duration_minutes": _seconds_to_minutes(
            summary.get("time")
        ),
        "distance_miles": summary.get("length"),
    }


def _get_nearby_transit_stops(
    destination_lat: float,
    destination_lon: float,
) -> list[dict[str, Any]]:
    response = requests.get(
        STOPS_URL,
        headers={
            "apikey": TRANSITLAND_API_KEY,
        },
        params={
            "lat": destination_lat,
            "lon": destination_lon,
            "radius": FALLBACK_STOP_RADIUS_METERS,
            "limit": 100,
        },
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    stops = response.json().get("stops", [])

    candidates = []

    for stop in stops:
        geometry = stop.get("geometry") or {}
        coordinates = geometry.get("coordinates")

        if not coordinates or len(coordinates) < 2:
            continue

        stop_lon = coordinates[0]
        stop_lat = coordinates[1]

        if stop_lat is None or stop_lon is None:
            continue

        distance = _haversine_miles(
            destination_lat,
            destination_lon,
            stop_lat,
            stop_lon,
        )

        candidates.append(
            {
                "lat": stop_lat,
                "lon": stop_lon,
                "name": (
                    stop.get("stop_name")
                    or stop.get("name")
                    or "Transit stop"
                ),
                "onestop_id": stop.get("onestop_id"),
                "distance_miles": distance,
            }
        )

    candidates.sort(
        key=lambda stop: stop["distance_miles"]
    )

    return candidates[:FALLBACK_STOP_LIMIT]

def _current_transit_datetime() -> tuple[str, str]:
    now = datetime.now()

    return (
        now.strftime("%Y-%m-%d"),
        now.strftime("%H:%M"),
    )

def _try_transit_fallback(
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> dict[str, Any] | None:
    stops = _get_nearby_transit_stops(
        destination_lat,
        destination_lon,
    )

    if not stops:
        return None

    best_result = None
    best_total_minutes = None

    for stop in stops:
        try:
            response = requests.get(
                TRANSIT_ROUTING_URL,
                headers={
                    "apikey": TRANSITLAND_API_KEY,
                },
                params={
                    "fromPlace": (
                        f"{origin_lat},{origin_lon}"
                    ),
                    "toPlace": (
                        f"{stop['lat']},{stop['lon']}"
                    ),
                    "maxItineraries": 10,
                },
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            data = response.json()
            itineraries = data.get("plan", {}).get(
                "itineraries",
                [],
            )

        except requests.RequestException:
            continue

        transit_itineraries = [
            itinerary
            for itinerary in itineraries
            if any(
                leg.get("mode") not in {
                    "WALK",
                    "BICYCLE",
                    "CAR",
                }
                for leg in itinerary.get("legs", [])
            )
        ]

        if not transit_itineraries:
            continue

        itinerary = min(
            transit_itineraries,
            key=lambda item: item.get(
                "duration",
                float("inf"),
            ),
        )

        transit_result = _build_transit_result(
            itinerary
        )

        walking_result = _get_walking_route(
            stop["lat"],
            stop["lon"],
            destination_lat,
            destination_lon,
        )

        if walking_result is None:
            continue

        transit_minutes = (
            transit_result["duration_minutes"] or 0
        )

        walking_minutes = (
            walking_result["duration_minutes"] or 0
        )

        total_minutes = (
            transit_minutes + walking_minutes
        )

        combined_legs = list(
            transit_result["legs"]
        )

        combined_legs.append(
            {
                "mode": "WALK",
                "duration_minutes": (
                    walking_result["duration_minutes"]
                ),
                "distance_miles": (
                    walking_result["distance_miles"]
                ),
                "route": (
                    f"Walk from {stop['name']} "
                    "to destination"
                ),
            }
        )

        combined_legs = _merge_consecutive_walking_legs(
            combined_legs
        )

        combined_result = {
            "available": True,
            "duration_minutes": round(
                total_minutes,
                1,
            ),
            "transfers": transit_result[
                "transfers"
            ],
            "walking_minutes": round(
                (
                    transit_result["walking_minutes"]
                    or 0
                )
                + (
                    walking_result["duration_minutes"]
                    or 0
                ),
                1,
            ),
            "walking_miles": round(
                (
                    transit_result["walking_miles"]
                    or 0
                )
                + (
                    walking_result["distance_miles"]
                    or 0
                ),
                1,
            ),
            "legs": combined_legs,
        }

        if (
            best_total_minutes is None
            or total_minutes < best_total_minutes
        ):
            best_total_minutes = total_minutes
            best_result = combined_result

    return best_result
def _try_transit_fallback(
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> dict[str, Any] | None:
    stops = _get_nearby_transit_stops(
        destination_lat,
        destination_lon,
    )

    if not stops:
        return None

    date, time = _current_transit_datetime()

    best_result = None
    best_total_minutes = None

    for stop in stops:

        try:
            response = requests.get(
                TRANSIT_ROUTING_URL,
                headers={
                    "apikey": TRANSITLAND_API_KEY,
                },
                params={
                    "fromPlace": (
                        f"{origin_lat},{origin_lon}"
                    ),
                    "toPlace": (
                        f"{stop['lat']},{stop['lon']}"
                    ),
                    "date": date,
                    "time": time,
                    "maxItineraries": 10,
                },
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            data = response.json()

        except requests.RequestException:
            continue

        itineraries = (
            data
            .get("plan", {})
            .get("itineraries", [])
        )

        transit_itineraries = [
            itinerary
            for itinerary in itineraries
            if any(
                leg.get("mode") not in {
                    "WALK",
                    "BICYCLE",
                    "CAR",
                }
                for leg in itinerary.get("legs", [])
            )
        ]

        if not transit_itineraries:
            continue

        itinerary = min(
            transit_itineraries,
            key=lambda item: item.get(
                "duration",
                float("inf"),
            ),
        )

        transit_result = _build_transit_result(
            itinerary
        )

        try:
            walking_result = _get_walking_route(
                stop["lat"],
                stop["lon"],
                destination_lat,
                destination_lon,
            )
        except requests.RequestException:
            continue

        if walking_result is None:
            continue

        transit_minutes = (
            transit_result["duration_minutes"] or 0
        )

        final_walk_minutes = (
            walking_result["duration_minutes"] or 0
        )

        total_minutes = (
            transit_minutes
            + final_walk_minutes
        )

        combined_legs = list(
            transit_result["legs"]
        )

        combined_legs.append(
            {
                "mode": "WALK",
                "duration_minutes": (
                    walking_result["duration_minutes"]
                ),
                "distance_miles": (
                    walking_result["distance_miles"]
                ),
                "route": (
                    f"Walk from {stop['name']} "
                    "to destination"
                ),
            }
        )

        combined_result = {
            "available": True,
            "duration_minutes": round(
                total_minutes,
                1,
            ),
            "transfers": transit_result[
                "transfers"
            ],
            "walking_minutes": round(
                (
                    transit_result["walking_minutes"]
                    or 0
                )
                + final_walk_minutes,
                1,
            ),
            "walking_miles": round(
                (
                    transit_result["walking_miles"]
                    or 0
                )
                + (
                    walking_result["distance_miles"]
                    or 0
                ),
                1,
            ),
            "legs": combined_legs,
        }

        if (
            best_total_minutes is None
            or total_minutes < best_total_minutes
        ):
            best_total_minutes = total_minutes
            best_result = combined_result

    return best_result

def get_transit_route(
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> dict[str, Any]:

    _check_api_key()

    params = {
        "fromPlace": f"{origin_lat},{origin_lon}",
        "toPlace": f"{destination_lat},{destination_lon}",
        "maxItineraries": 10,
    }

    response = requests.get(
        TRANSIT_ROUTING_URL,
        headers={
            "apikey": TRANSITLAND_API_KEY,
        },
        params=params,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()

    plan = data.get("plan", {})
    itineraries = plan.get("itineraries", [])

    if itineraries:

        transit_itineraries = [
            itinerary
            for itinerary in itineraries
            if any(
                leg.get("mode") not in {
                    "WALK",
                    "BICYCLE",
                    "CAR",
                }
                for leg in itinerary.get("legs", [])
            )
        ]

        if transit_itineraries:
            itinerary = transit_itineraries[0]
            return _build_transit_result(
                itinerary
            )

        itinerary = itineraries[0]

        legs = _parse_transit_legs(
            itinerary
        )

        walking_minutes = 0.0
        walking_miles = 0.0

        for leg in legs:
            if leg["mode"] == "WALK":
                walking_minutes += (
                    leg["duration_minutes"] or 0
                )
                walking_miles += (
                    leg["distance_miles"] or 0
                )

        return {
            "available": False,
            "duration_minutes": None,
            "transfers": None,
            "walking_minutes": round(
                walking_minutes,
                1,
            ),
            "walking_miles": round(
                walking_miles,
                1,
            ),
            "legs": [],
        }

    fallback = _try_transit_fallback(
        origin_lat,
        origin_lon,
        destination_lat,
        destination_lon,
    )

    if fallback is not None:
        return fallback
    return {
        "available": False,
        "duration_minutes": None,
        "transfers": None,
        "walking_minutes": None,
        "walking_miles": None,
        "legs": [],
    }


def get_trial_accessibility(
    origin_lat: float,
    origin_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> dict[str, Any]:

    driving = get_driving_route(
        origin_lat,
        origin_lon,
        destination_lat,
        destination_lon,
    )

    transit = get_transit_route(
        origin_lat,
        origin_lon,
        destination_lat,
        destination_lon,
    )

    return {
        "driving": driving,
        "transit": transit,
    }