"""Position of the sun in the sky.

Uses the NOAA "General Solar Position Calculations" approximation. Accuracy is
about 0.5 degree, which is enough to find true north from the sun in a camera
image.
"""

from __future__ import annotations

import datetime as dt
import math


def solar_position(latitude: float, longitude: float, when_utc: dt.datetime) -> tuple[float, float]:
    """Return the sun position seen from a place on Earth.

    Args:
        latitude: degrees, positive north.
        longitude: degrees, positive east.
        when_utc: date and time in UTC (a naive datetime is read as UTC).

    Returns:
        (azimuth_deg, elevation_deg): azimuth clockwise from true north,
        elevation above the horizon.
    """
    day_of_year = when_utc.timetuple().tm_yday
    hour = when_utc.hour + when_utc.minute / 60.0 + when_utc.second / 3600.0
    g = 2.0 * math.pi / 365.0 * (day_of_year - 1 + (hour - 12.0) / 24.0)

    eq_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(g)
        - 0.032077 * math.sin(g)
        - 0.014615 * math.cos(2 * g)
        - 0.040849 * math.sin(2 * g)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(g)
        + 0.070257 * math.sin(g)
        - 0.006758 * math.cos(2 * g)
        + 0.000907 * math.sin(2 * g)
        - 0.002697 * math.cos(3 * g)
        + 0.00148 * math.sin(3 * g)
    )
    true_solar_minutes = hour * 60.0 + eq_time + 4.0 * longitude
    hour_angle = math.radians(true_solar_minutes / 4.0 - 180.0)
    lat = math.radians(latitude)

    cos_zenith = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(hour_angle)
    zenith = math.acos(max(-1.0, min(1.0, cos_zenith)))
    azimuth = math.degrees(
        math.atan2(math.sin(hour_angle), math.cos(hour_angle) * math.sin(lat) - math.tan(decl) * math.cos(lat))
    )
    return (azimuth + 180.0) % 360.0, 90.0 - math.degrees(zenith)
