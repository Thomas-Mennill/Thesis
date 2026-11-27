"""Export a full-day NS schedule and a human-readable 16:00-17:00 CSV.

The script downloads and caches OVapi's open Netherlands GTFS timetable.
The station input file may contain station names, station codes, or UIC codes,
one per line. Empty lines and lines beginning with '#' are ignored.

Example:
    python NS_Station_Schedule_To_CSV.py --date 2026-11-26
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import zipfile
from datetime import date, datetime, timedelta
from email.utils import formatdate
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd


GTFS_FEED_URL = "https://gtfs.ovapi.nl/nl/gtfs-nl.zip"
GTFS_CACHE_DIR = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "NS_Station_Schedule_To_CSV"
GTFS_CACHE_FILE = GTFS_CACHE_DIR / "gtfs-nl.zip"
GTFS_CACHE_MAX_AGE = timedelta(days=1)
GTFS_DOWNLOAD_TIMEOUT = 180
GTFS_TIMEZONE = ZoneInfo("Europe/Amsterdam")
CORE_STATIONS_FILE = Path("stations_core.txt")
EXPANDED_STATIONS_FILE = Path("stations_expanded.txt")
STATION_DATA_FILE = Path(__file__).with_name("stations-2023-09.csv")
OUTPUT_FIELDS = (
    "train_number",
    "vehicle",
    "event_time",
    "event_type",
    "station",
    "platform",
)
GTFS_CORE_FILES = {"agency.txt", "routes.txt", "trips.txt", "stops.txt", "stop_times.txt"}


def normalise(value: Any) -> str:
    """Return a case-insensitive representation suitable for matching."""
    return str(value).strip().casefold() if value is not None else ""


def load_station_mappings(
    path: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Load NS station long names, codes, and UIC codes from the station CSV."""
    name_to_code: dict[str, str] = {}
    code_to_name: dict[str, str] = {}
    uic_to_code: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as station_file:
        reader = csv.DictReader(station_file)
        required_fields = {"code", "uic", "name_long"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(
                f"Station data file must contain columns: {', '.join(sorted(required_fields))}"
            )
        for row in reader:
            code = (row.get("code") or "").strip()
            long_name = (row.get("name_long") or "").strip()
            uic_code = (row.get("uic") or "").strip()
            if not code or not long_name:
                continue
            name_to_code[normalise(long_name)] = code
            code_to_name[normalise(code)] = long_name
            if uic_code:
                uic_to_code[normalise(uic_code)] = code
    if not name_to_code:
        raise ValueError(f"Station data file contains no usable stations: {path}")
    return name_to_code, code_to_name, uic_to_code


ns_station_name_to_code, ns_station_code_to_name, ns_station_uic_to_code = (
    load_station_mappings(STATION_DATA_FILE)
)


def load_stations(path: Path) -> set[str]:
    """Read station names/codes from a text file."""
    with path.open(encoding="utf-8-sig") as station_file:
        stations = set()
        for line in station_file:
            station = line.split("#", 1)[0].strip().rstrip("*").strip()
            if station:
                stations.add(normalise(station))
    if not stations:
        raise ValueError(f"Station file contains no stations: {path}")
    return stations


def station_code(value: str) -> str:
    """Resolve a station long name, code, or UIC code to its NS station code."""
    station = normalise(value)
    if station in ns_station_name_to_code:
        return ns_station_name_to_code[station]
    if station in ns_station_uic_to_code:
        return ns_station_uic_to_code[station]
    if station in ns_station_code_to_name:
        return station.upper()
    raise ValueError(f"Station not found in {STATION_DATA_FILE.name}: {value}")


def gtfs_member(archive: zipfile.ZipFile, filename: str) -> str | None:
    target = filename.casefold()
    return next(
        (
            member
            for member in archive.namelist()
            if PurePosixPath(member).name.casefold() == target
        ),
        None,
    )


def iter_gtfs_rows(
    archive: zipfile.ZipFile,
    filename: str,
    required: bool = True,
) -> Iterator[dict[str, str]]:
    member = gtfs_member(archive, filename)
    if member is None:
        if required:
            raise ValueError(f"GTFS feed is missing {filename}")
        return
    with archive.open(member) as binary_file:
        with TextIOWrapper(binary_file, encoding="utf-8-sig", newline="") as text_file:
            yield from csv.DictReader(text_file)


def valid_gtfs_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            members = {
                PurePosixPath(member).name.casefold()
                for member in archive.namelist()
            }
    except zipfile.BadZipFile:
        return False
    return GTFS_CORE_FILES.issubset(members)


def download_gtfs_feed(cache_path: Path = GTFS_CACHE_FILE) -> Path:
    cache_valid = cache_path.is_file() and valid_gtfs_zip(cache_path)
    if cache_valid and datetime.now().timestamp() - cache_path.stat().st_mtime < GTFS_CACHE_MAX_AGE.total_seconds():
        print(f"Using cached GTFS timetable: {cache_path}")
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": "NSStationSchedule/1.0 (local timetable export)",
        "Accept-Encoding": "gzip",
    }
    if cache_valid:
        headers["If-Modified-Since"] = formatdate(cache_path.stat().st_mtime, usegmt=True)
    request = Request(GTFS_FEED_URL, headers=headers)
    partial_path = cache_path.with_name(cache_path.name + ".part")
    try:
        try:
            with urlopen(request, timeout=GTFS_DOWNLOAD_TIMEOUT) as response:
                content_length = response.headers.get("Content-Length")
                if content_length and content_length.isdigit():
                    size_mb = int(content_length) / (1024 * 1024)
                    print(f"Downloading GTFS timetable ({size_mb:.0f} MB) from {GTFS_FEED_URL}")
                else:
                    print(f"Downloading GTFS timetable from {GTFS_FEED_URL}")
                content_encoding = response.headers.get("Content-Encoding", "").casefold()
                with partial_path.open("wb") as destination:
                    if content_encoding == "gzip":
                        with gzip.GzipFile(fileobj=response) as source:
                            shutil.copyfileobj(source, destination, length=1024 * 1024)
                    else:
                        shutil.copyfileobj(response, destination, length=1024 * 1024)
        except HTTPError as error:
            if error.code == 304 and cache_valid:
                os.utime(cache_path, None)
                print(f"Cached GTFS timetable is current: {cache_path}")
                return cache_path
            raise RuntimeError(
                f"GTFS download failed ({error.code}) from {GTFS_FEED_URL}: {error.reason}"
            ) from error
        except URLError as error:
            raise RuntimeError(
                f"Could not download GTFS timetable from {GTFS_FEED_URL}: {error.reason}"
            ) from error

        if not valid_gtfs_zip(partial_path):
            raise RuntimeError(f"Downloaded GTFS feed is invalid or incomplete: {GTFS_FEED_URL}")
        os.replace(partial_path, cache_path)
    finally:
        if partial_path.exists():
            partial_path.unlink()
    print(f"Cached GTFS timetable: {cache_path}")
    return cache_path


def gtfs_date(value: str) -> date | None:
    value = value.strip()
    if len(value) != 8 or not value.isdigit():
        return None
    try:
        return date(int(value[:4]), int(value[4:6]), int(value[6:8]))
    except ValueError:
        return None


def active_services_by_date(
    archive: zipfile.ZipFile,
    service_dates: set[date],
) -> dict[date, set[str]]:
    active = {service_date: set() for service_date in service_dates}
    has_calendar = gtfs_member(archive, "calendar.txt") is not None
    has_exceptions = gtfs_member(archive, "calendar_dates.txt") is not None
    if not has_calendar and not has_exceptions:
        raise ValueError("GTFS feed has neither calendar.txt nor calendar_dates.txt")

    for row in iter_gtfs_rows(archive, "calendar.txt", required=False):
        service_id = (row.get("service_id") or "").strip()
        start = gtfs_date(row.get("start_date", ""))
        end = gtfs_date(row.get("end_date", ""))
        if not service_id or start is None or end is None:
            continue
        for service_date in service_dates:
            weekday = service_date.strftime("%A").casefold()
            if start <= service_date <= end and row.get(weekday) == "1":
                active[service_date].add(service_id)

    for row in iter_gtfs_rows(archive, "calendar_dates.txt", required=False):
        service_id = (row.get("service_id") or "").strip()
        exception_date = gtfs_date(row.get("date", ""))
        if not service_id or exception_date not in service_dates:
            continue
        if row.get("exception_type") == "1":
            active[exception_date].add(service_id)
        elif row.get("exception_type") == "2":
            active[exception_date].discard(service_id)
    return active


def ns_agency_ids(archive: zipfile.ZipFile) -> set[str]:
    agency_ids = set()
    for row in iter_gtfs_rows(archive, "agency.txt"):
        name = normalise(row.get("agency_name"))
        if (
            name == "ns"
            or name.startswith("ns ")
            or "nederlandse spoorwegen" in name
        ):
            agency_ids.add((row.get("agency_id") or "").strip())
    agency_ids.discard("")
    if not agency_ids:
        raise ValueError("No NS operator was found in the OVapi GTFS feed")
    return agency_ids


def is_rail_route(route_type: str) -> bool:
    try:
        value = int(route_type)
    except (TypeError, ValueError):
        return False
    return value == 2 or 100 <= value <= 117


def ns_rail_routes(
    archive: zipfile.ZipFile,
) -> dict[str, str]:
    operator_ids = ns_agency_ids(archive)
    routes = {}
    for row in iter_gtfs_rows(archive, "routes.txt"):
        route_id = (row.get("route_id") or "").strip()
        agency_id = (row.get("agency_id") or "").strip()
        if route_id and agency_id in operator_ids and is_rail_route(row.get("route_type", "")):
            routes[route_id] = (
                row.get("route_short_name")
                or row.get("route_long_name")
                or route_id
            ).strip()
    if not routes:
        raise ValueError("No NS rail routes were found in the OVapi GTFS feed")
    return routes


def selected_station_aliases(
    selected_stations: set[str],
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    aliases: dict[str, tuple[str, str]] = {}
    selected_by_code: dict[str, tuple[str, str]] = {}
    for station in selected_stations:
        code = station_code(station)
        name = ns_station_code_to_name[normalise(code)]
        info = (code, name)
        selected_by_code[normalise(code)] = info
        for alias in (station, code, name):
            aliases[normalise(alias)] = info
        for uic, mapped_code in ns_station_uic_to_code.items():
            if normalise(mapped_code) == normalise(code):
                aliases[normalise(uic)] = info
    return aliases, selected_by_code


def selected_gtfs_stops(
    archive: zipfile.ZipFile,
    aliases: dict[str, tuple[str, str]],
    selected_by_code: dict[str, tuple[str, str]],
) -> dict[str, tuple[tuple[str, str], str]]:
    stops = list(iter_gtfs_rows(archive, "stops.txt"))
    stops_by_id = {
        (row.get("stop_id") or "").strip(): row
        for row in stops
        if (row.get("stop_id") or "").strip()
    }
    selected: dict[str, tuple[tuple[str, str], str]] = {}
    matched_codes: set[str] = set()
    for stop in stops:
        stop_id = (stop.get("stop_id") or "").strip()
        if not stop_id:
            continue
        candidates = [stop]
        parent_id = (stop.get("parent_station") or "").strip()
        if parent_id in stops_by_id:
            candidates.append(stops_by_id[parent_id])
        info = None
        for candidate in candidates:
            for field in ("stop_code", "stop_name", "stop_id"):
                info = aliases.get(normalise(candidate.get(field)))
                if info:
                    break
            if info:
                break
        if info:
            selected[stop_id] = (info, (stop.get("platform_code") or "").strip())
            matched_codes.add(normalise(info[0]))

    missing = [
        f"{code} ({name})"
        for normalized_code, (code, name) in selected_by_code.items()
        if normalized_code not in matched_codes
    ]
    if missing:
        raise ValueError(
            "No OVapi GTFS stops matched selected station(s): " + ", ".join(missing)
        )
    return selected


def gtfs_event_datetime(service_date: date, value: str) -> datetime:
    parts = value.strip().split(":")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Invalid GTFS time: {value}")
    hours, minutes, seconds = (int(part) for part in parts)
    if minutes > 59 or seconds > 59:
        raise ValueError(f"Invalid GTFS time: {value}")
    midnight = datetime(
        service_date.year,
        service_date.month,
        service_date.day,
        tzinfo=GTFS_TIMEZONE,
    )
    return midnight + timedelta(hours=hours, minutes=minutes, seconds=seconds)


def gtfs_rows_for_date(
    archive: zipfile.ZipFile,
    core_stations: set[str],
    expanded_stations: set[str],
    target_date: date,
) -> list[dict[str, str]]:
    service_dates = {target_date - timedelta(days=1), target_date}
    services = active_services_by_date(archive, service_dates)
    service_dates_by_id: dict[str, set[date]] = {}
    for service_date, service_ids in services.items():
        for service_id in service_ids:
            service_dates_by_id.setdefault(service_id, set()).add(service_date)
    if not service_dates_by_id:
        return []

    routes = ns_rail_routes(archive)
    core_aliases, core_by_code = selected_station_aliases(core_stations)
    expanded_aliases, expanded_by_code = selected_station_aliases(expanded_stations)
    aliases = {**core_aliases, **expanded_aliases}
    all_stations_by_code = {**core_by_code, **expanded_by_code}
    stop_info = selected_gtfs_stops(archive, aliases, all_stations_by_code)
    core_stop_ids = {
        stop_id
        for stop_id, (station, _) in stop_info.items()
        if normalise(station[0]) in core_by_code
    }
    expanded_stop_info = {
        stop_id: info
        for stop_id, info in stop_info.items()
        if normalise(info[0][0]) in expanded_by_code
    }
    trips: dict[str, tuple[str, str]] = {}
    for row in iter_gtfs_rows(archive, "trips.txt"):
        trip_id = (row.get("trip_id") or "").strip()
        service_id = (row.get("service_id") or "").strip()
        route_id = (row.get("route_id") or "").strip()
        if (
            trip_id
            and service_id in service_dates_by_id
            and route_id in routes
        ):
            train_number = (
                row.get("trip_short_name")
                or routes[route_id]
                or trip_id
            ).strip()
            trips[trip_id] = (service_id, train_number)

    core_trip_ids: set[str] = set()
    expanded_events_by_trip: dict[
        str, list[tuple[dict[str, str], tuple[tuple[str, str], str]]]
    ] = {}
    for stop_time in iter_gtfs_rows(archive, "stop_times.txt"):
        trip_id = (stop_time.get("trip_id") or "").strip()
        if trip_id not in trips:
            continue
        stop_id = (stop_time.get("stop_id") or "").strip()
        if stop_id in core_stop_ids:
            core_trip_ids.add(trip_id)
        if stop_id in expanded_stop_info:
            expanded_events_by_trip.setdefault(trip_id, []).append(
                (stop_time, expanded_stop_info[stop_id])
            )

    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str, str, str]] = set()
    for trip_id in core_trip_ids:
        service_id, train_number = trips[trip_id]
        for stop_time, ((code, name), platform) in expanded_events_by_trip.get(trip_id, []):
            for service_date in service_dates_by_id[service_id]:
                for event_type, field in (
                    ("arrival", "arrival_time"),
                    ("departure", "departure_time"),
                ):
                    value = (stop_time.get(field) or "").strip()
                    if not value:
                        continue
                    timestamp = gtfs_event_datetime(service_date, value)
                    if timestamp.date() != target_date:
                        continue
                    event_time = timestamp.isoformat(timespec="seconds")
                    row_key = (
                        trip_id,
                        train_number,
                        event_time,
                        event_type,
                        code,
                        platform,
                    )
                    if row_key in seen:
                        continue
                    seen.add(row_key)
                    rows.append(
                        {
                            "train_number": train_number,
                            "vehicle": "",
                            "event_time": event_time,
                            "event_type": event_type,
                            "station": name,
                            "platform": platform,
                        }
                    )
    return rows


def human_readable_hourly_table(rows: list[dict[str, str]]) -> pd.DataFrame:
    """Make station/event rows with separate time and platform columns per train."""
    events: dict[tuple[str, str], dict[str, list[tuple[str, str]]]] = {}
    for row in rows:
        timestamp = datetime.fromisoformat(row["event_time"]).astimezone(GTFS_TIMEZONE)
        if timestamp.hour != 16:
            continue
        station = row["station"]
        event_type = row["event_type"]
        train = row["train_number"]
        platform = row["platform"]
        event = (f"{timestamp:%H:%M}", platform)
        events.setdefault((station, event_type), {}).setdefault(train, []).append(event)

    trains = sorted({train for train_events in events.values() for train in train_events})
    train_columns = [
        column
        for train in trains
        for column in (f"Train {train} Time", f"Train {train} Platform")
    ]
    table_rows = []
    for station, event_type in sorted(
        events,
        key=lambda item: (item[0].casefold(), 0 if item[1] == "arrival" else 1),
    ):
        row: dict[str, str] = {
            "Station": station,
            "Event": event_type.capitalize(),
        }
        for train in trains:
            event_values = events[(station, event_type)].get(train, [])
            row[f"Train {train} Time"] = "; ".join(
                event_time for event_time, _ in event_values
            )
            row[f"Train {train} Platform"] = "; ".join(
                platform for _, platform in event_values
            )
        table_rows.append(row)
    return pd.DataFrame(table_rows, columns=["Station", "Event"] + train_columns)


def export_schedule(
    core_stations_file: Path,
    expanded_stations_file: Path,
    output_file: Path,
    human_readable_output_file: Path | None = None,
    schedule_date: date | None = None,
) -> int:
    core_stations = load_stations(core_stations_file)
    expanded_stations = load_stations(expanded_stations_file)
    today = datetime.now(GTFS_TIMEZONE).date()
    requested_date = schedule_date or today
    feed_path = download_gtfs_feed()

    with zipfile.ZipFile(feed_path) as archive:
        rows = gtfs_rows_for_date(
            archive, core_stations, expanded_stations, requested_date
        )
        used_date = requested_date
        if not rows and requested_date != today:
            print(
                f"No NS timetable data found for {requested_date}; "
                f"falling back to today ({today})."
            )
            rows = gtfs_rows_for_date(
                archive, core_stations, expanded_stations, today
            )
            used_date = today

    if not rows:
        raise ValueError(
            f"No NS train departures were found for {requested_date}"
            + (f" or today ({today})" if requested_date != today else "")
        )

    routes_without_platforms: dict[str, set[str]] = {}
    for row in rows:
        if not row["platform"].strip():
            routes_without_platforms.setdefault(row["train_number"], set()).add(
                row["station"]
            )
    if routes_without_platforms:
        missing_platforms = "; ".join(
            f"{train_number} ({', '.join(sorted(stations))})"
            for train_number, stations in sorted(routes_without_platforms.items())
        )
        print(
            "Error (advisory): No platform assigned for route(s): "
            f"{missing_platforms}. Continuing."
        )

    rows.sort(key=lambda row: (row["event_time"], row["train_number"], row["station"], row["event_type"]))
    print(f"Using scheduled timetable for {used_date} (Europe/Amsterdam)")
    pd.DataFrame(rows, columns=OUTPUT_FIELDS).to_parquet(
        output_file,
        index=False,
    )
    if human_readable_output_file is None:
        human_readable_output_file = output_file.with_name(
            f"{output_file.stem}_{used_date}_1600-1700.csv"
        )
    hourly_table = human_readable_hourly_table(rows)
    hourly_table.to_csv(human_readable_output_file, index=False, encoding="utf-8-sig")
    print(
        f"Wrote {len(hourly_table)} station/event rows for 16:00-17:00 "
        f"to {human_readable_output_file}"
    )
    return len(rows)


def parse_service_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"Invalid date {value!r}; use YYYY-MM-DD"
        ) from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find trains serving core stations and export their full-day schedule "
            "at expanded stations."
        )
    )
    parser.add_argument(
        "--core-stations-file",
        type=Path,
        default=CORE_STATIONS_FILE,
        help=f"Station list used to select trains (default: {CORE_STATIONS_FILE})",
    )
    parser.add_argument(
        "--expanded-stations-file",
        "--stations-file",
        dest="expanded_stations_file",
        type=Path,
        default=EXPANDED_STATIONS_FILE,
        help=(
            "Station list whose stops are exported for selected trains "
            f"(default: {EXPANDED_STATIONS_FILE})"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("ns_station_schedule.parquet"),
        help="Full-day event-level Parquet output",
    )
    parser.add_argument(
        "--human-readable-output",
        type=Path,
        default=None,
        help="16:00-17:00 CSV output (default: <output>_<date>_1600-1700.csv)",
    )
    parser.add_argument(
        "--date",
        type=parse_service_date,
        default=None,
        help="Service date in YYYY-MM-DD format (default: today; falls back to today if unavailable)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        row_count = export_schedule(
            args.core_stations_file,
            args.expanded_stations_file,
            args.output,
            args.human_readable_output,
            args.date,
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from error
    print(f"Wrote {row_count} schedule events to {args.output}")


if __name__ == "__main__":
    main()
