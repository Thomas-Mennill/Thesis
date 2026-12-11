"""Display a railway string diagram from the complete event-times Parquet file.

The horizontal axis is time and the vertical axis is the ordered list of
stations. Each coloured line represents one train. Arrival/departure events
are shown as circles and pass-through events as crosses.
The script also writes platform utilization, counting both stops and trains
traversing platform tracks, including braking-time reservations.
It also creates direction-specific string diagrams for the configured
corridors.

Example:
    python Results_Visualization_Presentation.py train_event_times.parquet
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import pickle
import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import folium
import pandas as pd

from project_paths import (
    IMAGES_DIR,
    INPUT_ROLLING_STOCK_DIR,
    INTERNAL_NETWORK_DIR,
    INTERNAL_ROUTES_DIR,
    INTERNAL_RUNNING_TIME_DIR,
    INTERNAL_SCHEDULES_DIR,
    MAPS_DIR,
    cleanup_stale_output_files,
    clear_generated_output_directory,
    ensure_parent_directory,
)


CENTRAL_CORRIDOR_STATIONS = (
    "Amsterdam Zuid",
    "Amsterdam RAI",
    "Amsterdam Bijlmer ArenA",
    "Amsterdam Holendrecht",
    "Abcoude",
    "Breukelen",
    "Maarssen",
    "Utrecht Zuilen",
    "Utrecht Centraal",
    "Utrecht Vaartsche Rijn",
    "Bunnik",
    "Driebergen-Zeist",
    "Maarn",
    "Veenendaal-De Klomp",
    "Ede-Wageningen",
    "Wolfheze",
    "Oosterbeek",
    "Arnhem Centraal",
)

STATION_ORDER = CENTRAL_CORRIDOR_STATIONS
ALTERNATE_STATION_ORDER = tuple(reversed(CENTRAL_CORRIDOR_STATIONS))
CENTRAL_CORRIDOR = (
    CENTRAL_CORRIDOR_STATIONS[0],
    CENTRAL_CORRIDOR_STATIONS[-1],
)

TRAIN_TYPE_COLOURS = {
    "sprinter": "red",
    "freight": "green",
    "intercity": "blue",
    "ic": "blue",
    "ice": "blue",
    "maglev": "purple",
}
TRAIN_CLASSES = ("sprinter", "intercity", "ice", "maglev", "freight")
MAP_STATION_ORDER = ALTERNATE_STATION_ORDER
TRAIN_TYPE_ALIASES = {"ic": "intercity"}
TRAIN_TYPE_LABELS = {"intercity": "IC"}
DEFAULT_BRAKING_TIMES = INTERNAL_RUNNING_TIME_DIR / "braking_times_by_node.parquet"
DEFAULT_NETWORK_GRAPH = INTERNAL_NETWORK_DIR / "case_study_network.gpickle"
DEFAULT_EVENT_TIMES = INTERNAL_SCHEDULES_DIR / "train_event_times.parquet"
DEFAULT_ROUTE_GRAPHS = INTERNAL_ROUTES_DIR / "case_study_route_graphs.pkl"
DEFAULT_GTFS_SCHEDULE = INTERNAL_SCHEDULES_DIR / "ns_station_schedule.parquet"
DEFAULT_CORRIDOR_DIAGRAMS_DIR = IMAGES_DIR / "corridor_string_diagrams"
DEFAULT_NODE_TIMES_MAP = MAPS_DIR / "train_service_times_by_node.html"
DEFAULT_PLATFORM_UTILIZATION = (
    INTERNAL_RUNNING_TIME_DIR / "platform_utilization.parquet"
)
LEGACY_ROUTE_IDS = frozenset(str(route_id) for route_id in range(1, 23))
CORRIDOR_STRING_DIAGRAMS = (
    ("Amsterdam Centraal", "Amsterdam Bijlmer ArenA"),
    CENTRAL_CORRIDOR,
    ("Breukelen", "Woerden"),
    ("Maarn", "Veenendaal West"),
    ("Arnhem Centraal", "Nijmegen"),
    ("Arnhem Centraal", "Zevenaar"),
    ("Arnhem Velperpoort", "Dieren"),
)
CONTROL_STATION_CORRIDORS = (
    (CENTRAL_CORRIDOR_STATIONS, "Amsterdam Zuid"),
    (
        (
            "Amsterdam Centraal",
            "Amsterdam Muiderpoort",
            "Amsterdam Amstel",
            "Duivendrecht",
            "Amsterdam Bijlmer ArenA",
        ),
        "Amsterdam Centraal",
    ),
    (
        (
            "Amsterdam Centraal",
            "Amsterdam Muiderpoort",
            "Amsterdam Amstel",
            "Duivendrecht",
            "Amsterdam Bijlmer ArenA",
            "Amsterdam Holendrecht",
            "Abcoude",
            "Breukelen",
        ),
        "Amsterdam Centraal",
    ),
    (
        (
            "Arnhem Centraal",
            "Arnhem Zuid",
            "Elst",
            "Nijmegen Lent",
            "Nijmegen",
        ),
        "Nijmegen",
    ),
    (
        (
            "Arnhem Centraal",
            "Arnhem Velperpoort",
            "Westervoort",
            "Duiven",
            "Zevenaar",
        ),
        "Zevenaar",
    ),
    (
        (
            "Arnhem Centraal",
            "Arnhem Velperpoort",
            "Arnhem Presikhaaf",
            "Velp",
            "Rheden",
            "Dieren",
        ),
        "Dieren",
    ),
    (
        (
            "Utrecht Centraal",
            "Utrecht Vaartsche Rijn",
            "Bunnik",
            "Driebergen-Zeist",
            "Maarn",
            "Veenendaal West",
        ),
        "Veenendaal West",
    ),
)


@dataclass(frozen=True)
class StopEvent:
    """One arrival or departure event in a train's schedule."""

    event: str
    station: str
    time: datetime
    location_id: str


@dataclass(frozen=True)
class TrainRoute:
    """The ordered events for one train."""

    train_id: str
    events: tuple[StopEvent, ...]
    train_type: str = "unknown"


def parse_time(value: str) -> datetime:
    """Parse clock times, preserving elapsed hours beyond midnight."""
    parts = value.strip().split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(f"Invalid schedule time {value!r}")
    try:
        hours, minutes = int(parts[0]), int(parts[1])
        seconds = int(parts[2]) if len(parts) == 3 else 0
    except ValueError as error:
        raise ValueError(f"Invalid schedule time {value!r}") from error
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f"Invalid schedule time {value!r}")
    return datetime(1900, 1, 1) + timedelta(
        hours=hours,
        minutes=minutes,
        seconds=seconds,
    )


def load_event_times(
    parquet_file: Path,
    time_column: str = "time",
) -> list[TrainRoute]:
    """Read train events from the long-format event-times Parquet file."""
    frame = pd.read_parquet(parquet_file)
    required_columns = {
        "train", "event_id", "event_type", "location_id", "station",
        time_column,
    }
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Event-times Parquet is missing columns: {sorted(missing_columns)}"
        )

    grouped_events: dict[str, list[tuple[int, StopEvent]]] = {}
    for row_number, row in enumerate(frame.to_dict("records"), start=2):
        train_id = str(row["train"]).strip()
        station = str(row["station"]).strip()
        if not train_id or not station:
            raise ValueError(f"Missing train or station on Parquet row {row_number}")
        try:
            event_id = int(row["event_id"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid event ID on Parquet row {row_number}: "
                f"{row['event_id']!r}"
            ) from error
        time_value = row[time_column]
        if pd.isna(time_value) or not str(time_value).strip():
            continue
        event = StopEvent(
            event=str(row["event_type"]).strip().lower(),
            station=station,
            time=parse_time(str(time_value)),
            location_id=str(row["location_id"]).strip(),
        )
        grouped_events.setdefault(train_id, []).append((event_id, event))

    routes = [
        TrainRoute(
            train_id=train_id,
            events=tuple(
                event
                for _, event in sorted(
                    events,
                    key=lambda item: (item[1].time, item[0]),
                )
            ),
        )
        for train_id, events in grouped_events.items()
    ]

    if not routes:
        raise ValueError(f"Event-times Parquet contains no train events: {parquet_file}")
    return routes


def resolve_optimizer_event_times(
    schedule_file: Path | None = None,
    schedule_directory: Path | None = None,
) -> Path:
    """Select an explicit schedule or the latest optimizer event-time export."""
    if schedule_file is not None:
        schedule_file = Path(schedule_file)
        if not schedule_file.is_file():
            raise FileNotFoundError(schedule_file)
        return schedule_file

    schedule_directory = (
        INTERNAL_SCHEDULES_DIR
        if schedule_directory is None
        else Path(schedule_directory)
    )
    timestamped_outputs = []
    timestamp_pattern = re.compile(
        r"train_event_times_.+_(\d{8}_\d{6}_\d{6})"
        r"(?:_\d+)?\.parquet"
    )
    for path in schedule_directory.glob("train_event_times_*.parquet"):
        match = timestamp_pattern.fullmatch(path.name)
        if path.is_file() and match is not None:
            timestamped_outputs.append((
                match.group(1),
                path.stat().st_mtime_ns,
                path,
            ))
    if timestamped_outputs:
        return max(timestamped_outputs, key=lambda item: item[:2])[2]

    legacy_output = schedule_directory / "train_event_times.parquet"
    if legacy_output.is_file():
        return legacy_output
    raise FileNotFoundError(
        "No optimizer event-times output was found in "
        f"{schedule_directory}; run Train_Optimization.py first or pass a "
        "schedule path explicitly."
    )


def load_train_types(
    route_data_file: Path,
    gtfs_schedule_file: Path = DEFAULT_GTFS_SCHEDULE,
) -> dict[str, str]:
    """Load route categories from metadata and GTFS service classes."""
    with route_data_file.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route metadata CSV is empty: {route_data_file}")
    try:
        route_row = next(row for row in rows if row and row[0].strip() == "Route")
        type_row = next(
            row for row in rows if row and row[0].strip() == "Route Type"
        )
    except StopIteration as error:
        raise ValueError(
            f"Route metadata must contain Route and Route Type rows: "
            f"{route_data_file}"
        ) from error
    train_types = {
        route_id.strip(): TRAIN_TYPE_ALIASES.get(
            train_type.strip().casefold(),
            train_type.strip().casefold(),
        )
        for route_id, train_type in zip(route_row[1:], type_row[1:])
        if route_id.strip() and train_type.strip()
    }
    frame = pd.read_parquet(gtfs_schedule_file)
    required_columns = {"route_id", "service_type"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"GTFS schedule {gtfs_schedule_file!r} is missing columns: "
            f"{sorted(missing_columns)}"
        )
    service_types_by_route = {}
    for route_id, service_type in zip(frame["route_id"], frame["service_type"]):
        if pd.isna(route_id) or pd.isna(service_type):
            raise ValueError(
                f"GTFS schedule {gtfs_schedule_file!r} contains a missing "
                "route ID or service type"
            )
        route_id = str(route_id).strip()
        service_type = " ".join(
            str(service_type).strip().casefold().split()
        )
        if not route_id or not service_type:
            raise ValueError(
                f"GTFS schedule {gtfs_schedule_file!r} contains an empty "
                "route ID or service type"
            )
        service_types_by_route.setdefault(route_id, set()).add(service_type)

    for route_id, service_types in service_types_by_route.items():
        if len(service_types) != 1:
            raise ValueError(
                f"GTFS schedule {gtfs_schedule_file!r} has conflicting "
                f"service types for route {route_id!r}: "
                f"{', '.join(sorted(service_types))}"
            )
        service_type = next(iter(service_types))
        if service_type.startswith(("sprinter", "re", "rs")) or (
            route_id.casefold().startswith(("re", "rs"))
        ):
            train_types[route_id] = "sprinter"
        elif service_type.startswith("intercity") or (
            service_type.startswith("ic")
            and not service_type.startswith("ice")
        ):
            train_types[route_id] = "intercity"
        elif service_type.startswith("ice"):
            train_types[route_id] = "ice"
        elif service_type.startswith("nightjet"):
            train_types[route_id] = "nightjet"
    return train_types


def train_type_for_route(train_id: str, train_types: dict[str, str]) -> str:
    """Apply the optimizer's freight and Maglev train-ID conventions."""
    route_id = str(train_id).strip()
    prefix = route_id[:1].casefold()
    if prefix == "f":
        return "freight"
    if prefix == "m":
        return "maglev"
    return train_types.get(route_id, "unknown")


def _label_key(value: object) -> str:
    if value is None:
        return ""
    normalized = " ".join(str(value).split())
    if normalized.casefold() in {"", "none", "nan", "<na>"}:
        return ""
    return normalized.casefold()


def _seconds_from_time(value: object) -> float:
    parts = str(value).strip().split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(f"Invalid event time {value!r}")
    try:
        numbers = [int(part) for part in parts]
    except ValueError as error:
        raise ValueError(f"Invalid event time {value!r}") from error
    hours, minutes = numbers[:2]
    seconds = numbers[2] if len(numbers) == 3 else 0
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f"Invalid event time {value!r}")
    return float(hours * 3600 + minutes * 60 + seconds)


def _optional_seconds(value: object) -> float | None:
    if value is None:
        return None
    if str(value).strip().casefold() in {"", "none", "nan", "<na>"}:
        return None
    return _seconds_from_time(value)


def _node_key(value: object) -> str:
    node_id = str(value).strip()
    if node_id.casefold().startswith("node "):
        node_id = node_id[5:].strip()
    try:
        numeric_id = float(node_id)
        if numeric_id.is_integer():
            return str(int(numeric_id))
    except ValueError:
        pass
    return node_id


def compute_platform_utilization(
    station: str,
    platform: str,
    train_intervals: list[dict],
    observation_start_seconds: float,
    observation_end_seconds: float,
) -> dict:
    """Return unioned utilization for braking reservations and platform use.

    Each interval contains arrival_time_seconds, departure_time_seconds,
    braking_time_seconds, and train_id. The reserved interval begins when
    braking starts and ends when the train leaves the platform.
    """
    observation_start_seconds = float(observation_start_seconds)
    observation_end_seconds = float(observation_end_seconds)
    if observation_end_seconds <= observation_start_seconds:
        raise ValueError("Platform utilization needs a positive time window")

    intervals = []
    train_ids = set()
    for interval in train_intervals:
        arrival = float(interval["arrival_time_seconds"])
        departure = float(interval["departure_time_seconds"])
        braking = float(interval["braking_time_seconds"])
        if braking < 0:
            raise ValueError(
                f"Negative braking time for train {interval['train_id']!r}"
            )
        if departure < arrival:
            departure += 24 * 60 * 60
        start = max(
            observation_start_seconds,
            arrival - braking,
        )
        end = min(observation_end_seconds, departure)
        if end <= start:
            continue
        intervals.append((start, end))
        train_ids.add(str(interval["train_id"]))

    intervals.sort()
    reserved_seconds = 0.0
    if intervals:
        merged_start, merged_end = intervals[0]
        for start, end in intervals[1:]:
            if start <= merged_end:
                merged_end = max(merged_end, end)
                continue
            reserved_seconds += merged_end - merged_start
            merged_start, merged_end = start, end
        reserved_seconds += merged_end - merged_start

    observation_seconds = (
        observation_end_seconds - observation_start_seconds
    )
    return {
        "station": station,
        "platform": platform,
        "reserved_seconds": reserved_seconds,
        "utilization_percent": (
            100 * reserved_seconds / observation_seconds
        ),
        "train_count": len(train_ids),
        "reservation_count": len(intervals),
        "observation_seconds": observation_seconds,
    }


def _platform_catalog(network_graph) -> dict[tuple[str, str], tuple[str, str]]:
    platforms = {}
    for _, _, attributes in network_graph.edges(data=True):
        station = attributes.get("station")
        platform = attributes.get("platform_number")
        station_key = _label_key(station)
        platform_key = _label_key(platform)
        if not station_key or not platform_key or platform_key == "none":
            continue
        platforms.setdefault(
            (station_key, platform_key),
            (str(station).strip(), str(platform).strip()),
        )
    if not platforms:
        raise ValueError(
            "Network graph contains no station-assigned platform edges"
        )
    return platforms


def _braking_times_by_route(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    if "Node" not in frame.columns:
        raise ValueError("Braking-time data is missing the Node column")
    route_columns = [
        column for column in frame.columns if str(column).startswith("Route ")
    ]
    if not route_columns:
        raise ValueError("Braking-time data contains no route columns")
    result = {}
    for _, row in frame.iterrows():
        node_id = _node_key(row["Node"])
        if not node_id:
            raise ValueError(f"Invalid braking-time node label {row['Node']!r}")
        for column in route_columns:
            value = row[column]
            if pd.isna(value):
                continue
            result.setdefault(str(column)[6:].strip(), {})[node_id] = float(
                value
            )
    return result


def _platform_group(value: object) -> str:
    platform = _label_key(value)
    if len(platform) > 1 and platform[-1].isalpha():
        return platform[:-1]
    return platform


def _route_stop_platform_key(
    route_graph,
    station: str,
    platform: str,
    stopping_node_id,
    catalog: dict[tuple[str, str], tuple[str, str]],
) -> tuple[str, str] | None:
    station_key = _label_key(station)
    platform_key = _label_key(platform)
    requested_group = _platform_group(platform)
    stop_node_key = _node_key(stopping_node_id)
    exact_key = (station_key, platform_key)
    route_platforms = set()
    for first, second, attributes in route_graph.edges(data=True):
        actual_station = _label_key(attributes.get("station"))
        actual_platform = attributes.get("platform_number")
        if (
            actual_station != station_key
            or _platform_group(actual_platform) != requested_group
        ):
            continue
        endpoint_ids = {
            _node_key(route_graph.nodes[node].get("node_id", node))
            for node in (first, second)
        }
        candidate = (station_key, _label_key(actual_platform))
        if stop_node_key in endpoint_ids and candidate in catalog:
            route_platforms.add(candidate)
    if exact_key in route_platforms:
        return exact_key
    if len(route_platforms) == 1:
        return next(iter(route_platforms))
    if len(route_platforms) > 1:
        raise ValueError(
            f"Route graph for train "
            f"{route_graph.graph.get('train_id')!r} has multiple "
            f"platform tracks matching stop at {station!r}, "
            f"platform {platform!r}"
        )

    return exact_key if exact_key in catalog else None


def _event_times_by_location(
    event_frame: pd.DataFrame,
) -> tuple[dict, list[float]]:
    required = {
        "train", "route_id", "event_id", "event_type", "location_id", "time",
    }
    missing = required - set(event_frame.columns)
    if missing:
        raise ValueError(
            f"Event-times data is missing columns: {sorted(missing)}"
        )
    grouped = {}
    all_times = []
    for row in event_frame.to_dict("records"):
        train = str(row["train"]).strip()
        route_id = str(row["route_id"]).strip()
        event_type = str(row["event_type"]).strip().casefold()
        node_id = _node_key(row["location_id"])
        event_time = _seconds_from_time(row["time"])
        grouped.setdefault((train, route_id, node_id), {}).setdefault(
            event_type,
            [],
        ).append(event_time)
        all_times.append(event_time)
    return grouped, all_times


def compute_all_platform_utilization(
    event_frame: pd.DataFrame,
    braking_frame: pd.DataFrame,
    route_graphs: dict,
    network_graph,
) -> pd.DataFrame:
    """Compute utilization for stops and all traversed platform track edges."""
    catalog = _platform_catalog(network_graph)
    events_by_location, all_event_times = _event_times_by_location(event_frame)
    if not all_event_times:
        raise ValueError("Event-times data contains no events")

    graphs_by_train = {}
    for graph_key, graph in route_graphs.items():
        train_id = str(graph.graph.get("train_id") or graph_key).strip()
        if train_id in graphs_by_train:
            raise ValueError(
                f"Duplicate route graphs for train {train_id!r}"
            )
        graphs_by_train[train_id] = graph

    event_train_ids = {
        str(value).strip() for value in event_frame["train"].dropna()
    }
    missing_graphs = sorted(event_train_ids - set(graphs_by_train))
    if missing_graphs:
        if event_train_ids and event_train_ids <= LEGACY_ROUTE_IDS:
            raise ValueError(
                "Event-times data contains only legacy train IDs 1-22, "
                "which are excluded from the current route graphs. The "
                "event-times file is stale; rerun Train_Optimization.py "
                "successfully to regenerate it before computing platform "
                "utilization."
            )
        raise ValueError(
            "Event-times data has no matching route graph for train(s): "
            + ", ".join(missing_graphs[:12])
        )

    braking_by_route = _braking_times_by_route(braking_frame)
    reservations = {key: [] for key in catalog}
    reservation_starts = []
    reservation_ends = []

    def time_for(train_id, route_id, node_id, event_types):
        location_events = events_by_location.get(
            (train_id, route_id, _node_key(node_id)),
            {},
        )
        for event_type in event_types:
            matches = location_events.get(event_type, ())
            if matches:
                return min(matches)
        return None

    def braking_time(route_id, node_id):
        route_values = braking_by_route.get(route_id)
        node_key = _node_key(node_id)
        if route_values is None or node_key not in route_values:
            raise ValueError(
                f"No braking time for route {route_id!r}, node {node_id!r}"
            )
        return route_values[node_key]

    for train_id in sorted(event_train_ids):
        graph = graphs_by_train[train_id]
        route_ids = sorted({
            str(value).strip()
            for value in event_frame.loc[
                event_frame["train"].map(str).str.strip() == train_id,
                "route_id",
            ].dropna()
        })
        if len(route_ids) != 1:
            raise ValueError(
                f"Train {train_id!r} has {len(route_ids)} route IDs in "
                "event-times data"
            )
        route_id = route_ids[0]
        stops = list(graph.graph.get("station_stops", ()))
        stopping_node_ids = list(graph.graph.get("stopping_node_ids", ()))
        if len(stops) != len(stopping_node_ids):
            raise ValueError(
                f"Route graph for train {train_id!r} has misaligned "
                "station stops and stopping-node IDs"
            )

        for stop, node_id in zip(stops, stopping_node_ids):
            station_value = stop.get("station")
            platform_value = stop.get("platform")
            station = str(station_value).strip() if station_value else ""
            platform = str(platform_value).strip() if platform_value else ""
            if not station or not platform:
                continue
            key = _route_stop_platform_key(
                graph,
                station,
                platform,
                node_id,
                catalog,
            )
            if key is None:
                raise ValueError(
                    f"Route graph train {train_id!r} assigns platform "
                    f"{platform!r} at {station!r}, but the network graph "
                    "has no matching platform edge"
                )

            arrival = time_for(
                train_id,
                route_id,
                node_id,
                ("arrive", "arrival"),
            )
            departure = time_for(
                train_id,
                route_id,
                node_id,
                ("depart", "departure"),
            )
            if arrival is None:
                arrival = _optional_seconds(stop.get("arrival_time"))
            if departure is None:
                departure = _optional_seconds(stop.get("departure_time"))
            route_node_time = time_for(
                train_id,
                route_id,
                node_id,
                ("pass_through", "route_node", "run_through"),
            )
            arrival = arrival if arrival is not None else route_node_time
            departure = departure if departure is not None else route_node_time
            if arrival is None or departure is None:
                raise ValueError(
                    f"Stop times are missing for train {train_id!r} at "
                    f"{station!r}, platform {platform!r}"
                )

            braking = braking_time(route_id, node_id)
            reservations[key].append({
                "train_id": train_id,
                "arrival_time_seconds": arrival,
                "departure_time_seconds": departure,
                "braking_time_seconds": braking,
            })
            reservation_starts.append(arrival - braking)
            reservation_ends.append(
                departure + (24 * 60 * 60 if departure < arrival else 0)
            )

        route_node_ids = list(graph.graph.get("route_node_ids", ()))
        assigned_edges = list(graph.graph.get("assigned_edges", ()))
        if len(assigned_edges) + 1 != len(route_node_ids):
            raise ValueError(
                f"Route graph for train {train_id!r} has misaligned "
                "assigned edges and route-node IDs"
            )
        edges_by_id = {
            str(attributes.get("edge_id")): attributes
            for _, _, attributes in graph.edges(data=True)
        }
        for index, edge_id in enumerate(assigned_edges):
            edge = edges_by_id.get(str(edge_id))
            if edge is None:
                raise ValueError(
                    f"Route graph for train {train_id!r} has no edge "
                    f"{edge_id!r}"
                )
            station_value = edge.get("station")
            platform_value = edge.get("platform_number")
            station = str(station_value).strip() if station_value else ""
            platform = str(platform_value).strip() if platform_value else ""
            key = (_label_key(station), _label_key(platform))
            if not key[0] or not key[1]:
                continue
            if key not in catalog:
                raise ValueError(
                    f"Route graph train {train_id!r} uses platform "
                    f"{platform!r} at {station!r}, but the network graph "
                    "has no matching platform edge"
                )
            origin_node = route_node_ids[index]
            destination_node = route_node_ids[index + 1]
            arrival = time_for(
                train_id,
                route_id,
                origin_node,
                (
                    "depart",
                    "departure",
                    "pass_through",
                    "run_through",
                    "route_node",
                ),
            )
            departure = time_for(
                train_id,
                route_id,
                destination_node,
                (
                    "arrive",
                    "arrival",
                    "pass_through",
                    "run_through",
                    "route_node",
                ),
            )
            if arrival is None or departure is None:
                raise ValueError(
                    f"Event times are missing for platform edge "
                    f"{edge_id!r} on train {train_id!r}"
                )
            braking = braking_time(route_id, origin_node)
            reservations[key].append({
                "train_id": train_id,
                "arrival_time_seconds": arrival,
                "departure_time_seconds": departure,
                "braking_time_seconds": braking,
            })
            reservation_starts.append(arrival - braking)
            reservation_ends.append(
                departure + (24 * 60 * 60 if departure < arrival else 0)
            )

    observation_start = min(all_event_times + reservation_starts)
    observation_end = max(all_event_times + reservation_ends)
    if observation_end <= observation_start:
        raise ValueError("Platform utilization has no positive observation window")

    rows = []
    for key, (station, platform) in sorted(catalog.items()):
        rows.append(compute_platform_utilization(
            station,
            platform,
            reservations[key],
            observation_start,
            observation_end,
        ))
    return pd.DataFrame(rows)


def write_platform_utilization(
    event_times_file: Path,
    braking_times_file: Path,
    route_graph_file: Path,
    network_graph_file: Path,
    output_file: Path,
) -> Path:
    """Compute all station-platform utilization rows and write Parquet."""
    with Path(route_graph_file).open("rb") as handle:
        route_graphs = pickle.load(handle)
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)
    results = compute_all_platform_utilization(
        pd.read_parquet(event_times_file),
        pd.read_parquet(braking_times_file),
        route_graphs,
        network_graph,
    )
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    ensure_parent_directory(output_file)
    results.to_parquet(output_file, index=False)
    return output_file


def resolve_route_graph_file(
    routes: list[TrainRoute],
    route_graph_file: Path | None = None,
    route_graph_directory: Path | None = None,
) -> Path:
    """Find the route graph matching the event routes and node locations."""
    if route_graph_file is not None:
        route_graph_file = Path(route_graph_file)
        if not route_graph_file.is_file():
            raise FileNotFoundError(route_graph_file)
        return route_graph_file

    route_graph_directory = (
        DEFAULT_ROUTE_GRAPHS.parent
        if route_graph_directory is None
        else Path(route_graph_directory)
    )
    graph_pattern = f"{DEFAULT_ROUTE_GRAPHS.stem}*.pkl"
    graph_files = sorted(
        path
        for path in route_graph_directory.glob(graph_pattern)
        if path.is_file()
    )
    if not graph_files:
        raise FileNotFoundError(
            "No case-study route graphs were found in "
            f"{route_graph_directory}; run Route_Construction_Timetable.py "
            "or pass --route-graphs."
        )

    event_locations: dict[str, set[str]] = {}
    for route in routes:
        event_locations.setdefault(route.train_id, set()).update(
            str(event.location_id).strip() for event in route.events
        )
    event_route_ids = set(event_locations)
    candidate_scores = []
    for graph_file in graph_files:
        with graph_file.open("rb") as handle:
            route_graphs = pickle.load(handle)
        if not isinstance(route_graphs, dict):
            raise ValueError(
                f"Route graph file {graph_file} must contain a dictionary"
            )
        graphs_by_route = {
            str(route_id).strip(): graph
            for route_id, graph in route_graphs.items()
        }
        graph_route_ids = set(graphs_by_route)
        missing_routes = event_route_ids - graph_route_ids
        mismatched_locations = sum(
            len(locations ^ {
                str(node_id)
                for node_id in graphs_by_route[route_id].graph.get(
                    "route_node_ids",
                    (),
                )
            })
            for route_id, locations in event_locations.items()
            if route_id in graphs_by_route
        )
        candidate_scores.append((
            len(missing_routes),
            mismatched_locations,
            len(graph_route_ids - event_route_ids),
            graph_file.name,
            graph_file,
            missing_routes,
        ))

    best_candidate = min(candidate_scores, key=lambda score: score[:4])
    if best_candidate[0]:
        missing_routes = sorted(best_candidate[5])
        raise ValueError(
            "No route graph contains all routes from the event-times file; "
            f"the closest candidate is {best_candidate[4]} and is missing "
            f"{missing_routes[:10]}."
        )
    if best_candidate[1]:
        with best_candidate[4].open("rb") as handle:
            route_graphs = pickle.load(handle)
        graphs_by_route = {
            str(route_id).strip(): graph
            for route_id, graph in route_graphs.items()
        }
        missing_event_nodes = []
        unmatched_event_nodes = []
        for route_id, locations in event_locations.items():
            graph = graphs_by_route[route_id]
            graph_locations = {
                str(node_id)
                for node_id in graph.graph.get("route_node_ids", ())
            }
            missing_event_nodes.extend(
                (route_id, node_id)
                for node_id in sorted(graph_locations - locations)
            )
            unmatched_event_nodes.extend(
                (route_id, node_id)
                for node_id in sorted(locations - graph_locations)
            )
        mismatch_examples = [
            f"missing event for train {route_id!r}, node {node_id!r}"
            for route_id, node_id in missing_event_nodes[:10]
        ]
        mismatch_examples.extend(
            f"event references absent node for train {route_id!r}, "
            f"node {node_id!r}"
            for route_id, node_id in unmatched_event_nodes[
                :max(0, 10 - len(mismatch_examples))
            ]
        )
        examples = "; ".join(mismatch_examples)
        raise ValueError(
            "The latest event-times file does not cover every node in the "
            f"best-matching route graph {best_candidate[4]}; "
            f"{best_candidate[1]} location mismatch(es), including "
            f"{examples or 'unresolved node differences'}. The event-times file is stale or belongs to a "
            "different route-graph version; rerun Train_Optimization.py."
        )
    return best_candidate[4]


def resolve_braking_times_file(
    route_graph_file: Path,
    braking_times_file: Path | None = None,
) -> Path:
    """Resolve braking-time data produced for the selected route graph."""
    if braking_times_file is not None:
        return Path(braking_times_file)

    graph_stem = Path(route_graph_file).stem
    route_graph_prefix = DEFAULT_ROUTE_GRAPHS.stem
    suffix = (
        graph_stem[len(route_graph_prefix):]
        if graph_stem.startswith(route_graph_prefix)
        else ""
    )
    case_braking_times = (
        INTERNAL_RUNNING_TIME_DIR
        / f"braking_times_by_node{suffix}.parquet"
    )
    if case_braking_times.is_file():
        return case_braking_times
    if DEFAULT_BRAKING_TIMES.is_file():
        return DEFAULT_BRAKING_TIMES
    raise FileNotFoundError(
        f"No braking-time data found for route graph {route_graph_file}; "
        f"expected {case_braking_times} or pass --braking-times."
    )


def load_station_positions(
    route_graph_file: Path,
    station_order: tuple[str, ...] = STATION_ORDER,
) -> dict[str, float]:
    """Return corridor station positions measured along the route network."""
    with route_graph_file.open("rb") as handle:
        route_graphs = pickle.load(handle)
    positions: dict[str, list[float]] = {
        station: [] for station in station_order
    }
    for graph in route_graphs.values():
        route_node_ids = graph.graph.get("route_node_ids", ())
        assigned_edges = graph.graph.get("assigned_edges", ())
        cumulative = [0.0]
        for edge_id in assigned_edges:
            lengths = [
                attributes.get("length_m")
                for _, _, attributes in graph.edges(data=True)
                if str(attributes.get("edge_id")) == str(edge_id)
            ]
            if not lengths or lengths[0] is None:
                raise ValueError(
                    f"Route graph {graph.graph.get('train_id', '')!r} "
                    f"has no length for edge {edge_id!r}"
                )
            cumulative.append(cumulative[-1] + float(lengths[0]))
        for index, node_id in enumerate(route_node_ids):
            for node, attributes in graph.nodes(data=True):
                if attributes.get("node_id", node) != node_id:
                    continue
                station = attributes.get("station")
                if station in positions:
                    positions[station].append(cumulative[index])

    missing = [station for station, values in positions.items() if not values]
    if missing:
        raise ValueError(
            f"Route network contains no positions for stations: {missing}"
        )
    baseline = min(
        statistics.median(values) for values in positions.values()
    )
    return {
        station: statistics.median(values) - baseline
        for station, values in positions.items()
    }


def _speed_colour(speed_kmh: float) -> str:
    """Return a map colour for an average segment speed."""
    if speed_kmh < 40:
        return "#2166ac"
    if speed_kmh < 70:
        return "#67a9cf"
    if speed_kmh < 100:
        return "#fddbc7"
    return "#b2182b"


def create_average_speed_map(
    routes: list[TrainRoute],
    route_graph_file: Path,
    output_file: Path,
    train_type: str,
    route_graphs: dict | None = None,
) -> bool:
    """Create an HTML speed map for one train class."""
    if route_graphs is None:
        with route_graph_file.open("rb") as handle:
            route_graphs = pickle.load(handle)

    included_events = {"run_through", "arrive", "arrival", "depart", "departure"}
    segment_samples: dict[str, list[float]] = {}
    segment_geometries: dict[str, dict] = {}
    all_coordinates: list[tuple[float, float]] = []

    for route in routes:
        if route.train_type != train_type:
            continue
        route_id = str(route.train_id).strip()
        graph = route_graphs.get(route_id)
        if graph is None:
            try:
                graph = route_graphs.get(int(route_id))
            except ValueError:
                graph = None
        if graph is None:
            continue
        route_node_ids = list(graph.graph.get("route_node_ids", ()))
        assigned_edges = list(graph.graph.get("assigned_edges", ()))
        edges_by_id = {
            str(attributes.get("edge_id")): (first, second, attributes)
            for first, second, attributes in graph.edges(data=True)
        }
        events_by_node: dict[str, list[StopEvent]] = {}
        for event in route.events:
            events_by_node.setdefault(event.location_id, []).append(event)

        def event_time(node_id: int, destination: bool) -> float | None:
            events = events_by_node.get(str(node_id), [])
            preferred = (
                {"arrive", "arrival", "run_through"}
                if destination
                else {"depart", "departure", "run_through"}
            )
            candidates = [
                event.time for event in events if event.event in preferred
            ]
            if not candidates:
                candidates = [
                    event.time for event in events
                    if event.event in included_events or event.event == "route_node"
                ]
            return (
                    (candidates[0] - datetime(1900, 1, 1)).total_seconds()
                if candidates
                else None
            )

        for index, edge_id in enumerate(assigned_edges):
            edge = edges_by_id.get(str(edge_id))
            if edge is None or index + 1 >= len(route_node_ids):
                continue
            _, _, attributes = edge
            geometry = attributes.get("geometry", [])
            length_m = float(attributes.get("length_m", 0.0))
            if len(geometry) < 2 or length_m <= 0:
                continue
            key = str(edge_id)
            if key not in segment_geometries:
                coordinates = [
                    (float(point[0]), float(point[1])) for point in geometry
                ]
                segment_geometries[key] = {
                    "key": key,
                    "coordinates": coordinates,
                    "distance_m": length_m,
                }
                all_coordinates.extend(coordinates)
            origin_time = event_time(route_node_ids[index], False)
            destination_time = event_time(route_node_ids[index + 1], True)
            elapsed_seconds = (
                destination_time - origin_time
                if origin_time is not None and destination_time is not None
                else None
            )
            if elapsed_seconds is None or elapsed_seconds <= 0:
                continue
            speed_kmh = length_m / elapsed_seconds * 3.6
            segment_samples.setdefault(key, []).append(speed_kmh)

    if not segment_geometries:
        return False

    average_speeds = {
        key: statistics.mean(values)
        for key, values in segment_samples.items()
    }
    center_lon = statistics.mean(point[0] for point in all_coordinates)
    center_lat = statistics.mean(point[1] for point in all_coordinates)
    speed_map = folium.Map(location=[center_lat, center_lon], zoom_start=11)

    for key, segment in segment_geometries.items():
        average_speed = average_speeds.get(key)
        if average_speed is None:
            colour = "#808080"
            popup = (
                f"Network segment: {key}<br>"
                "Average speed: unavailable<br>"
                f"Segment distance: {segment['distance_m'] / 1000:.2f} km"
            )
        else:
            colour = _speed_colour(average_speed)
            popup = (
                f"Network segment: {key}<br>"
                f"Average speed: {average_speed:.1f} km/h<br>"
                f"Segment distance: {segment['distance_m'] / 1000:.2f} km<br>"
                f"Samples: {len(segment_samples[key])}"
            )
        folium.PolyLine(
            locations=[(latitude, longitude) for longitude, latitude in segment["coordinates"]],
            color=colour,
            weight=5,
            opacity=0.8,
            popup=folium.Popup(popup, max_width=300),
        ).add_to(speed_map)

    folium.LayerControl().add_to(speed_map)
    ensure_parent_directory(output_file)
    speed_map.save(output_file)
    return True


def create_train_node_times_map(
    routes: list[TrainRoute],
    route_graphs: dict,
    output_file: Path,
) -> Path:
    """Map each visited infrastructure node with its time-ordered train events."""
    coordinates_by_node: dict[str, list[tuple[float, float]]] = {}
    stations_by_node = {}
    track_geometries = {}
    for graph_key, graph in route_graphs.items():
        for node, attributes in graph.nodes(data=True):
            node_id = _node_key(attributes.get("node_id", node))
            longitude = attributes.get(
                "longitude",
                attributes.get("lon"),
            )
            latitude = attributes.get(
                "latitude",
                attributes.get("lat"),
            )
            if longitude is None or latitude is None:
                if not (
                    isinstance(node, (tuple, list))
                    and len(node) >= 2
                ):
                    continue
                longitude, latitude = node[0], node[1]
            try:
                coordinate = (float(longitude), float(latitude))
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in coordinate):
                continue
            coordinates_by_node.setdefault(node_id, []).append(coordinate)
            station = attributes.get("station")
            if _label_key(station):
                stations_by_node.setdefault(node_id, str(station).strip())

        for _, _, attributes in graph.edges(data=True):
            edge_id = attributes.get("edge_id")
            geometry = attributes.get("geometry")
            if edge_id is None or not geometry or len(geometry) < 2:
                continue
            track_geometries.setdefault(
                str(edge_id),
                [(float(point[0]), float(point[1])) for point in geometry],
            )

    coordinates = {
        node_id: (
            statistics.median(point[0] for point in points),
            statistics.median(point[1] for point in points),
        )
        for node_id, points in coordinates_by_node.items()
    }
    events_by_node: dict[str, list[tuple[datetime, str, str]]] = {}
    missing_node_ids = set()
    for route in routes:
        for event in route.events:
            node_id = _node_key(event.location_id)
            if node_id not in coordinates:
                missing_node_ids.add(node_id)
                continue
            events_by_node.setdefault(node_id, []).append(
                (event.time, str(route.train_id), event.event)
            )
    if missing_node_ids:
        preview = ", ".join(sorted(missing_node_ids)[:10])
        raise ValueError(
            "No geographic route-graph node coordinate for scheduled "
            f"location ID(s): {preview}"
        )
    if not events_by_node:
        raise ValueError("No scheduled events match route-graph nodes")

    center_longitude = statistics.mean(
        coordinates[node_id][0] for node_id in events_by_node
    )
    center_latitude = statistics.mean(
        coordinates[node_id][1] for node_id in events_by_node
    )
    node_map = folium.Map(
        location=[center_latitude, center_longitude],
        zoom_start=7,
    )
    track_layer = folium.FeatureGroup(name="Track infrastructure")
    for geometry in track_geometries.values():
        folium.PolyLine(
            locations=[(latitude, longitude) for longitude, latitude in geometry],
            color="#707070",
            weight=2,
            opacity=0.55,
        ).add_to(track_layer)
    track_layer.add_to(node_map)

    event_layer = folium.FeatureGroup(name="Train events by node").add_to(
        node_map
    )

    def display_time(event_time):
        elapsed_seconds = int(
            (event_time - datetime(1900, 1, 1)).total_seconds()
        )
        hours, remainder = divmod(elapsed_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    for node_id, node_events in events_by_node.items():
        ordered_events = sorted(
            node_events,
            key=lambda item: (item[0], item[1], item[2]),
        )
        station = stations_by_node.get(node_id)
        station_label = (
            f"<br><b>Station:</b> {html.escape(station)}"
            if station
            else ""
        )

        event_rows = "".join(
            "<li>"
            f"{display_time(event_time)} - "
            f"{html.escape(train_id)} "
            f"({html.escape(event_type)})"
            "</li>"
            for event_time, train_id, event_type in ordered_events
        )
        popup = (
            '<div style="max-height:260px; overflow-y:auto;">'
            f"<b>Node {html.escape(node_id)}</b>{station_label}<br>"
            f"<b>Train events, earliest first ({len(ordered_events)}):</b>"
            f"<ol>{event_rows}</ol>"
            "</div>"
        )
        folium.Marker(
            location=(
                coordinates[node_id][1],
                coordinates[node_id][0],
            ),
            tooltip=folium.Tooltip(
                popup,
                sticky=True,
                parse_html=True,
                class_name="train-node-events-tooltip",
            ),
            popup=folium.Popup(
                popup,
                max_width=420,
                max_height=300,
                autoPan=False,
            ),
            icon=folium.Icon(color="blue", icon="info-sign"),
        ).add_to(event_layer)

    folium.LayerControl().add_to(node_map)
    output_file = Path(output_file)
    ensure_parent_directory(output_file)
    node_map.save(output_file)
    return output_file


def plot_string_diagram(
    routes: list[TrainRoute],
    station_positions: dict[str, float],
    station_order: tuple[str, ...] = STATION_ORDER,
    output_file: Path | None = None,
    show: bool = False,
    close: bool = True,
    schedule_label: str = "Final",
    station_stops_only: bool = False,
    direction_label: str | None = None,
    shown_route_ids: set[str] | None = None,
    node_positions: dict[str, float] | None = None,
    node_labels: dict[str, str] | None = None,
) -> None:
    """Plot and optionally save a filtered railway string diagram.

    Only station events at stations in ``STATION_ORDER`` are retained.
    Stations are evenly spaced in ``station_order`` to keep labels legible.
    When ``station_stops_only`` is enabled, only arrivals and departures are
    included.
    """
    title_station_order = station_order
    if node_positions is not None:
        normalized_node_positions = {
            _node_key(node_id): float(position)
            for node_id, position in node_positions.items()
        }
        node_labels = {} if node_labels is None else {
            _node_key(node_id): str(label)
            for node_id, label in node_labels.items()
        }
        node_order = sorted(
            normalized_node_positions,
            key=lambda node_id: (
                normalized_node_positions[node_id],
                node_id,
            ),
        )
        display_labels = {
            node_id: node_labels.get(node_id, f"Node {node_id}")
            for node_id in node_order
        }
        station_order = tuple(display_labels[node_id] for node_id in node_order)
        station_positions = {
            display_labels[node_id]: float(len(node_order) - index)
            for index, node_id in enumerate(node_order)
        }
        filtered_routes = [
            TrainRoute(
                train_id=route.train_id,
                events=tuple(
                    StopEvent(
                        event=event.event,
                        station=display_labels[_node_key(event.location_id)],
                        time=event.time,
                        location_id=event.location_id,
                    )
                    for event in route.events
                    if (
                        _node_key(event.location_id) in normalized_node_positions
                        and event.event.casefold() in {
                            "arrive",
                            "arrival",
                            "depart",
                            "departure",
                            "run_through",
                            "route_node",
                        }
                    )
                ),
                train_type=route.train_type,
            )
            for route in routes
        ]
    else:
        ordered_station_positions = {
            station: station_positions[station] for station in station_order
        }
        station_positions = {
            station: float(len(ordered_station_positions) - index)
            for index, station in enumerate(ordered_station_positions)
        }
        included_events = {
            "run_through", "arrive", "arrival", "depart", "departure",
        }
        if station_stops_only:
            included_events = {"arrive", "arrival", "depart", "departure"}
        filtered_routes = [
            TrainRoute(
                train_id=route.train_id,
                events=tuple(
                    event
                    for event in route.events
                    if event.station in station_positions
                    and event.event in included_events
                ),
                train_type=route.train_type,
            )
            for route in routes
        ]
    title = (
        f"{title_station_order[0]} to {title_station_order[-1]} "
        f"({schedule_label} schedule)"
    )
    if node_positions is not None:
        title += " - all route nodes"
    if direction_label:
        title = f"{direction_label} | {title}"
    filtered_routes = [route for route in filtered_routes if route.events]
    if not filtered_routes:
        raise ValueError("No train events match the configured station order")
    if shown_route_ids is not None:
        shown_route_ids.update(
            str(route.train_id) for route in filtered_routes
        )

    figure_height = max(6.0, 0.45 * len(station_order) + 2.0)
    figure, axis = plt.subplots(figsize=(14, figure_height))
    legend_labels = set()
    for route in filtered_routes:
        x_values = [event.time for event in route.events]
        y_values = [station_positions[event.station] for event in route.events]
        train_type = TRAIN_TYPE_ALIASES.get(
            route.train_type.strip().casefold(),
            route.train_type.strip().casefold(),
        )
        colour = TRAIN_TYPE_COLOURS.get(train_type, "black")
        train_type_label = TRAIN_TYPE_LABELS.get(
            train_type,
            train_type.title(),
        )
        legend_label = f"{route.train_id} ({train_type_label})"
        if legend_label in legend_labels:
            legend_label = "_nolegend_"
        else:
            legend_labels.add(legend_label)
        axis.plot(
            x_values,
            y_values,
            color=colour,
            linewidth=1.8,
            label=legend_label,
        )
        for marker, event_types in (
            ("o", {"arrive", "arrival", "depart", "departure"}),
            ("x", {"run_through"}),
            ("^", {"route_node"}),
        ):
            marked_events = [
                event
                for event in route.events
                if event.event.casefold() in event_types
            ]
            if marked_events:
                axis.scatter(
                    [event.time for event in marked_events],
                    [station_positions[event.station] for event in marked_events],
                    color=colour,
                    marker=marker,
                    s=28 if marker == "o" else 34,
                    linewidths=1.2,
                )

    axis.set_yticks(list(station_positions.values()))
    axis.set_yticklabels(list(station_positions.keys()))
    axis.invert_yaxis()
    axis.set_ylabel(
        "Station and infrastructure node"
        if node_positions is not None
        else "Station"
    )
    axis.set_xlabel("Time")
    axis.set_title(title)
    axis.tick_params(axis="both", labelsize=8)
    axis.xaxis.set_major_locator(
        mdates.MinuteLocator(byminute=range(0, 60, 5))
    )
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axis.grid(axis="both", linestyle=":", linewidth=0.7, alpha=0.7)
    legend_handles, legend_labels = axis.get_legend_handles_labels()
    legend_columns = min(
        6,
        max(1, math.ceil(len(legend_labels) / 12)),
    )
    legend_rows = math.ceil(len(legend_labels) / legend_columns)
    legend_bottom = min(0.45, 0.04 + 0.018 * legend_rows)
    figure.legend(
        legend_handles,
        legend_labels,
        title="Train",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=legend_columns,
        fontsize=7,
        title_fontsize=8,
        labelspacing=0.3,
        columnspacing=1.0,
        handlelength=1.4,
    )
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, legend_bottom, 1, 1))

    if output_file is not None:
        ensure_parent_directory(output_file)
        figure.savefig(output_file, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    if close:
        plt.close(figure)


def write_routes_not_shown_report(
    output_file: Path,
    schedules: tuple[tuple[str, list[TrainRoute], set[str]], ...],
) -> Path:
    """Write route IDs absent from every string diagram for each schedule."""
    lines = ["Routes not shown on any string diagram"]
    for schedule_label, routes, shown_route_ids in schedules:
        route_ids = {str(route.train_id) for route in routes}
        missing_route_ids = sorted(route_ids - shown_route_ids)
        lines.append(
            f"{schedule_label} schedule ({len(missing_route_ids)} routes):"
        )
        lines.extend(f"  {route_id}" for route_id in missing_route_ids)
        if not missing_route_ids:
            lines.append("  none")
    ensure_parent_directory(output_file)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_file


def _route_path_data(route_graph) -> dict:
    route_node_ids = list(route_graph.graph.get("route_node_ids", ()))
    assigned_edges = list(route_graph.graph.get("assigned_edges", ()))
    if len(route_node_ids) != len(assigned_edges) + 1:
        raise ValueError(
            f"Route graph {route_graph.graph.get('train_id')!r} has "
            "misaligned route nodes and assigned edges"
        )

    edge_lengths = {}
    for _, _, attributes in route_graph.edges(data=True):
        edge_id = attributes.get("edge_id")
        length = attributes.get("length_m")
        if edge_id is not None and length is not None:
            edge_lengths.setdefault(str(edge_id), float(length))

    cumulative_distances = [0.0]
    for edge_id in assigned_edges:
        length = edge_lengths.get(str(edge_id))
        if length is None:
            raise ValueError(
                f"Route graph {route_graph.graph.get('train_id')!r} has no "
                f"length for edge {edge_id!r}"
            )
        cumulative_distances.append(cumulative_distances[-1] + length)

    attributes_by_node_id = {}
    for node, attributes in route_graph.nodes(data=True):
        node_id = _node_key(attributes.get("node_id", node))
        attributes_by_node_id.setdefault(node_id, attributes)

    node_keys = [_node_key(node_id) for node_id in route_node_ids]
    node_stations = []
    station_records = []
    for index, node_id in enumerate(node_keys):
        station = attributes_by_node_id.get(node_id, {}).get("station")
        station_name = str(station).strip() if station is not None else ""
        node_stations.append(station_name)
        if not _label_key(station_name):
            continue
        if (
            station_records
            and _label_key(station_records[-1][0]) == _label_key(station_name)
        ):
            continue
        station_records.append((
            station_name,
            cumulative_distances[index],
            index,
            node_id,
        ))
    return {
        "node_ids": node_keys,
        "edge_ids": [str(edge_id) for edge_id in assigned_edges],
        "distances": cumulative_distances,
        "node_stations": node_stations,
        "stations": station_records,
    }


def _route_node_labels(route_paths: dict[str, dict]) -> dict[str, str]:
    """Label each infrastructure node, retaining station identity when known."""
    stations_by_node = {}
    for route_path in route_paths.values():
        for node_id, station in zip(
            route_path["node_ids"],
            route_path["node_stations"],
        ):
            if station and node_id not in stations_by_node:
                stations_by_node[node_id] = station
    labels = {}
    for route_path in route_paths.values():
        for node_id in route_path["node_ids"]:
            station = stations_by_node.get(node_id)
            labels[node_id] = (
                f"{station} [node {node_id}]"
                if station
                else f"Node {node_id}"
            )
    return labels


def _control_corridor_node_data(
    route_paths: dict[str, dict],
    anchor_train_ids: set[str],
    direction: str,
    control_station_key: str,
    corridor_station_keys: set[str],
) -> tuple[dict[str, float], dict[str, str]]:
    """Project corridor nodes to distance from control-station anchor routes."""
    node_distances: dict[str, list[float]] = {}
    node_stations = {}
    for train_id in anchor_train_ids:
        route_path = route_paths[train_id]
        station_records = route_path["stations"]
        if not station_records:
            continue
        if direction == "away_from_control":
            first_record = 0
            if _label_key(station_records[first_record][0]) != control_station_key:
                continue
            last_record = first_record
            for record_index in range(first_record + 1, len(station_records)):
                if _label_key(station_records[record_index][0]) not in corridor_station_keys:
                    break
                last_record = record_index
        else:
            last_record = len(station_records) - 1
            if _label_key(station_records[last_record][0]) != control_station_key:
                continue
            first_record = last_record
            for record_index in range(last_record - 1, -1, -1):
                if _label_key(station_records[record_index][0]) not in corridor_station_keys:
                    break
                first_record = record_index

        start_index = station_records[first_record][2]
        end_index = station_records[last_record][2]
        control_index = (
            start_index if direction == "away_from_control" else end_index
        )
        control_distance = route_path["distances"][control_index]
        for node_index in range(start_index, end_index + 1):
            node_id = route_path["node_ids"][node_index]
            distance = abs(
                route_path["distances"][node_index] - control_distance
            )
            node_distances.setdefault(node_id, []).append(distance)
            station = route_path["node_stations"][node_index]
            if station:
                node_stations.setdefault(node_id, station)

    positions = {
        node_id: statistics.median(distances)
        for node_id, distances in node_distances.items()
    }
    labels = {
        node_id: (
            f"{node_stations[node_id]} [node {node_id}]"
            if node_id in node_stations
            else f"Node {node_id}"
        )
        for node_id in positions
    }
    return positions, labels


def _with_nodes_output_path(output_file: Path) -> Path:
    output_file = Path(output_file)
    return output_file.with_name(
        f"{output_file.stem}_with_nodes{output_file.suffix}"
    )


def _corridor_reference_data(
    route_paths: dict[str, dict],
    origin: str,
    destination: str,
) -> tuple[dict[str, set[tuple[str, str]]], dict[str, float], dict[str, float]]:
    station_distances = {}
    station_names = {}
    node_distances = {}
    edge_orientations = {}
    edge_usage_orientations = {}
    reference_count = 0

    for path in route_paths.values():
        records = path["stations"]
        endpoint_pairs = [
            (first_index, second_index)
            for first_index, (first, _, _, _) in enumerate(records)
            for second_index, (second, _, _, _) in enumerate(records)
            if (
                _label_key(first) == _label_key(origin)
                and _label_key(second) == _label_key(destination)
                or _label_key(first) == _label_key(destination)
                and _label_key(second) == _label_key(origin)
            )
        ]
        if not endpoint_pairs:
            continue

        first_index, second_index = min(
            endpoint_pairs,
            key=lambda pair: abs(pair[1] - pair[0]),
        )
        first_record = records[first_index]
        second_record = records[second_index]
        origin_record = (
            first_record
            if _label_key(first_record[0]) == _label_key(origin)
            else second_record
        )
        destination_record = (
            second_record
            if origin_record is first_record
            else first_record
        )
        origin_node_index = origin_record[2]
        destination_node_index = destination_record[2]
        segment_start, segment_end = sorted(
            (origin_node_index, destination_node_index)
        )
        direction = 1 if origin_node_index < destination_node_index else -1
        origin_distance = origin_record[1]

        path_station_distances = {}
        for station, distance, node_index, _ in records:
            if segment_start <= node_index <= segment_end:
                station_key = _label_key(station)
                path_station_distances.setdefault(
                    station_key,
                    (station, direction * (distance - origin_distance)),
                )
        for station_key, (station, distance) in path_station_distances.items():
            station_names.setdefault(station_key, station)
            station_distances.setdefault(station_key, []).append(distance)

        for node_index in range(segment_start, segment_end + 1):
            node_id = path["node_ids"][node_index]
            distance = direction * (
                path["distances"][node_index] - origin_distance
            )
            node_distances.setdefault(node_id, []).append(distance)

        for edge_index in range(segment_start, segment_end):
            edge_id = path["edge_ids"][edge_index]
            start_node = path["node_ids"][edge_index]
            end_node = path["node_ids"][edge_index + 1]
            orientation = (
                (start_node, end_node)
                if direction > 0
                else (end_node, start_node)
            )
            edge_orientations.setdefault(edge_id, set()).add(orientation)
            edge_usage_orientations.setdefault(edge_id, set()).add(
                (start_node, end_node)
            )
        reference_count += 1

    if not reference_count or not edge_orientations:
        raise ValueError(
            f"No route graph connects corridor endpoints "
            f"{origin!r} and {destination!r}"
        )

    for edge_id, orientations in edge_usage_orientations.items():
        if len(orientations) > 1:
            edge_orientations[edge_id].clear()

    station_positions = {
        station_names[station_key]: statistics.median(distances)
        for station_key, distances in station_distances.items()
    }
    node_positions = {
        node_id: statistics.median(distances)
        for node_id, distances in node_distances.items()
    }
    return edge_orientations, node_positions, station_positions


def _corridor_edge_runs(
    route_path: dict,
    edge_orientations: dict[str, set[tuple[str, str]]],
    node_positions: dict[str, float],
) -> list[tuple[int, int, str]]:
    runs = []
    current_run = None
    for edge_index, edge_id in enumerate(route_path["edge_ids"]):
        edge_options = edge_orientations.get(edge_id)
        direction = None
        if edge_options:
            start_node = route_path["node_ids"][edge_index]
            end_node = route_path["node_ids"][edge_index + 1]
            actual_orientation = (start_node, end_node)
            matches = set()
            for corridor_start, corridor_end in edge_options:
                if actual_orientation == (corridor_start, corridor_end):
                    matches.add("origin_to_destination")
                elif actual_orientation == (corridor_end, corridor_start):
                    matches.add("destination_to_origin")
            if len(matches) == 1:
                direction = next(iter(matches))
            elif not matches and (
                start_node in node_positions and end_node in node_positions
            ):
                distance_delta = (
                    node_positions[end_node] - node_positions[start_node]
                )
                if distance_delta > 1e-6:
                    direction = "origin_to_destination"
                elif distance_delta < -1e-6:
                    direction = "destination_to_origin"

        if direction is None:
            if current_run is not None:
                runs.append(current_run)
                current_run = None
            continue
        if current_run is not None and current_run[2] == direction:
            current_run = (current_run[0], edge_index, direction)
        else:
            if current_run is not None:
                runs.append(current_run)
            current_run = (edge_index, edge_index, direction)

    if current_run is not None:
        runs.append(current_run)
    return runs


def _corridor_run_node_ids(
    route_path: dict,
    edge_start: int,
    edge_end: int,
    node_positions: dict[str, float],
) -> set[str]:
    """Include route nodes sharing the corridor run's endpoint positions."""
    node_ids = set(route_path["node_ids"][edge_start:edge_end + 2])
    start_position = node_positions.get(
        route_path["node_ids"][edge_start]
    )
    end_position = node_positions.get(
        route_path["node_ids"][edge_end + 1]
    )
    if start_position is None or end_position is None:
        return node_ids

    boundary_positions = (start_position, end_position)
    for node_id in route_path["node_ids"]:
        position = node_positions.get(node_id)
        if (
            position is not None
            and any(
                abs(position - boundary_position) <= 1e-6
                for boundary_position in boundary_positions
            )
        ):
            node_ids.add(node_id)
    return node_ids


def _station_slug(station: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", station.casefold()).strip("_")


def _route_corridor_edge_orientations(
    route_path: dict,
    corridor_station_keys: set[str],
    control_station_key: str,
    direction: str,
) -> dict[str, set[tuple[str, str]]]:
    stations = route_path["stations"]
    if not stations:
        return {}
    if direction == "away_from_control":
        if _label_key(stations[0][0]) != control_station_key:
            return {}
        first_record = 0
        last_record = first_record
        for record_index in range(first_record + 1, len(stations)):
            if _label_key(stations[record_index][0]) not in corridor_station_keys:
                break
            last_record = record_index
    elif direction == "toward_control":
        last_record = len(stations) - 1
        if _label_key(stations[last_record][0]) != control_station_key:
            return {}
        first_record = last_record
        for record_index in range(last_record - 1, -1, -1):
            if _label_key(stations[record_index][0]) not in corridor_station_keys:
                break
            first_record = record_index
    else:
        raise ValueError(f"Unknown control-station direction {direction!r}")

    start_index = stations[first_record][2]
    end_index = stations[last_record][2]
    edge_orientations = {}
    for edge_index in range(start_index, end_index):
        edge_id = route_path["edge_ids"][edge_index]
        orientation = (
            route_path["node_ids"][edge_index],
            route_path["node_ids"][edge_index + 1],
        )
        edge_orientations.setdefault(edge_id, set()).add(orientation)
    return edge_orientations


def _route_edge_orientations(
    route_path: dict,
) -> dict[str, set[tuple[str, str]]]:
    edge_orientations = {}
    for edge_index, edge_id in enumerate(route_path["edge_ids"]):
        orientation = (
            route_path["node_ids"][edge_index],
            route_path["node_ids"][edge_index + 1],
        )
        edge_orientations.setdefault(edge_id, set()).add(orientation)
    return edge_orientations


def create_control_station_directional_diagrams(
    routes: list[TrainRoute],
    route_graphs: dict,
    corridor_stations: tuple[str, ...],
    control_station: str,
    output_directory: Path = DEFAULT_CORRIDOR_DIAGRAMS_DIR,
    schedule_label: str = "Final",
    station_stops_only: bool = False,
    close: bool = True,
    shown_route_ids: set[str] | None = None,
) -> list[Path]:
    """Split corridor events using directed edges shared with control anchors."""
    corridor_stations = tuple(station.strip() for station in corridor_stations)
    corridor_station_keys = tuple(
        _label_key(station) for station in corridor_stations
    )
    if (
        len(corridor_stations) < 2
        or any(not station_key for station_key in corridor_station_keys)
        or len(set(corridor_station_keys)) != len(corridor_station_keys)
    ):
        raise ValueError("Corridor stations must be at least two unique names")
    control_key = _label_key(control_station)
    if control_key not in corridor_station_keys:
        raise ValueError(
            f"Control station {control_station!r} is not in the corridor"
        )
    corridor_station_key_set = set(corridor_station_keys)

    graphs_by_train = {}
    for graph_key, graph in route_graphs.items():
        train_id = str(graph.graph.get("train_id") or graph_key).strip()
        if train_id in graphs_by_train:
            raise ValueError(f"Duplicate route graphs for train {train_id!r}")
        graphs_by_train[train_id] = graph

    route_paths = {}
    for route in routes:
        train_id = str(route.train_id)
        if train_id in route_paths:
            raise ValueError(f"Duplicate schedule routes for train {train_id!r}")
        graph = graphs_by_train.get(train_id)
        if graph is None:
            raise ValueError(
                f"No route graph for train {train_id!r} while assigning "
                f"directions at {control_station!r}"
            )
        route_paths[train_id] = _route_path_data(graph)

    route_edge_orientations = {
        train_id: _route_edge_orientations(route_path)
        for train_id, route_path in route_paths.items()
    }
    all_edge_orientations = {}
    for edge_orientations in route_edge_orientations.values():
        for edge_id, orientations in edge_orientations.items():
            all_edge_orientations.setdefault(edge_id, set()).update(orientations)
    bidirectional_edge_ids = {
        edge_id
        for edge_id, orientations in all_edge_orientations.items()
        if len(orientations) > 1
    }
    usable_route_edge_orientations = {
        train_id: {
            edge_id: next(iter(orientations))
            for edge_id, orientations in edge_orientations.items()
            if edge_id not in bidirectional_edge_ids
            and len(orientations) == 1
        }
        for train_id, edge_orientations in route_edge_orientations.items()
    }

    direction_names = ("away_from_control", "toward_control")
    anchor_routes = {direction: set() for direction in direction_names}
    for train_id, route_path in route_paths.items():
        station_records = route_path["stations"]
        if not station_records:
            continue
        if _label_key(station_records[0][0]) == control_key:
            anchor_routes["away_from_control"].add(train_id)
        if _label_key(station_records[-1][0]) == control_key:
            anchor_routes["toward_control"].add(train_id)
    if not any(anchor_routes.values()):
        raise ValueError(
            f"No route in the schedule starts or ends at "
            f"{control_station!r}"
        )
    raw_anchor_edge_orientations = {
        direction: {
            train_id: _route_corridor_edge_orientations(
                route_paths[train_id],
                corridor_station_key_set,
                control_key,
                direction,
            )
            for train_id in anchor_routes[direction]
        }
        for direction in direction_names
    }
    usable_anchor_edge_orientations = {
        direction: {
            train_id: {
                edge_id: next(iter(orientations))
                for edge_id, orientations in edge_orientations.items()
                if edge_id not in bidirectional_edge_ids
                and len(orientations) == 1
            }
            for train_id, edge_orientations
            in raw_anchor_edge_orientations[direction].items()
        }
        for direction in direction_names
    }

    assigned_routes = {
        direction: set(anchor_routes[direction])
        for direction in direction_names
    }
    anchor_route_ids = set().union(*anchor_routes.values())
    for train_id, route_edges in usable_route_edge_orientations.items():
        if train_id in anchor_route_ids:
            continue
        for direction in direction_names:
            for anchor_id in anchor_routes[direction]:
                anchor_edges = usable_anchor_edge_orientations[direction][
                    anchor_id
                ]
                shared_edge_ids = set(route_edges) & set(anchor_edges)
                if not shared_edge_ids:
                    continue
                same_direction_edges = {
                    edge_id
                    for edge_id in shared_edge_ids
                    if route_edges[edge_id] == anchor_edges[edge_id]
                }
                opposite_direction_edges = shared_edge_ids - same_direction_edges
                if same_direction_edges and not opposite_direction_edges:
                    assigned_routes[direction].add(train_id)

    station_positions = {
        station: float(len(corridor_stations) - index)
        for index, station in enumerate(corridor_stations)
    }
    corridor_slug = (
        f"{_station_slug(corridor_stations[0])}_to_"
        f"{_station_slug(corridor_stations[-1])}"
    )
    generated_files = []
    for direction, title_label in (
        ("away_from_control", f"Away from {control_station}"),
        ("toward_control", f"Toward {control_station}"),
    ):
        direction_routes = [
            route
            for route in routes
            if str(route.train_id) in assigned_routes[direction]
        ]
        if not direction_routes:
            continue
        output_file = Path(output_directory) / (
            f"{corridor_slug}__{_station_slug(title_label)}__"
            f"{_station_slug(schedule_label)}.png"
        )
        plot_string_diagram(
            direction_routes,
            station_positions=station_positions,
            station_order=corridor_stations,
            output_file=output_file,
            show=False,
            close=close,
            schedule_label=schedule_label,
            station_stops_only=station_stops_only,
            direction_label=title_label,
            shown_route_ids=shown_route_ids,
        )
        generated_files.append(output_file)
        node_positions, node_labels = _control_corridor_node_data(
            route_paths,
            anchor_routes[direction],
            direction,
            control_key,
            corridor_station_key_set,
        )
        node_direction_routes = []
        for route in direction_routes:
            node_events = tuple(
                event
                for event in route.events
                if (
                    _node_key(event.location_id) in node_positions
                    and event.event.casefold() in {
                        "arrive",
                        "arrival",
                        "depart",
                        "departure",
                        "run_through",
                        "route_node",
                    }
                )
            )
            if node_events:
                node_direction_routes.append(TrainRoute(
                    train_id=route.train_id,
                    events=node_events,
                    train_type=route.train_type,
                ))
        if node_positions and node_direction_routes:
            node_output_file = _with_nodes_output_path(output_file)
            plot_string_diagram(
                node_direction_routes,
                station_positions={},
                station_order=corridor_stations,
                output_file=node_output_file,
                show=False,
                close=close,
                schedule_label=schedule_label,
                direction_label=title_label,
                node_positions=node_positions,
                node_labels=node_labels,
            )
            generated_files.append(node_output_file)
    return generated_files


def create_corridor_string_diagrams(
    routes: list[TrainRoute],
    route_graphs: dict,
    output_directory: Path = DEFAULT_CORRIDOR_DIAGRAMS_DIR,
    corridors: tuple[tuple[str, str], ...] = CORRIDOR_STRING_DIAGRAMS,
    schedule_label: str = "Final",
    station_stops_only: bool = False,
    close: bool = True,
    shown_route_ids: set[str] | None = None,
) -> list[Path]:
    """Create directional diagrams from contiguous route runs on each corridor."""
    graphs_by_train = {}
    for graph_key, graph in route_graphs.items():
        train_id = str(graph.graph.get("train_id") or graph_key).strip()
        if train_id in graphs_by_train:
            raise ValueError(f"Duplicate route graphs for train {train_id!r}")
        graphs_by_train[train_id] = graph
    route_paths = {
        train_id: _route_path_data(graph)
        for train_id, graph in graphs_by_train.items()
    }

    generated_files = []
    for origin, destination in corridors:
        corridor_route_paths = {}
        for route in routes:
            route_path = route_paths.get(route.train_id)
            if route_path is None:
                raise ValueError(
                    f"No route graph for train {route.train_id!r} while "
                    f"determining use of {origin!r} to {destination!r}"
                )
            corridor_route_paths[route.train_id] = route_path
        edge_orientations, node_positions, corridor_positions = (
            _corridor_reference_data(
                corridor_route_paths,
                origin,
                destination,
            )
        )
        corridor_station_names = {
            _label_key(station): station for station in corridor_positions
        }
        candidates = {
            "origin_to_destination": [],
            "destination_to_origin": [],
        }
        node_candidates = {
            "origin_to_destination": [],
            "destination_to_origin": [],
        }
        node_labels = _route_node_labels(corridor_route_paths)
        included_events = {
            "arrive",
            "arrival",
            "depart",
            "departure",
        }
        if not station_stops_only:
            included_events.add("run_through")
        for route in routes:
            route_path = corridor_route_paths[route.train_id]
            for edge_start, edge_end, direction in _corridor_edge_runs(
                route_path,
                edge_orientations,
                node_positions,
            ):
                segment_node_ids = _corridor_run_node_ids(
                    route_path,
                    edge_start,
                    edge_end,
                    node_positions,
                )
                if edge_start == edge_end:
                    run_station_keys = {
                        _label_key(station)
                        for station in route_path["node_stations"][
                            edge_start:edge_end + 2
                        ]
                        if _label_key(station) in corridor_station_names
                    }
                    has_interior_station = any(
                        station_key not in {
                            _label_key(origin),
                            _label_key(destination),
                        }
                        for station_key in run_station_keys
                    )
                    includes_both_endpoints = {
                        _label_key(origin),
                        _label_key(destination),
                    }.issubset(run_station_keys)
                    if not has_interior_station and not includes_both_endpoints:
                        continue
                segment_events = []
                segment_node_events = []
                scheduled_node_ids = set()
                for event in route.events:
                    node_id = _node_key(event.location_id)
                    if (
                        node_id in segment_node_ids
                        and event.event.casefold() in {
                            "arrive",
                            "arrival",
                            "depart",
                            "departure",
                            "run_through",
                            "route_node",
                        }
                    ):
                        segment_node_events.append(event)
                    station = corridor_station_names.get(
                        _label_key(event.station)
                    )
                    if node_id not in segment_node_ids or station is None:
                        continue
                    if event.event.casefold() in included_events:
                        segment_events.append(StopEvent(
                            event=event.event,
                            station=station,
                            time=event.time,
                            location_id=event.location_id,
                        ))
                        scheduled_node_ids.add(node_id)
                if not station_stops_only:
                    for event in route.events:
                        node_id = _node_key(event.location_id)
                        station = corridor_station_names.get(
                            _label_key(event.station)
                        )
                        if (
                            event.event.casefold() == "route_node"
                            and node_id in segment_node_ids
                            and node_id not in scheduled_node_ids
                            and station is not None
                        ):
                            segment_events.append(StopEvent(
                                event="run_through",
                                station=station,
                                time=event.time,
                                location_id=event.location_id,
                            ))
                if segment_events:
                    candidates[direction].append(
                        (route, tuple(sorted(
                            segment_events,
                            key=lambda event: event.time,
                        )))
                    )
                if segment_node_events:
                    node_candidates[direction].append(
                        (route, tuple(sorted(
                            segment_node_events,
                            key=lambda event: event.time,
                        )))
                    )

        for direction, direction_candidates in candidates.items():
            if not direction_candidates:
                raise ValueError(
                    f"No scheduled trains for {origin!r} to "
                    f"{destination!r} in direction {direction!r}"
                )
            start_station, end_station = (
                (origin, destination)
                if direction == "origin_to_destination"
                else (destination, origin)
            )
            corridor_length = next(
                distance
                for station, distance in corridor_positions.items()
                if _label_key(station) == _label_key(destination)
            )
            station_positions = {
                station: (
                    distance
                    if direction == "origin_to_destination"
                    else corridor_length - distance
                )
                for station, distance in corridor_positions.items()
            }
            station_order = tuple(sorted(
                station_positions,
                key=lambda station: (station_positions[station], station),
            ))
            if (
                not station_order
                or _label_key(station_order[0]) != _label_key(start_station)
                or _label_key(station_order[-1]) != _label_key(end_station)
            ):
                raise ValueError(
                    f"Could not order stations for {start_station!r} to "
                    f"{end_station!r}: {station_order!r}"
                )

            plotted_routes = []
            for route, events in direction_candidates:
                plotted_routes.append(TrainRoute(
                    train_id=route.train_id,
                    events=events,
                    train_type=route.train_type,
                ))
            plotted_routes.sort(key=lambda route: route.train_id)

            output_file = Path(output_directory) / (
                f"{_station_slug(origin)}_to_{_station_slug(destination)}__"
                f"{_station_slug(start_station)}_to_"
                f"{_station_slug(end_station)}.png"
            )
            plot_string_diagram(
                plotted_routes,
                station_positions=station_positions,
                station_order=station_order,
                output_file=output_file,
                show=False,
                close=close,
                schedule_label=schedule_label,
                shown_route_ids=shown_route_ids,
            )
            generated_files.append(output_file)
            node_direction_positions = {
                node_id: (
                    position
                    if direction == "origin_to_destination"
                    else corridor_length - position
                )
                for node_id, position in node_positions.items()
            }
            node_output_file = _with_nodes_output_path(output_file)
            node_plotted_routes = [
                TrainRoute(
                    train_id=route.train_id,
                    events=events,
                    train_type=route.train_type,
                )
                for route, events in node_candidates[direction]
            ]
            node_plotted_routes.sort(key=lambda route: route.train_id)
            if node_plotted_routes:
                plot_string_diagram(
                    node_plotted_routes,
                    station_positions={},
                    station_order=(start_station, end_station),
                    output_file=node_output_file,
                    show=False,
                    close=close,
                    schedule_label=schedule_label,
                    direction_label=direction.replace("_", " ").title(),
                    node_positions=node_direction_positions,
                    node_labels=node_labels,
                )
                generated_files.append(node_output_file)
    return generated_files


def main() -> None:
    """Generate schedule diagrams, corridor diagrams, maps, and metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "schedule",
        nargs="?",
        type=Path,
        default=None,
        help=(
            "Event-times Parquet input. By default, use the most recent "
            "timestamped optimizer output."
        ),
    )
    parser.add_argument(
        "--route-graphs",
        type=Path,
        default=None,
        help=(
            "Route-network graph pickle. If omitted, select the available "
            "case graph matching the event routes and locations."
        ),
    )
    parser.add_argument(
        "--network-graph",
        type=Path,
        default=DEFAULT_NETWORK_GRAPH,
        help="Infrastructure graph pickle containing assigned station platforms",
    )
    parser.add_argument(
        "--braking-times",
        type=Path,
        default=None,
        help=(
            "Parquet file containing braking times by route and node. "
            "If omitted, use the file matching the selected route graph."
        ),
    )
    parser.add_argument(
        "--platform-utilization-output",
        type=Path,
        default=DEFAULT_PLATFORM_UTILIZATION,
        help="Parquet output for per-platform utilization metrics",
    )
    parser.add_argument(
        "--route-data",
        type=Path,
        default=INPUT_ROLLING_STOCK_DIR / "route_data.csv",
        help="Route metadata CSV containing train categories",
    )
    parser.add_argument(
        "--gtfs-schedule",
        type=Path,
        default=DEFAULT_GTFS_SCHEDULE,
        help="GTFS Parquet used to classify current route IDs",
    )
    parser.add_argument(
        "--corridor-diagrams-dir",
        type=Path,
        default=DEFAULT_CORRIDOR_DIAGRAMS_DIR,
        help="Directory for direction-specific corridor string diagrams",
    )
    parser.add_argument(
        "--speed-map",
        type=Path,
        default=MAPS_DIR / "train_average_speeds_map.html",
        help="HTML map colored by average speed per station segment",
    )
    parser.add_argument(
        "--node-times-map",
        type=Path,
        default=DEFAULT_NODE_TIMES_MAP,
        help="HTML map of infrastructure nodes and their time-ordered train events",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=IMAGES_DIR / "train_schedule_string_diagram.png",
        help="Image file to create (default: train_schedule_string_diagram.png)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Deprecated; figures are always saved without being displayed.",
    )
    args = parser.parse_args()
    args.schedule = resolve_optimizer_event_times(args.schedule)
    print(f"Using optimizer event-times input: {args.schedule}")
    routes = load_event_times(args.schedule)
    initial_routes = load_event_times(args.schedule, time_column="original_time")
    train_types = load_train_types(args.route_data, args.gtfs_schedule)
    routes = [
        TrainRoute(
            train_id=route.train_id,
            events=route.events,
            train_type=train_type_for_route(route.train_id, train_types),
        )
        for route in routes
    ]
    initial_routes = [
        TrainRoute(
            train_id=route.train_id,
            events=route.events,
            train_type=train_type_for_route(route.train_id, train_types),
        )
        for route in initial_routes
    ]
    args.route_graphs = resolve_route_graph_file(
        routes,
        args.route_graphs,
    )
    args.braking_times = resolve_braking_times_file(
        args.route_graphs,
        args.braking_times,
    )
    station_positions = load_station_positions(
        args.route_graphs,
        STATION_ORDER,
    )
    central_corridor_output = args.output.with_name(
        f"{args.output.stem}_central_corridor{args.output.suffix}"
    )
    initial_output = args.output.with_name(
        f"{args.output.stem}_initial{args.output.suffix}"
    )
    initial_central_output = args.output.with_name(
        f"{args.output.stem}_initial_central_corridor{args.output.suffix}"
    )
    routes_not_shown_report = args.output.with_name(
        f"{args.output.stem}_routes_not_shown.txt"
    )
    all_speed_map_outputs = [
        args.speed_map.with_name(
            f"{args.speed_map.stem}_{train_class}{args.speed_map.suffix}"
        )
        for train_class in TRAIN_CLASSES
    ]
    with args.route_graphs.open("rb") as handle:
        corridor_route_graphs = pickle.load(handle)
    cleanup_stale_output_files(
        [
            (output_path.parent, output_path.name)
            for output_path in (
                args.output,
                central_corridor_output,
                initial_output,
                initial_central_output,
                routes_not_shown_report,
                args.platform_utilization_output,
                args.speed_map,
                args.node_times_map,
            )
        ]
        + [
            (
                args.speed_map.parent,
                f"{args.speed_map.stem}_*{args.speed_map.suffix}",
            )
        ]
    )
    clear_generated_output_directory(args.corridor_diagrams_dir)
    final_shown_route_ids = set()
    initial_shown_route_ids = set()
    plot_string_diagram(
        routes,
        station_positions=station_positions,
        station_order=STATION_ORDER,
        output_file=args.output,
        show=False,
        close=True,
        schedule_label="Final",
        shown_route_ids=final_shown_route_ids,
    )

    other_corridors = tuple(
        corridor
        for corridor in CORRIDOR_STRING_DIAGRAMS
        if corridor != CENTRAL_CORRIDOR
    )
    corridor_outputs = create_corridor_string_diagrams(
        routes,
        corridor_route_graphs,
        output_directory=args.corridor_diagrams_dir,
        corridors=other_corridors,
        shown_route_ids=final_shown_route_ids,
    )
    for corridor_stations, control_station in CONTROL_STATION_CORRIDORS:
        corridor_outputs.extend(create_control_station_directional_diagrams(
            routes,
            corridor_route_graphs,
            corridor_stations=corridor_stations,
            control_station=control_station,
            output_directory=args.corridor_diagrams_dir,
            schedule_label="Final",
            close=True,
            shown_route_ids=final_shown_route_ids,
        ))

    initial_outputs = []
    if initial_routes:
        plot_string_diagram(
            initial_routes,
            station_positions=station_positions,
            station_order=STATION_ORDER,
            output_file=initial_output,
            show=False,
            close=True,
            schedule_label="Initial",
            station_stops_only=True,
            shown_route_ids=initial_shown_route_ids,
        )
        initial_corridor_outputs = []
        for corridor_stations, control_station in CONTROL_STATION_CORRIDORS:
            initial_corridor_outputs.extend(
                create_control_station_directional_diagrams(
                    initial_routes,
                    corridor_route_graphs,
                    corridor_stations=corridor_stations,
                    control_station=control_station,
                    output_directory=args.corridor_diagrams_dir / "initial",
                    schedule_label="Initial",
                    station_stops_only=True,
                    close=True,
                    shown_route_ids=initial_shown_route_ids,
                )
            )
        initial_outputs.extend([initial_output, *initial_corridor_outputs])
    speed_map_outputs = []
    skipped_speed_maps = []
    for train_class, speed_map_output in zip(
        TRAIN_CLASSES,
        all_speed_map_outputs,
    ):
        map_created = create_average_speed_map(
            routes,
            route_graph_file=args.route_graphs,
            output_file=speed_map_output,
            train_type=train_class,
            route_graphs=corridor_route_graphs,
        )
        if map_created:
            speed_map_outputs.append(speed_map_output)
        else:
            skipped_speed_maps.append(train_class)

    node_times_map_output = create_train_node_times_map(
        routes,
        corridor_route_graphs,
        args.node_times_map,
    )

    write_routes_not_shown_report(
        routes_not_shown_report,
        (
            ("Final", routes, final_shown_route_ids),
            ("Initial", initial_routes, initial_shown_route_ids),
        ),
    )

    utilization_output = write_platform_utilization(
        event_times_file=args.schedule,
        braking_times_file=args.braking_times,
        route_graph_file=args.route_graphs,
        network_graph_file=args.network_graph,
        output_file=args.platform_utilization_output,
    )

    print(
        f"Generated the main final-schedule diagram for {len(routes)} trains: "
        f"{args.output}"
    )
    print(
        f"Generated {len(corridor_outputs)} directional corridor diagrams "
        f"in {args.corridor_diagrams_dir}"
    )
    print(f"Generated routes-not-shown report: {routes_not_shown_report}")
    if initial_outputs:
        print(
            f"Generated initial-schedule diagrams for {len(initial_routes)} trains: "
            + " and ".join(str(output) for output in initial_outputs)
        )
    print("Generated average-speed maps: " + ", ".join(
        str(output) for output in speed_map_outputs
    ))
    print(f"Generated train-event-by-node map: {node_times_map_output}")
    if skipped_speed_maps:
        print(
            "Skipped average-speed maps without valid route data: "
            + ", ".join(skipped_speed_maps)
        )
    print(f"Generated platform utilization metrics: {utilization_output}")


if __name__ == "__main__":
    main()