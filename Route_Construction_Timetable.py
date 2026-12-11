"""Construct timetable routes using platform assignments and legacy constraints."""

from __future__ import annotations

import argparse
import csv
import heapq
import html
import json
import math
import pickle
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import folium
import networkx as nx

from Route_Construction import (
    _edge_length,
    _edge_matches_platform as _edge_matches_exact_platform,
    _edge_platform_values,
    _edge_station,
    _junction_angle,
    _station_name,
    _stop_overlaps_time_window,
    _time_seconds,
    TIME_WINDOW_DWELL_OVERLAP,
    build_route_graphs,
    build_station_graph,
    build_station_junction_graph,
    load_timetable_routes,
    write_route_graphs,
    write_station_graph,
)
from route_schedule_inputs import parse_full_route_blocks
from case_study_routes import (
    ACTIVE_CASE_STUDY_SCENARIOS,
    case_study_route_graph_path,
    filter_route_graphs_by_train_count,
)
from project_paths import (
    INPUT_ROUTING_DIR,
    INPUT_SCHEDULES_DIR,
    INPUT_STATIONS_DIR,
    INTERNAL_NETWORK_DIR,
    INTERNAL_ROUTES_DIR,
    MAPS_DIR,
    OUTPUT_NETWORK_SPLIT_DIR,
    OUTPUT_ROUTE_CONSTRUCTION_DIR,
    OUTPUT_SCHEDULE_EXPORT_DIR,
    SPECIFIC_MAPS_DIR,
    cleanup_stale_output_files,
    ensure_parent_directory,
)


DEFAULT_EXISTING_TIMETABLE = (
    OUTPUT_SCHEDULE_EXPORT_DIR / "ns_station_schedule_2026-12-01_routes.csv"
)
DEFAULT_CORE_STATIONS_FILE = INPUT_STATIONS_DIR / "stations_core.txt"
DEFAULT_EXPANDED_STATIONS_FILE = INPUT_STATIONS_DIR / "stations_expanded.txt"
DEFAULT_NEW_ROUTES = INPUT_SCHEDULES_DIR / "new_rail_routes_full.csv"
DEFAULT_MAGLEV_ROUTES = INPUT_SCHEDULES_DIR / "new_rail_routes_maglev.csv"
DEFAULT_PLATFORM_DATA = (
    OUTPUT_NETWORK_SPLIT_DIR / "third_try_filtered_data.geojson"
)
DEFAULT_REQUIRED_EDGES = INPUT_ROUTING_DIR / "required_edges.csv"
DEFAULT_NETWORK_GRAPH = INTERNAL_NETWORK_DIR / "case_study_network.gpickle"
DEFAULT_ROUTE_GRAPHS = INTERNAL_ROUTES_DIR / "case_study_route_graphs.pkl"
DEFAULT_ALTERNATE_ARNHEM_ROUTE_GRAPHS = (
    INTERNAL_ROUTES_DIR / "case_study_route_graphs_arnhem_alternate.pkl"
)
DEFAULT_STATION_GRAPH = INTERNAL_ROUTES_DIR / "case_study_station_graph.gpickle"
DEFAULT_ALTERNATE_ARNHEM_STATION_GRAPH = (
    INTERNAL_ROUTES_DIR / "case_study_station_graph_arnhem_alternate.gpickle"
)
DEFAULT_STATION_JUNCTION_GRAPH = (
    INTERNAL_ROUTES_DIR / "case_study_station_junction_graph.gpickle"
)
DEFAULT_ALTERNATE_ARNHEM_STATION_JUNCTION_GRAPH = (
    INTERNAL_ROUTES_DIR
    / "case_study_station_junction_graph_arnhem_alternate.gpickle"
)
DEFAULT_ROUTE_DIAGNOSTICS = (
    OUTPUT_ROUTE_CONSTRUCTION_DIR / "route_construction_unroutable_diagnostics.csv"
)
DEFAULT_ALTERNATE_ARNHEM_ROUTE_DIAGNOSTICS = (
    OUTPUT_ROUTE_CONSTRUCTION_DIR
    / "route_construction_unroutable_diagnostics_arnhem_alternate.csv"
)
DEFAULT_EDGE_TRAIN_COUNT_MAP = (
    MAPS_DIR / "route_construction_timetable_edge_train_counts.html"
)
DEFAULT_ALTERNATE_ARNHEM_EDGE_TRAIN_COUNT_MAP = (
    MAPS_DIR / "route_construction_timetable_edge_train_counts_arnhem_alternate.html"
)
DEFAULT_ARNHEM_DIRECTION_MAP = (
    SPECIFIC_MAPS_DIR / "arnhem_centraal_directions_map.html"
)
DEFAULT_ALTERNATE_ARNHEM_DIRECTION_MAP = (
    SPECIFIC_MAPS_DIR / "arnhem_centraal_directions_map_alternate.html"
)
DEFAULT_ROUTE_2761_OPTIONS_MAP = SPECIFIC_MAPS_DIR / "route_2761_options.html"
DEFAULT_ALTERNATE_ARNHEM_ROUTE_2761_OPTIONS_MAP = (
    SPECIFIC_MAPS_DIR / "route_2761_options_arnhem_alternate.html"
)
DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_GRAPHS = (
    INTERNAL_ROUTES_DIR / "case_study_route_graphs_core_two_stops_17_18.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_ROUTE_GRAPHS = (
    INTERNAL_ROUTES_DIR
    / "case_study_route_graphs_core_two_stops_17_18_arnhem_alternate.pkl"
)
DEFAULT_NO_ADDITIONAL_ROUTE_GRAPHS = (
    INTERNAL_ROUTES_DIR / "case_study_route_graphs_without_additional_routes.pkl"
)
DEFAULT_NO_ADDITIONAL_ALTERNATE_ARNHEM_ROUTE_GRAPHS = (
    INTERNAL_ROUTES_DIR
    / "case_study_route_graphs_without_additional_routes_arnhem_alternate.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_NO_ADDITIONAL_ROUTE_GRAPHS = (
    INTERNAL_ROUTES_DIR
    / "case_study_route_graphs_core_two_stops_17_18_without_additional_routes.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_NO_ADDITIONAL_ALTERNATE_ARNHEM_ROUTE_GRAPHS = (
    INTERNAL_ROUTES_DIR
    / "case_study_route_graphs_core_two_stops_17_18_without_additional_routes_arnhem_alternate.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_STATION_GRAPH = (
    INTERNAL_ROUTES_DIR
    / "case_study_station_graph_core_two_stops_17_18.gpickle"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_STATION_GRAPH = (
    INTERNAL_ROUTES_DIR
    / "case_study_station_graph_core_two_stops_17_18_arnhem_alternate.gpickle"
)
DEFAULT_CORE_TWO_STOPS_17_18_STATION_JUNCTION_GRAPH = (
    INTERNAL_ROUTES_DIR
    / "case_study_station_junction_graph_core_two_stops_17_18.gpickle"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_STATION_JUNCTION_GRAPH = (
    INTERNAL_ROUTES_DIR
    / "case_study_station_junction_graph_core_two_stops_17_18_arnhem_alternate.gpickle"
)
DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_DIAGNOSTICS = (
    OUTPUT_ROUTE_CONSTRUCTION_DIR
    / "route_construction_unroutable_diagnostics_core_two_stops_17_18.csv"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_ROUTE_DIAGNOSTICS = (
    OUTPUT_ROUTE_CONSTRUCTION_DIR
    / "route_construction_unroutable_diagnostics_core_two_stops_17_18_arnhem_alternate.csv"
)
DEFAULT_CORE_TWO_STOPS_17_18_EDGE_TRAIN_COUNT_MAP = (
    MAPS_DIR
    / "route_construction_timetable_edge_train_counts_core_two_stops_17_18.html"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_EDGE_TRAIN_COUNT_MAP = (
    MAPS_DIR
    / "route_construction_timetable_edge_train_counts_core_two_stops_17_18_arnhem_alternate.html"
)
DEFAULT_CORE_TWO_STOPS_17_18_DIRECTION_MAP = (
    SPECIFIC_MAPS_DIR / "arnhem_centraal_directions_map_core_two_stops_17_18.html"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_DIRECTION_MAP = (
    SPECIFIC_MAPS_DIR
    / "arnhem_centraal_directions_map_core_two_stops_17_18_arnhem_alternate.html"
)
DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_2761_OPTIONS_MAP = (
    SPECIFIC_MAPS_DIR / "route_2761_options_core_two_stops_17_18.html"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_ROUTE_2761_OPTIONS_MAP = (
    SPECIFIC_MAPS_DIR
    / "route_2761_options_core_two_stops_17_18_arnhem_alternate.html"
)
DEFAULT_TIME_WINDOW_START = "16:00:00"
DEFAULT_TIME_WINDOW_END = "19:00:00"
DEFAULT_TIME_WINDOWS = (
    (DEFAULT_TIME_WINDOW_START, DEFAULT_TIME_WINDOW_END),
    ("17:00:00", "18:00:00"),
)

class _InfeasibleRouteError(ValueError):
    """Raised when a train's requested route cannot use the network graph."""


def _report_timetable_progress(phase, processed, total, detail):
    if not total:
        return
    interval = max(1, math.ceil(total / 20))
    if processed % interval == 0 or processed == total:
        print(
            f"[Progress] {phase}: {processed:,}/{total:,} routes processed"
            f"{detail}."
        )


def _platform_group(value):
    label = str(value).strip().casefold()
    if len(label) > 1 and label[-1].isalpha():
        return label[:-1]
    return label


def _edge_matches_platform(
    network_graph,
    first,
    second,
    attributes,
    station,
    platform,
    allow_suffix_fallback=True,
):
    if _edge_matches_exact_platform(
        network_graph, first, second, attributes, station, platform
    ):
        return True
    if not platform:
        return True
    if not allow_suffix_fallback:
        return False

    requested_group = _platform_group(platform)
    return any(
        _platform_group(value) == requested_group
        for value in _edge_platform_values(
            network_graph, first, second, attributes, station
        )
    )


def _edge_matches_directional_platforms(
    network_graph,
    first,
    second,
    attributes,
    platform_constraints,
):
    station = _edge_station(network_graph, first, second, attributes)
    required_platform = platform_constraints.get(station)
    if required_platform is None:
        return True
    platform_values = _edge_platform_values(
        network_graph, first, second, attributes, station
    )
    return not platform_values or any(
        _platform_group(value) == _platform_group(required_platform)
        for value in platform_values
    )


def load_new_route_blocks(csv_file):
    """Load full-route or legacy event/station blocks for proposed routes."""
    with Path(csv_file).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route file {csv_file!r} is empty")

    full_route_blocks = parse_full_route_blocks(rows, csv_file)
    if full_route_blocks is not None:
        routes = []
        for train_id, events in full_route_blocks.items():
            stops = []
            required_edge_ids = []
            for event in events:
                if event["required_edge_id"] is not None:
                    required_edge_ids.append(event["required_edge_id"])
                    continue
                event_type = " ".join(
                    event["event"].casefold().replace("-", " ").split()
                )
                station = event["station"]
                raw_platform_or_edge = event["platform_or_edge"]
                platform = None
                edge_id = None
                if raw_platform_or_edge:
                    value = raw_platform_or_edge.strip()
                    if value.startswith("[") and value.endswith("]"):
                        platform = value[1:-1].strip()
                        if not platform:
                            raise ValueError(
                                f"Empty platform for train {train_id!r} at "
                                f"{station!r} in {csv_file!r}"
                            )
                    elif value.isdecimal():
                        edge_id = value
                    else:
                        raise ValueError(
                            f"Invalid platform/edge value "
                            f"{raw_platform_or_edge!r} for train "
                            f"{train_id!r} at {station!r}"
                        )

                earliest = event["earliest_time"]
                latest = event["latest_time"]
                if event_type == "pass through":
                    waypoint = {
                        "station": station,
                        "platform": platform,
                        "_route_waypoint": True,
                        "_scheduled_pass_through": True,
                        "pass_through_earliest_time": earliest,
                        "pass_through_latest_time": latest,
                    }
                    if earliest is not None and earliest == latest:
                        waypoint["pass_through_time"] = earliest
                    if edge_id is not None:
                        waypoint["_route_waypoint_edge_id"] = edge_id
                    stops.append(waypoint)
                    continue

                if event_type in {"arrive", "arrival"}:
                    time_field = "arrival"
                else:
                    time_field = "departure"
                if stops and not stops[-1].get("_route_waypoint") and (
                    _station_name(stops[-1]["station"])
                    == _station_name(station)
                ):
                    stop = stops[-1]
                    existing_platform = stop.get("platform")
                    if (
                        existing_platform
                        and platform
                        and existing_platform.casefold() != platform.casefold()
                    ):
                        raise ValueError(
                            f"Train {train_id!r} has conflicting platforms "
                            f"at {station!r}: {existing_platform!r} and "
                            f"{platform!r}"
                        )
                    if platform and not existing_platform:
                        stop["platform"] = platform
                else:
                    stop = {
                        "station": station,
                        "platform": platform,
                        "arrival_time": None,
                        "departure_time": None,
                    }
                    stops.append(stop)
                if edge_id is not None:
                    stop["_route_waypoint_edge_id"] = edge_id
                stop[f"{time_field}_earliest_time"] = earliest
                stop[f"{time_field}_latest_time"] = latest
                if earliest is not None and earliest == latest:
                    stop[f"{time_field}_time"] = earliest

            route = {"train_id": train_id, "station_stops": stops}
            if required_edge_ids:
                route["required_edge_ids"] = required_edge_ids
            routes.append(route)
        return routes

    if any(
        header.strip().casefold() == "time"
        and index + 1 < len(rows[0])
        and rows[0][index + 1].strip().casefold() == "platform"
        for index, header in enumerate(rows[0])
    ):
        return load_timetable_routes(csv_file)

    event_columns = []
    for column in range(max(map(len, rows))):
        if any(
            column < len(row)
            and row[column].strip().casefold().startswith(
                ("arrive", "depart")
            )
            for row in rows[1:]
        ):
            event_columns.append(column)

    routes = []
    seen_train_ids = set()
    for event_column in event_columns:
        station_column = event_column + 1
        if station_column >= len(rows[0]):
            continue
        train_id = rows[0][station_column].strip()
        if not train_id or train_id.casefold() in {"time", "platform"}:
            continue
        if train_id in seen_train_ids:
            raise ValueError(
                f"Train ID {train_id!r} appears more than once in "
                f"{csv_file!r}"
            )
        seen_train_ids.add(train_id)

        stops = []
        for row in rows[1:]:
            event = (
                row[event_column].strip()
                if event_column < len(row)
                else ""
            )
            station = (
                row[station_column].strip()
                if station_column < len(row)
                else ""
            )
            event_time = (
                row[station_column + 1].strip()
                if station_column + 1 < len(row)
                else ""
            )
            if not any((event, station, event_time)):
                continue
            if not event or not station:
                raise ValueError(
                    f"Incomplete event for train {train_id!r} in "
                    f"{csv_file!r}"
                )
            event_type = event.casefold()
            if event_type.startswith("arrive"):
                time_field = "arrival_time"
            elif event_type.startswith("depart"):
                time_field = "departure_time"
            else:
                raise ValueError(
                    f"Unknown event {event!r} for train {train_id!r} "
                    f"in {csv_file!r}"
                )

            if stops and _station_name(stops[-1]["station"]) == _station_name(
                station
            ):
                if event_time:
                    stops[-1][time_field] = event_time
                continue
            stop = {
                "station": station,
                "platform": None,
                "arrival_time": None,
                "departure_time": None,
            }
            if event_time:
                stop[time_field] = event_time
            stops.append(stop)

        if not stops:
            raise ValueError(
                f"Train {train_id!r} has no station stops in {csv_file!r}"
            )
        routes.append({"train_id": train_id, "station_stops": stops})
    if not routes:
        raise ValueError(
            f"No route-block timetable data found in {csv_file!r}"
        )
    return routes


# CASE-STUDY CUSTOM RULE: Correct known Utrecht Zuilen-Maarssen platform
# data errors, including the matching Breukelen platform on that stop sequence.
def _correct_known_platform_sequences(routes):
    for route in routes:
        stops = route["station_stops"]
        for index in range(len(stops) - 1):
            first_stop = stops[index]
            maarssen_stop = stops[index + 1]
            if (
                first_stop.get("_route_waypoint")
                or maarssen_stop.get("_route_waypoint")
                or _station_name(first_stop.get("station"))
                != "utrecht zuilen"
                or str(first_stop.get("platform") or "").strip() != "2"
                or _station_name(maarssen_stop.get("station")) != "maarssen"
                or str(maarssen_stop.get("platform") or "").strip() != "3"
            ):
                continue

            maarssen_stop["platform"] = "2"
            if index + 2 >= len(stops):
                continue
            breukelen_stop = stops[index + 2]
            if (
                not breukelen_stop.get("_route_waypoint")
                and _station_name(
                    breukelen_stop.get("station")
                ) == "breukelen"
                and str(breukelen_stop.get("platform") or "").strip() == "3"
            ):
                breukelen_stop["platform"] = "2"


# CASE-STUDY CUSTOM RULE: Exclude trips whose only expanded-area stops are
# Amsterdam Centraal and Amsterdam Muiderpoort.
def _has_only_amsterdam_centraal_and_muiderpoort_expanded_stops(
    route,
    expanded_station_names,
):
    target_stations = {
        _station_name("Amsterdam Centraal"),
        _station_name("Amsterdam Muiderpoort"),
    }
    expanded_stops = {
        _station_name(stop.get("station"))
        for stop in route["station_stops"]
        if not stop.get("_route_waypoint")
        if _station_name(stop.get("station")) in expanded_station_names
    }
    return expanded_stops == target_stations


def _has_only_utrecht_centraal_and_vaartsche_rijn_expanded_stops(
    route,
    expanded_station_names,
):
    target_stations = {
        _station_name("Utrecht Centraal"),
        _station_name("Utrecht Vaartsche Rijn"),
    }
    expanded_stops = {
        _station_name(stop.get("station"))
        for stop in route["station_stops"]
        if not stop.get("_route_waypoint")
        if _station_name(stop.get("station")) in expanded_station_names
    }
    return expanded_stops == target_stations


def _has_custom_excluded_station_pair(route):
    route_stations = {
        _station_name(stop.get("station"))
        for stop in route["station_stops"]
        if not stop.get("_route_waypoint")
    }
    return any(
        pair.issubset(route_stations)
        for pair in (
            {
                _station_name("Woerden"),
                _station_name("Utrecht Centraal"),
            },
            {
                _station_name("Amsterdam Zuid"),
                _station_name("Duivendrecht"),
            },
        )
    )


def load_route_inputs(
    existing_timetable,
    new_routes_file=None,
    stations_file=DEFAULT_CORE_STATIONS_FILE,
    expanded_stations_file=DEFAULT_EXPANDED_STATIONS_FILE,
    additional_route_files=(),
):
    """Load routes, resolving IDs and applying study-area exclusions."""
    existing_routes = load_timetable_routes(existing_timetable)
    route_files = []
    if new_routes_file is not None:
        route_files.append(new_routes_file)
    if isinstance(additional_route_files, (str, Path)):
        route_files.append(additional_route_files)
    else:
        route_files.extend(additional_route_files)
    new_routes = [
        route
        for route_file in route_files
        for route in load_new_route_blocks(route_file)
    ]
    for route in existing_routes:
        route["_is_additional_route"] = False
    for route in new_routes:
        route["_is_additional_route"] = True
    existing_ids = {str(route["train_id"]) for route in existing_routes}
    reserved_ids = existing_ids | {
        str(route["train_id"]) for route in new_routes
    }
    numeric_ids = [
        int(train_id)
        for train_id in reserved_ids
        if train_id.isdecimal()
    ]
    next_id = max(numeric_ids, default=0) + 1

    for route in new_routes:
        original_id = str(route["train_id"])
        if original_id not in existing_ids:
            continue
        while str(next_id) in reserved_ids:
            next_id += 1
        route["source_train_id"] = original_id
        route["required_edge_route_id"] = original_id
        route["train_id"] = str(next_id)
        reserved_ids.add(str(next_id))
        next_id += 1
    routes = existing_routes + new_routes
    _correct_known_platform_sequences(routes)
    expanded_station_names = (
        load_core_station_names(stations_file)
        | _load_station_names(expanded_stations_file, "expanded")
    )
    return [
        route for route in routes
        if (
            not _has_only_amsterdam_centraal_and_muiderpoort_expanded_stops(
                route, expanded_station_names
            )
            and not _has_only_utrecht_centraal_and_vaartsche_rijn_expanded_stops(
                route, expanded_station_names
            )
            and not _has_custom_excluded_station_pair(route)
        )
    ]


def _load_station_names(stations_file, station_area):
    with Path(stations_file).open(encoding="utf-8-sig") as handle:
        stations = {
            _station_name(line.split("#", 1)[0].strip().rstrip("*").strip())
            for line in handle
        }
    stations.discard(None)
    if not stations:
        raise ValueError(
            f"No {station_area} stations found in {stations_file!r}"
        )
    return stations


def load_core_station_names(stations_file=DEFAULT_CORE_STATIONS_FILE):
    """Load normalized core station names, ignoring comments and markers."""
    return _load_station_names(stations_file, "core")


def filter_routes_by_minimum_core_stops(
    routes,
    minimum_stops,
    stations_file=DEFAULT_CORE_STATIONS_FILE,
):
    """Keep routes with the requested number of actual core-area stops."""
    if minimum_stops < 1:
        raise ValueError("minimum_stops must be at least 1")
    core_station_names = load_core_station_names(stations_file)
    return [
        route for route in routes
        if sum(
            1
            for stop in route["station_stops"]
            if not stop.get("_route_waypoint")
            and _station_name(stop.get("station")) in core_station_names
        ) >= minimum_stops
    ]


def filter_routes_for_case_study_window(
    routes,
    start_time,
    end_time,
    core_stations_file=DEFAULT_CORE_STATIONS_FILE,
    expanded_stations_file=DEFAULT_EXPANDED_STATIONS_FILE,
):
    """Keep window-eligible routes; freight needs one area stop."""
    if (start_time is None) != (end_time is None):
        raise ValueError("Both time-window start and end must be specified")

    core_stations = load_core_station_names(core_stations_file)
    expanded_stations = _load_station_names(
        expanded_stations_file,
        "expanded",
    )
    study_stations = core_stations | expanded_stations
    if start_time is None:
        window_start = window_end = None
    else:
        window_start = _time_seconds(start_time, "window start")
        window_end = _time_seconds(end_time, "window end")

    filtered_routes = []
    for route in routes:
        core_stops_in_window = 0
        study_stops_in_window = 0
        construction_stops = []
        for stop in route["station_stops"]:
            station = _station_name(stop.get("station"))
            if stop.get("_route_waypoint"):
                construction_stops.append(stop)
                continue
            if station not in study_stations:
                continue
            construction_stops.append(stop)

            if window_start is None:
                in_window = True
            else:
                if not any(
                    stop.get(key) is not None
                    for key in (
                        "arrival_time",
                        "departure_time",
                        "arrival_earliest_time",
                        "arrival_latest_time",
                        "departure_earliest_time",
                        "departure_latest_time",
                        "pass_through_earliest_time",
                        "pass_through_latest_time",
                    )
                ):
                    raise ValueError(
                        f"Train {route['train_id']!r} has no scheduled time "
                        f"for study-area station {stop.get('station')!r}"
                    )
                in_window = _stop_overlaps_time_window(
                    stop,
                    window_start,
                    window_end,
                    TIME_WINDOW_DWELL_OVERLAP,
                )
            if in_window:
                study_stops_in_window += 1
                if station in core_stations:
                    core_stops_in_window += 1

        is_freight = (
            str(route["train_id"]).strip().casefold().startswith("f")
        )
        minimum_study_stops = 1 if is_freight else 2
        if study_stops_in_window < minimum_study_stops or (
            core_stops_in_window < 1 and not is_freight
        ):
            continue

        route["station_stops"] = construction_stops
        filtered_routes.append(route)
    return filtered_routes


def _normalized_platform_numbers(value):
    from Split_Network_Into_Sections_Experimental import (
        normalized_platform_numbers,
    )

    return normalized_platform_numbers(value)


def _build_platform_relationships(platform_records):
    platform_ids_by_station_and_number = defaultdict(
        lambda: defaultdict(set)
    )
    platform_geometries_by_station = defaultdict(dict)
    for record in platform_records:
        station = _station_name(record["station"])
        platform_id = str(record["platform_id"])
        geometry = record["geometry"]
        if not station or geometry is None or geometry.is_empty:
            continue
        platform_geometries_by_station[station][platform_id] = geometry
        for number in record["platform_numbers"]:
            platform_ids_by_station_and_number[station][
                str(number).strip().casefold()
            ].add(platform_id)

    adjacent_platform_ids_by_station = defaultdict(set)
    for station, geometries in platform_geometries_by_station.items():
        platform_ids = list(geometries)
        for index, first_id in enumerate(platform_ids):
            first_geometry = geometries[first_id]
            for second_id in platform_ids[index + 1:]:
                second_geometry = geometries[second_id]
                shared_geometry = first_geometry.intersection(second_geometry)
                shared_boundary = first_geometry.boundary.intersection(
                    second_geometry.boundary
                )
                if shared_geometry.area > 0 or shared_boundary.length > 0:
                    adjacent_platform_ids_by_station[station].add(
                        frozenset((first_id, second_id))
                    )

    return {
        "platform_ids_by_station_and_number": {
            station: {
                number: frozenset(platform_ids)
                for number, platform_ids in numbers.items()
            }
            for station, numbers in platform_ids_by_station_and_number.items()
        },
        "adjacent_platform_ids_by_station": {
            station: frozenset(platform_pairs)
            for station, platform_pairs
            in adjacent_platform_ids_by_station.items()
        },
    }


@lru_cache(maxsize=1)
def _load_platform_relationships():
    import geopandas as gpd
    from Split_Network_Into_Sections_Experimental import (
        feature_name,
        is_yes,
    )

    if not DEFAULT_PLATFORM_DATA.is_file():
        raise FileNotFoundError(DEFAULT_PLATFORM_DATA)
    data = gpd.read_file(DEFAULT_PLATFORM_DATA)
    if data.crs is None:
        raise ValueError(
            f"Platform data {DEFAULT_PLATFORM_DATA!r} has no CRS"
        )
    required_columns = {"railway", "train", "geometry"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Platform data is missing columns: {sorted(missing_columns)}"
        )
    data = data.to_crs("EPSG:28992")
    stations = data.loc[
        data["railway"].eq("station")
        & data["train"].map(is_yes)
    ].copy()
    platforms = data.loc[data["railway"].eq("platform")].copy()
    if stations.empty or platforms.empty:
        raise ValueError(
            f"Platform data {DEFAULT_PLATFORM_DATA!r} must contain "
            "train stations and platform polygons"
        )
    stations["station_name"] = stations.apply(feature_name, axis=1)
    stations = stations.loc[stations["station_name"].ne("None")]
    station_names_by_platform = gpd.sjoin_nearest(
        platforms[["geometry"]],
        stations[["geometry", "station_name"]],
        how="left",
    )["station_name"].to_dict()

    platform_records = []
    for platform_index, platform in platforms.iterrows():
        station = station_names_by_platform.get(platform_index)
        if station is None or str(station).strip().casefold() in {
            "",
            "nan",
            "none",
        }:
            continue
        platform_numbers = set()
        for column in ("local_ref", "ref", "name"):
            platform_numbers = _normalized_platform_numbers(
                platform.get(column)
            )
            if platform_numbers:
                break
        if not platform_numbers:
            continue
        platform_records.append({
            "station": station,
            "platform_id": platform_index,
            "platform_numbers": platform_numbers,
            "geometry": platform.geometry,
        })
    if not platform_records:
        raise ValueError(
            f"Platform data {DEFAULT_PLATFORM_DATA!r} contains no "
            "station-associated, numbered platform polygons"
        )
    return _build_platform_relationships(platform_records)


def _platform_ids_for_stop(
    platform_relationships,
    station,
    platform_number,
):
    numbers_by_station = platform_relationships[
        "platform_ids_by_station_and_number"
    ].get(station, {})
    numbers = _normalized_platform_numbers(platform_number)
    if not numbers:
        label = str(platform_number).strip().casefold()
        numbers = {label} if label else set()
    platform_ids = set().union(*(
        numbers_by_station.get(number, set())
        for number in numbers
    )) if numbers else set()
    if platform_ids:
        return platform_ids

    platform_groups = {_platform_group(number) for number in numbers}
    return set().union(*(
        matching_ids
        for number, matching_ids in numbers_by_station.items()
        if _platform_group(number) in platform_groups
    )) if platform_groups else set()


def _platforms_share_or_border(
    platform_relationships,
    station,
    first_platform,
    second_platform,
):
    first_ids = _platform_ids_for_stop(
        platform_relationships,
        station,
        first_platform,
    )
    second_ids = _platform_ids_for_stop(
        platform_relationships,
        station,
        second_platform,
    )
    if not first_ids or not second_ids:
        return None
    if first_ids & second_ids:
        return True
    adjacent_pairs = platform_relationships[
        "adjacent_platform_ids_by_station"
    ].get(station, ())
    return any(
        frozenset((first_id, second_id)) in adjacent_pairs
        for first_id in first_ids
        for second_id in second_ids
    )


def _route_stop_platform(route_graph, stop):
    station = _station_name(stop.get("station"))
    stopping_node_id = stop.get("stopping_node_id")
    platform_values = set()
    if stopping_node_id is not None:
        stopping_node = next(
            (
                node
                for node, attributes in route_graph.nodes(data=True)
                if str(attributes.get("node_id")) == str(stopping_node_id)
            ),
            None,
        )
        if stopping_node is not None:
            incident_edges = (
                list(route_graph.in_edges(
                    stopping_node,
                    data=True,
                ))
                + list(route_graph.out_edges(
                    stopping_node,
                    data=True,
                ))
            )
            platform_values = {
                str(attributes["platform_number"]).strip()
                for _first, _second, attributes in incident_edges
                if (
                    _station_name(attributes.get("station")) == station
                    and attributes.get("platform_number") not in (None, "")
                )
            }
    if len(platform_values) == 1:
        return next(iter(platform_values))

    requested_platform = stop.get("platform")
    if requested_platform not in (None, ""):
        requested_numbers = _normalized_platform_numbers(
            requested_platform
        )
        matching_values = [
            value
            for value in platform_values
            if (
                _normalized_platform_numbers(value) & requested_numbers
                or any(
                    _platform_group(value_number)
                    == _platform_group(requested_number)
                    for value_number in _normalized_platform_numbers(value)
                    for requested_number in requested_numbers
                )
            )
        ]
        if len(matching_values) == 1:
            return matching_values[0]
        return str(requested_platform).strip()
    return None


def label_train_connections(route_graphs, platform_relationships=None):
    """Label exact-time transfers between existing trains at each station."""
    route_graphs_by_id = {
        str(train_id).strip(): route_graph
        for train_id, route_graph in route_graphs.items()
    }
    for route_graph in route_graphs.values():
        route_graph.graph["connection_labels"] = []

    arrivals_by_station = defaultdict(list)
    departures_by_station = defaultdict(list)
    for train_id, route_graph in route_graphs.items():
        if route_graph.graph.get("is_additional_route", False):
            continue
        for stop_index, stop in enumerate(
            route_graph.graph.get("station_stops", ())
        ):
            station_name = str(stop.get("station") or "").strip()
            station = _station_name(station_name)
            platform = _route_stop_platform(route_graph, stop)
            if not station_name or not station or not platform:
                continue
            if stop.get("arrival_time") not in (None, ""):
                arrivals_by_station[station].append({
                    "train_id": str(train_id).strip(),
                    "station_name": station_name,
                    "platform": platform,
                    "time": stop["arrival_time"],
                    "stop_index": stop_index,
                })
            if stop.get("departure_time") not in (None, ""):
                departures_by_station[station].append({
                    "train_id": str(train_id).strip(),
                    "station_name": station_name,
                    "platform": platform,
                    "time": stop["departure_time"],
                    "stop_index": stop_index,
                })

    candidate_stations = set(arrivals_by_station) & set(
        departures_by_station
    )
    if not any(
        arrival["train_id"] != departure["train_id"]
        for station in candidate_stations
        for arrival in arrivals_by_station[station]
        for departure in departures_by_station[station]
    ):
        return route_graphs
    if platform_relationships is None:
        platform_relationships = _load_platform_relationships()

    for station in candidate_stations:
        for arrival in arrivals_by_station[station]:
            for departure in departures_by_station[station]:
                if arrival["train_id"] == departure["train_id"]:
                    continue
                shared_platform = _platforms_share_or_border(
                    platform_relationships,
                    station,
                    arrival["platform"],
                    departure["platform"],
                )
                if shared_platform is None:
                    continue
                minimum_transfer_seconds = (
                    60 if shared_platform else 180
                )
                arrival_seconds = _time_seconds(
                    arrival["time"],
                    "connection arrival time",
                )
                departure_seconds = _time_seconds(
                    departure["time"],
                    "connection departure time",
                )
                scheduled_transfer_seconds = (
                    departure_seconds - arrival_seconds
                )
                if scheduled_transfer_seconds < minimum_transfer_seconds:
                    continue
                route_graphs_by_id[arrival["train_id"]].graph[
                    "connection_labels"
                ].append({
                    "from_train_id": arrival["train_id"],
                    "to_train_id": departure["train_id"],
                    "station": arrival["station_name"],
                    "from_platform": arrival["platform"],
                    "to_platform": departure["platform"],
                    "platform_relation": (
                        "shared" if shared_platform else "not_shared"
                    ),
                    "scheduled_arrival_time": str(arrival["time"]),
                    "scheduled_departure_time": str(departure["time"]),
                    "scheduled_transfer_seconds": (
                        scheduled_transfer_seconds
                    ),
                    "minimum_transfer_seconds": minimum_transfer_seconds,
                    "from_stop_index": arrival["stop_index"],
                    "to_stop_index": departure["stop_index"],
                })
    return route_graphs


def load_required_edge_sequences(csv_file=DEFAULT_REQUIRED_EDGES):
    """Read ordered edge-ID constraints grouped by route IDs."""
    with Path(csv_file).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Required-edge file {csv_file!r} is empty")

    sequences = {}
    for column, route_group in enumerate(rows[0]):
        route_ids = [
            route_id.strip()
            for route_id in route_group.split(",")
            if route_id.strip()
        ]
        if not route_ids:
            continue
        edge_ids = [
            row[column].strip()
            for row in rows[1:]
            if column < len(row) and row[column].strip()
        ]
        if not edge_ids:
            raise ValueError(
                f"Required-edge group {route_group!r} has no edge IDs"
            )
        for train_id in route_ids:
            if train_id in sequences:
                raise ValueError(
                    f"Train ID {train_id!r} has multiple required-edge "
                    f"sequences in {csv_file!r}"
                )
            sequences[train_id] = tuple(edge_ids)
    if not sequences:
        raise ValueError(
            f"No required-edge sequences found in {csv_file!r}"
        )
    return sequences


def _retention_labels(value):
    if isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        values = value
    elif value is None:
        values = ()
    else:
        values = (value,)
    return {
        str(item).strip().casefold().replace("-", "_")
        for item in values
        if str(item).strip()
    }


def _is_platform_end(graph, node):
    return "platform_end" in _retention_labels(
        graph.nodes[node].get("retained_for")
    )


def _is_switch_or_crossing(graph, node):
    labels = _retention_labels(graph.nodes[node].get("retained_for"))
    return bool(labels.intersection({
        "switch",
        "crossing",
        "rail_rail_crossing",
    }))


_SWITCH_MOVEMENT_ANGLE_TOLERANCE_DEGREES = 0.5


def _switch_movement_penalty(
    graph,
    previous,
    current,
    incoming_key,
    incoming_attributes,
    outgoing_attributes,
):
    if not _is_switch_or_crossing(graph, current):
        return 0

    chosen_angle = _junction_angle(
        incoming_attributes, current, outgoing_attributes
    )
    straightest_angle = max(
        (
            _junction_angle(
                incoming_attributes, current, candidate_attributes
            )
            for neighbor in graph.neighbors(current)
            for candidate_key, candidate_attributes in _edge_records(
                graph, current, neighbor
            )
            if neighbor != previous or candidate_key != incoming_key
        ),
        default=chosen_angle,
    )
    return int(
        chosen_angle
        < straightest_angle - _SWITCH_MOVEMENT_ANGLE_TOLERANCE_DEGREES
    )


def _node_station(graph, node):
    return _station_name(graph.nodes[node].get("station"))


def _station_context(graph, previous, current, incoming, next_node, outgoing):
    stations = {
        _node_station(graph, current),
        _edge_station(graph, previous, current, incoming),
        _edge_station(graph, current, next_node, outgoing),
    }
    return stations - {None}


def _edge_has_platform_assignment(attributes):
    return any(
        attributes.get(key) not in (None, "")
        for key in ("platform_number", "platform", "platform_id")
    )


def _edge_records(graph, first, second):
    if graph.is_multigraph():
        yield from graph[first][second].items()
    else:
        yield None, graph[first][second]


def _all_edge_records(graph):
    if graph.is_multigraph():
        yield from graph.edges(keys=True, data=True)
    else:
        for first, second, attributes in graph.edges(data=True):
            yield first, second, None, attributes


def _route_waypoint_anchor_node(graph, stop):
    edge_id = str(stop["_route_waypoint_edge_id"])
    station = _station_name(stop["station"])
    endpoints = {
        node
        for first, second, _key, attributes in _all_edge_records(graph)
        if str(attributes.get("edge_id")) == edge_id
        for node in (first, second)
        if _node_station(graph, node) == station
    }
    if not endpoints:
        raise _InfeasibleRouteError(
            f"Pass-through edge {edge_id!r} has no endpoint at "
            f"{stop['station']!r}"
        )
    if stop.get("_route_waypoint_anchor") == "east":
        return max(endpoints, key=lambda node: node[0])
    return min(endpoints, key=lambda node: node[0])


def _station_matches_edge(graph, first, second, attributes, station):
    return (
        _edge_station(graph, first, second, attributes) == station
        or _node_station(graph, first) == station
        or _node_station(graph, second) == station
    )


def _active_stop_stations(stations, next_stop):
    return {
        stations[index]
        for index in (next_stop - 1, next_stop)
        if 0 <= index < len(stations)
    }


def _required_edge_progress(edge_id, required_edge_ids, next_required):
    if next_required >= len(required_edge_ids):
        return next_required
    edge_id = str(edge_id)
    if edge_id == required_edge_ids[next_required]:
        return next_required + 1
    if edge_id in required_edge_ids[next_required + 1:]:
        return None
    return next_required


def _required_edge_segment_progress(
    edge_id,
    required_edge_segments,
    next_stop,
    satisfied_mask,
):
    edge_id = str(edge_id)
    for index, (required_edge_id, start_index, end_index) in enumerate(
        required_edge_segments
    ):
        if (
            edge_id == required_edge_id
            and start_index < next_stop <= end_index
        ):
            satisfied_mask |= 1 << index
    return satisfied_mask


def _state_path_to(state, previous_states):
    state_path = [state]
    while state_path[-1] in previous_states:
        state_path.append(previous_states[state_path[-1]][0])
    state_path.reverse()
    return state_path


def _diagnostic_node_id(graph, node):
    node_id = graph.nodes[node].get("node_id")
    return node_id if node_id is not None else repr(node)


def _advance_stop(
    graph,
    first,
    second,
    attributes,
    station_stops,
    next_stop,
    allow_suffix_fallback=True,
):
    if next_stop >= len(station_stops):
        return next_stop
    stop = station_stops[next_stop]
    station = _station_name(stop["station"])
    if not _station_matches_edge(
        graph, first, second, attributes, station
    ):
        return next_stop

    waypoint_edge_id = stop.get("_route_waypoint_edge_id")
    if waypoint_edge_id is not None:
        if (
            str(attributes.get("edge_id")) == str(waypoint_edge_id)
            and (
                stop.get("_route_waypoint_anchor") is None
                or second == _route_waypoint_anchor_node(graph, stop)
            )
        ):
            return next_stop + 1
        return next_stop

    platform = stop.get("platform")
    if platform:
        if _edge_matches_platform(
            graph,
            first,
            second,
            attributes,
            station,
            platform,
            allow_suffix_fallback=allow_suffix_fallback,
        ):
            return next_stop + 1
        return next_stop

    if (
        _is_platform_end(graph, second)
        and (
            _node_station(graph, second) == station
            or _edge_station(graph, first, second, attributes) == station
        )
    ):
        return next_stop + 1
    return next_stop


def _route_stopping_node_ids(
    graph,
    route_nodes,
    route_edges,
    station_stops,
    allow_suffix_fallback=True,
):
    stop_positions = [0]
    stop_edge_indexes = [None] * len(station_stops)
    next_stop = 1
    for edge_index, (first, second, _key, attributes) in enumerate(
        route_edges
    ):
        advanced = _advance_stop(
            graph,
            first,
            second,
            attributes,
            station_stops,
            next_stop,
            allow_suffix_fallback,
        )
        if advanced != next_stop:
            stop_positions.append(edge_index + 1)
            stop_edge_indexes[advanced - 1] = edge_index
            next_stop = advanced
    if next_stop != len(station_stops):
        raise _InfeasibleRouteError(
            "Assigned route did not visit every scheduled station stop"
        )

    stopping_node_ids = []
    annotated_stops = []
    for stop_index, stop in enumerate(station_stops):
        station = _station_name(stop["station"])
        start = stop_positions[stop_index]
        if stop.get("platform") and stop_index:
            start = max(0, start - 1)
        end = (
            stop_positions[stop_index + 1]
            if stop_index + 1 < len(stop_positions)
            else len(route_nodes) - 1
        )
        reversal_start = stop_positions[stop_index]
        for node_index in range(
            max(1, reversal_start),
            min(end, len(route_nodes) - 2) + 1,
        ):
            if route_nodes[node_index - 1] == route_nodes[node_index + 1]:
                end = node_index
                break
        candidates = []
        waypoint_edge_id = stop.get("_route_waypoint_edge_id")
        if waypoint_edge_id is not None:
            if stop.get("_route_waypoint_anchor") is not None:
                anchor_node = _route_waypoint_anchor_node(graph, stop)
                candidates = [
                    node_index
                    for node_index in range(start, end + 1)
                    if route_nodes[node_index] == anchor_node
                ]
            else:
                candidates = [
                    node_index + 1
                    for node_index in range(max(0, start - 1), end)
                    if str(route_edges[node_index][3].get("edge_id"))
                    == str(waypoint_edge_id)
                ]
        else:
            for node_index in range(start, end + 1):
                node = route_nodes[node_index]
                if not _is_platform_end(graph, node):
                    continue
                adjacent_edges = [
                    edge_index
                    for edge_index in (node_index - 1, node_index)
                    if 0 <= edge_index < len(route_edges)
                ]
                if not any(
                    _station_matches_edge(
                        graph,
                        route_nodes[edge_index],
                        route_nodes[edge_index + 1],
                        route_edges[edge_index][3],
                        station,
                    )
                    for edge_index in adjacent_edges
                ):
                    continue

                platform = stop.get("platform")
                if platform and not any(
                    _edge_matches_platform(
                        graph,
                        route_nodes[edge_index],
                        route_nodes[edge_index + 1],
                        route_edges[edge_index][3],
                        station,
                        platform,
                        allow_suffix_fallback=allow_suffix_fallback,
                    )
                    for edge_index in adjacent_edges
                ):
                    continue
                candidates.append(node_index)

        if not candidates:
            if waypoint_edge_id is not None:
                raise _InfeasibleRouteError(
                    f"Pass-through at {stop['station']!r} did not reach "
                    f"edge {waypoint_edge_id!r}'s required endpoint"
                )
            raise _InfeasibleRouteError(
                f"Train stop at {stop['station']!r} has no platform-end "
                "node on its assigned route"
            )
        stopping_node_id = graph.nodes[
            route_nodes[max(candidates)]
        ].get("node_id")
        if stopping_node_id is None:
            raise ValueError(
                f"Train stop at {stop['station']!r} has a platform-end "
                "node without a node_id"
            )
        stopping_node_ids.append(stopping_node_id)
        annotated_stop = dict(stop)
        annotated_stop["stopping_node_id"] = stopping_node_id
        if (
            stop.get("_route_waypoint")
            and stop.get("_route_waypoint_edge_id") is None
        ):
            edge_index = (
                0 if stop_index == 0 else stop_edge_indexes[stop_index]
            )
            if edge_index is None:
                raise _InfeasibleRouteError(
                    f"Pass-through at {stop['station']!r} did not select "
                    "a platform track edge"
                )
            edge_id = route_edges[edge_index][3].get("edge_id")
            if edge_id is None:
                raise _InfeasibleRouteError(
                    f"Pass-through at {stop['station']!r} selected a "
                    "platform track without an edge ID"
                )
            annotated_stop["_route_waypoint_edge_id"] = str(edge_id)
        annotated_stops.append(annotated_stop)
    return stopping_node_ids, annotated_stops


# CASE-STUDY CUSTOM RULE: Southbound Arnhem Centraal-Nijmegen routes must use
# these exact station platforms to select the western track.
_ARNHEM_NIJMEGEN_VIA_STOPS = (
    {"station": "Arnhem Zuid", "platform": "1"},
    {"station": "Elst", "platform": "1"},
    {"station": "Nijmegen Lent", "platform": "2"},
)
# CASE-STUDY CUSTOM RULE: Inbound routes must traverse edge 121 on their final
# segment into Amsterdam Centraal.
_AMSTERDAM_CENTRAAL_INBOUND_REQUIRED_EDGE = "121"
# CASE-STUDY CUSTOM RULE: Centraal-origin/departure platform track constraints.
_AMSTERDAM_CENTRAAL_OUTBOUND_REQUIRED_EDGES = {
    "2": "227",
    "4": "233",
    "5": "233",
}
# CASE-STUDY CUSTOM RULE: Centraal-bound arrival platform track constraint.
_AMSTERDAM_CENTRAAL_INBOUND_REQUIRED_EDGES = {"5": "234"}
# CASE-STUDY CUSTOM RULE: Override Muiderpoort and Amstel platforms by
# direction when a route travels outbound from or inbound to Amsterdam Centraal.
_AMSTERDAM_CENTRAAL_OUTBOUND_STOP_PLATFORMS = {
    "amsterdam muiderpoort": "9",
    "amsterdam amstel": "4",
}
_AMSTERDAM_CENTRAAL_INBOUND_STOP_PLATFORMS = {
    "amsterdam muiderpoort": "8",
    "amsterdam amstel": "1",
}
# CASE-STUDY CUSTOM RULE: Terminal departures from and arrivals at
# Ede-Wageningen must use platform 4.
_EDE_WAGENINGEN_TERMINAL_PLATFORM = "4"
# CASE-STUDY CUSTOM RULE: Every Arnhem Centraal-to-Utrecht Centraal
# itinerary must use these platforms, including stations omitted from its
# timetable; omitted stations are routing-only pass-through waypoints.
_ARNHEM_UTRECHT_VIA_STOPS = (
    {"station": "Oosterbeek", "platform": "1"},
    {"station": "Wolfheze", "platform": "3"},
    {"station": "Ede-Wageningen", "platform": "3"},
    {"station": "Veenendaal-De Klomp", "platform": "1"},
    {"station": "Maarn", "platform": "1"},
)
# CASE-STUDY CUSTOM RULE: Trains 122 and 124 must pass through
# Ede-Wageningen platform 3.
_EDE_WAGENINGEN_PLATFORM_3_TRAIN_IDS = frozenset({"122", "124"})
_EDE_WAGENINGEN_PLATFORM_3 = "3"
# CASE-STUDY CUSTOM RULE: Routes in running-time group 22 must pass through
# Arnhem Velperpoort platform 1.
_ARNHEM_VELPERPOORT_PLATFORM_1_TRAIN_IDS = frozenset({
    "20024",
    "20026",
    "20028",
})
_ARNHEM_VELPERPOORT_PLATFORM_1 = "1"
# CASE-STUDY CUSTOM RULE: Trains 2761, 2767, and 2769 must use Utrecht
# Centraal platform 18, overriding their GTFS platform.
_UTRECHT_CENTRAAL_PLATFORM_18_TRAIN_IDS = frozenset({
    "2761",
    "2767",
    "2769",
})
# CASE-STUDY CUSTOM RULE: ICE trains use a timed Zevenaar pass-through;
# Amsterdam-bound trains must use platform 2.
_ICE_ZEVENAAR_TRAIN_IDS = frozenset({"122", "124", "129"})
_ICE_ZEVENAAR_PASS_THROUGH_EDGE_ID = "517"
_ICE_ZEVENAAR_AMSTERDAM_PLATFORM = "2"
_ALTERNATE_ARNHEM_CENTRAAL_PLATFORM_RULES = (
    (("arnhem zuid", "2"), ("arnhem velperpoort", "2"), "3"),
    (("arnhem zuid", "2"), None, "4a"),
    (("arnhem velperpoort", "1"), None, "4b"),
    (("arnhem velperpoort", "1"), ("arnhem zuid", "1"), "6a"),
    (("oosterbeek", "2"), ("arnhem zuid", "1"), "7"),
    (("oosterbeek", "2"), ("arnhem velperpoort", "2"), "8"),
    (("oosterbeek", "2"), None, "9"),
    (("arnhem velperpoort", "1"), ("oosterbeek", "1"), "10"),
    (("arnhem zuid", "2"), ("oosterbeek", "2"), "11"),
)


def _apply_amsterdam_centraal_platform_rules(station_stops):
    stops = [dict(stop) for stop in station_stops]
    central_indices = [
        index
        for index, stop in enumerate(stops)
        if not stop.get("_scheduled_pass_through")
        if _station_name(stop.get("station")) == "amsterdam centraal"
    ]
    for index, stop in enumerate(stops):
        if stop.get("_scheduled_pass_through"):
            continue
        platform_assignments = _platform_assignments_by_central_direction(
            index, central_indices
        )
        forced_platform = platform_assignments.get(
            _station_name(stop.get("station"))
        )
        if forced_platform is not None:
            stop["platform"] = forced_platform
    return stops


def _apply_ede_wageningen_terminal_platform_rule(station_stops):
    stops = [dict(stop) for stop in station_stops]
    if not stops:
        return stops
    if (
        not stops[0].get("_scheduled_pass_through")
        and _station_name(stops[0].get("station")) == "ede-wageningen"
    ):
        stops[0]["platform"] = _EDE_WAGENINGEN_TERMINAL_PLATFORM
    if (
        not stops[-1].get("_scheduled_pass_through")
        and _station_name(stops[-1].get("station")) == "ede-wageningen"
    ):
        stops[-1]["platform"] = _EDE_WAGENINGEN_TERMINAL_PLATFORM
    return stops


def _apply_train_specific_platform_rules(train_id, station_stops):
    stops = [dict(stop) for stop in station_stops]
    if str(train_id) not in _UTRECHT_CENTRAAL_PLATFORM_18_TRAIN_IDS:
        return stops
    for stop in stops:
        if (
            not stop.get("_scheduled_pass_through")
            and _station_name(stop.get("station")) == "utrecht centraal"
        ):
            stop["platform"] = "18"
    return stops


def _apply_alternate_arnhem_centraal_platform_rules(station_stops):
    stops = [dict(stop) for stop in station_stops]
    context_stops = _route_stops_with_arnhem_nijmegen_waypoints(stops)
    for index, stop in enumerate(context_stops):
        if (
            stop.get("_scheduled_pass_through")
            or _station_name(stop.get("station")) != "arnhem centraal"
        ):
            continue
        previous = (
            (
                _station_name(context_stops[index - 1].get("station")),
                str(context_stops[index - 1].get("platform") or "").strip(),
            )
            if index > 0
            else None
        )
        following = (
            (
                _station_name(context_stops[index + 1].get("station")),
                str(context_stops[index + 1].get("platform") or "").strip(),
            )
            if index + 1 < len(context_stops)
            else None
        )
        for previous_context, following_context, platform in (
            _ALTERNATE_ARNHEM_CENTRAAL_PLATFORM_RULES
        ):
            if (
                previous == previous_context
                and following == following_context
            ):
                stop["platform"] = platform
                break
    return stops


def _amsterdam_centraal_platform_edge_segments(station_stops):
    station_names = [
        _station_name(stop.get("station"))
        for stop in station_stops
    ]
    required_segments = []
    for index, station in enumerate(station_names):
        if station != "amsterdam centraal":
            continue
        platform = _platform_group(
            station_stops[index].get("platform")
        )
        if index + 1 < len(station_stops):
            edge_id = _AMSTERDAM_CENTRAAL_OUTBOUND_REQUIRED_EDGES.get(
                platform
            )
            if edge_id:
                required_segments.append((edge_id, index, index + 1))
        if index:
            edge_id = _AMSTERDAM_CENTRAAL_INBOUND_REQUIRED_EDGES.get(
                platform
            )
            if edge_id:
                required_segments.append((edge_id, index - 1, index))
    return tuple(required_segments)


def _platform_assignments_by_central_direction(
    stop_index,
    central_indices,
):
    previous_central = [
        index for index in central_indices if index < stop_index
    ]
    next_central = [
        index for index in central_indices if index > stop_index
    ]
    if previous_central and next_central:
        if stop_index - previous_central[-1] <= next_central[0] - stop_index:
            return _AMSTERDAM_CENTRAAL_OUTBOUND_STOP_PLATFORMS
        return _AMSTERDAM_CENTRAAL_INBOUND_STOP_PLATFORMS
    if previous_central:
        return _AMSTERDAM_CENTRAAL_OUTBOUND_STOP_PLATFORMS
    if next_central:
        return _AMSTERDAM_CENTRAAL_INBOUND_STOP_PLATFORMS
    return {}


def _route_stops_with_amsterdam_centraal_waypoints(station_stops):
    station_names = [
        _station_name(stop.get("station"))
        for stop in station_stops
    ]
    insertions = {}
    for central_index, station in enumerate(station_names):
        if (
            station != "amsterdam centraal"
            or station_stops[central_index].get("_scheduled_pass_through")
        ):
            continue
        previous_central = next(
            (
                index
                for index in range(central_index - 1, -1, -1)
                if station_names[index] == "amsterdam centraal"
            ),
            -1,
        )
        inbound_stations = station_names[
            previous_central + 1:central_index
        ]
        if (
            previous_central + 1 < central_index
            and "amsterdam muiderpoort" not in inbound_stations
        ):
            insertions.setdefault(central_index, []).append({
                "station": "Amsterdam Muiderpoort",
                "platform": "8",
                "_route_waypoint": True,
            })

        next_central = next(
            (
                index
                for index in range(central_index + 1, len(station_names))
                if station_names[index] == "amsterdam centraal"
            ),
            len(station_names),
        )
        outbound_stations = station_names[
            central_index + 1:next_central
        ]
        if (
            central_index + 1 < next_central
            and "amsterdam muiderpoort" not in outbound_stations
        ):
            insertions.setdefault(central_index + 1, []).append({
                "station": "Amsterdam Muiderpoort",
                "platform": "9",
                "_route_waypoint": True,
            })

    routed_stops = []
    for index, stop in enumerate(station_stops):
        routed_stops.extend(insertions.get(index, ()))
        routed_stops.append(stop)
    return routed_stops


def _amsterdam_centraal_platform_constraints(station_stops):
    station_names = [
        _station_name(stop.get("station"))
        for stop in station_stops
    ]
    if station_names and station_names[0] == "amsterdam centraal":
        return _AMSTERDAM_CENTRAAL_OUTBOUND_STOP_PLATFORMS
    if station_names and station_names[-1] == "amsterdam centraal":
        return _AMSTERDAM_CENTRAAL_INBOUND_STOP_PLATFORMS
    return {}


def _route_stops_with_arnhem_nijmegen_waypoints(station_stops):
    routed_stops = []
    index = 0
    while index < len(station_stops):
        routed_stops.append(station_stops[index])
        if (
            station_stops[index].get("_scheduled_pass_through")
            or _station_name(station_stops[index].get("station"))
            != "arnhem centraal"
        ):
            index += 1
            continue

        destination_index = next(
            (
                stop_index
                for stop_index in range(index + 1, len(station_stops))
                if _station_name(
                    station_stops[stop_index].get("station")
                ) == "nijmegen"
            ),
            None,
        )
        if destination_index is None:
            index += 1
            continue

        intermediate_stops = station_stops[index + 1:destination_index]
        existing_positions = []
        last_position = -1
        for waypoint in _ARNHEM_NIJMEGEN_VIA_STOPS:
            position = next(
                (
                    stop_index
                    for stop_index in range(
                        last_position + 1, len(intermediate_stops)
                    )
                    if (
                        _station_name(
                            intermediate_stops[stop_index].get("station")
                        )
                        == _station_name(waypoint["station"])
                        and str(
                            intermediate_stops[stop_index].get("platform")
                            or ""
                        ).strip() == waypoint["platform"]
                    )
                ),
                None,
            )
            existing_positions.append(position)
            if position is not None:
                last_position = position

        insertions = {}
        for waypoint_index, waypoint in enumerate(
            _ARNHEM_NIJMEGEN_VIA_STOPS
        ):
            if existing_positions[waypoint_index] is not None:
                continue
            next_position = next(
                (
                    position
                    for position in existing_positions[waypoint_index + 1:]
                    if position is not None
                ),
                None,
            )
            previous_position = next(
                (
                    position
                    for position in reversed(
                        existing_positions[:waypoint_index]
                    )
                    if position is not None
                ),
                None,
            )
            boundary = (
                next_position
                if next_position is not None
                else previous_position + 1
                if previous_position is not None
                else 0
            )
            insertions.setdefault(boundary, []).append({
                **waypoint,
                "_route_waypoint": True,
            })

        for boundary in range(len(intermediate_stops) + 1):
            routed_stops.extend(insertions.get(boundary, ()))
            if boundary < len(intermediate_stops):
                routed_stops.append(intermediate_stops[boundary])
        routed_stops.append(station_stops[destination_index])
        index = destination_index + 1

    return routed_stops


def _route_stops_with_arnhem_utrecht_waypoints(station_stops):
    """Force the case-study via stations between Arnhem and Utrecht."""
    stops = [dict(stop) for stop in station_stops]
    routed_stops = []
    index = 0

    while index < len(stops):
        routed_stops.append(stops[index])
        if (
            _station_name(stops[index].get("station"))
            != "arnhem centraal"
        ):
            index += 1
            continue

        destination_index = next(
            (
                stop_index
                for stop_index in range(index + 1, len(stops))
                if _station_name(stops[stop_index].get("station"))
                == "utrecht centraal"
            ),
            None,
        )
        if destination_index is None:
            index += 1
            continue

        intermediate_stops = stops[index + 1:destination_index]
        selected_positions = []
        previous_position = -1
        for waypoint in _ARNHEM_UTRECHT_VIA_STOPS:
            station_key = _station_name(waypoint["station"])
            matches = [
                stop_index
                for stop_index, stop in enumerate(intermediate_stops)
                if _station_name(stop.get("station")) == station_key
            ]
            for stop_index in matches:
                intermediate_stops[stop_index]["platform"] = (
                    waypoint["platform"]
                )
            selected_position = next(
                (
                    stop_index
                    for stop_index in matches
                    if stop_index > previous_position
                ),
                None,
            )
            selected_positions.append(selected_position)
            if selected_position is not None:
                previous_position = selected_position

        insertions = {}
        for waypoint_index, waypoint in enumerate(
            _ARNHEM_UTRECHT_VIA_STOPS
        ):
            if selected_positions[waypoint_index] is not None:
                continue
            next_position = next(
                (
                    position
                    for position in selected_positions[waypoint_index + 1:]
                    if position is not None
                ),
                None,
            )
            previous_position = next(
                (
                    position
                    for position in reversed(
                        selected_positions[:waypoint_index]
                    )
                    if position is not None
                ),
                None,
            )
            boundary = (
                next_position
                if next_position is not None
                else previous_position + 1
                if previous_position is not None
                else 0
            )
            insertions.setdefault(boundary, []).append({
                **waypoint,
                "_route_waypoint": True,
            })

        for boundary in range(len(intermediate_stops) + 1):
            routed_stops.extend(insertions.get(boundary, ()))
            if boundary < len(intermediate_stops):
                routed_stops.append(intermediate_stops[boundary])
        routed_stops.append(stops[destination_index])
        index = destination_index + 1

    return routed_stops


def _route_stops_with_train_specific_waypoints(train_id, station_stops):
    stops = [dict(stop) for stop in station_stops]
    train_id = str(train_id)
    if train_id in _ARNHEM_VELPERPOORT_PLATFORM_1_TRAIN_IDS:
        station_names = [
            _station_name(stop.get("station"))
            for stop in stops
        ]
        if not any(
            station == "arnhem velperpoort"
            and str(stops[index].get("platform") or "").strip()
            == _ARNHEM_VELPERPOORT_PLATFORM_1
            for index, station in enumerate(station_names)
        ):
            waypoint_index = next(
                (
                    index
                    for index, station in enumerate(station_names)
                    if station == "arnhem velperpoort"
                ),
                None,
            )
            if waypoint_index is None:
                waypoint_index = next(
                    (
                        index
                        for index, station in enumerate(station_names)
                        if station == "arnhem centraal"
                    ),
                    None,
                )
            if waypoint_index is None:
                raise ValueError(
                    f"Train {train_id!r} must pass through Arnhem "
                    "Velperpoort platform 1, but its route has no "
                    "Velperpoort or Arnhem Centraal stop to anchor the "
                    "waypoint"
                )
            stops.insert(waypoint_index, {
                "station": "Arnhem Velperpoort",
                "platform": _ARNHEM_VELPERPOORT_PLATFORM_1,
                "_route_waypoint": True,
            })

    if train_id not in _EDE_WAGENINGEN_PLATFORM_3_TRAIN_IDS:
        return stops

    station_names = [
        _station_name(stop.get("station"))
        for stop in stops
    ]
    ede_indices = [
        index
        for index, station in enumerate(station_names)
        if station == "ede-wageningen"
    ]
    if ede_indices:
        for index in ede_indices:
            if not stops[index].get("_scheduled_pass_through"):
                stops[index]["platform"] = _EDE_WAGENINGEN_PLATFORM_3
        return stops

    utrecht_index = next(
        (
            index
            for index, station in enumerate(station_names)
            if station == "utrecht centraal"
        ),
        None,
    )
    if utrecht_index is None or not any(
        station == "arnhem centraal"
        for station in station_names[:utrecht_index]
    ):
        return stops

    stops.insert(utrecht_index, {
        "station": "Ede-Wageningen",
        "platform": _EDE_WAGENINGEN_PLATFORM_3,
        "_route_waypoint": True,
    })
    return stops


def _shift_scheduled_time(value, offset_seconds, train_id):
    if not value:
        raise ValueError(
            f"ICE train {train_id!r} has no scheduled Arnhem time"
        )
    try:
        hours, minutes, seconds = map(int, value.split(":"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            f"ICE train {train_id!r} has invalid scheduled time {value!r}"
        ) from error
    if not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(
            f"ICE train {train_id!r} has invalid scheduled time {value!r}"
        )
    total_seconds = hours * 3600 + minutes * 60 + seconds + offset_seconds
    if total_seconds < 0:
        raise ValueError(
            f"ICE train {train_id!r} pass-through time would be negative"
        )
    shifted_hours, remaining_seconds = divmod(total_seconds, 3600)
    shifted_minutes, shifted_seconds = divmod(remaining_seconds, 60)
    return (
        f"{shifted_hours:02d}:{shifted_minutes:02d}:"
        f"{shifted_seconds:02d}"
    )


def _route_stops_with_ice_zevenaar_pass_through(train_id, station_stops):
    stops = [dict(stop) for stop in station_stops]
    if str(train_id) not in _ICE_ZEVENAAR_TRAIN_IDS:
        return stops

    station_names = [
        _station_name(stop.get("station"))
        for stop in stops
    ]
    if not {
        "amsterdam centraal",
        "amsterdam zuid",
    }.intersection(station_names):
        return stops
    outbound_pairs = [
        index
        for index in range(len(station_names) - 1)
        if station_names[index:index + 2]
        == ["utrecht centraal", "arnhem centraal"]
    ]
    inbound_pairs = [
        index
        for index in range(len(station_names) - 1)
        if station_names[index:index + 2]
        == ["arnhem centraal", "utrecht centraal"]
    ]
    if len(outbound_pairs) + len(inbound_pairs) != 1:
        raise ValueError(
            f"ICE train {train_id!r} must contain exactly one "
            "Utrecht Centraal-Arnhem Centraal direction pair"
        )

    if outbound_pairs:
        arnhem_index = outbound_pairs[0] + 1
        pass_through_time = _shift_scheduled_time(
            stops[arnhem_index].get("departure_time"),
            10 * 60,
            train_id,
        )
        insertion_index = arnhem_index + 1
        pass_through_platform = None
    else:
        arnhem_index = inbound_pairs[0]
        pass_through_time = _shift_scheduled_time(
            stops[arnhem_index].get("arrival_time"),
            -10 * 60,
            train_id,
        )
        insertion_index = arnhem_index
        pass_through_platform = _ICE_ZEVENAAR_AMSTERDAM_PLATFORM

    waypoint = {
        "station": "Zevenaar",
        "platform": pass_through_platform,
        "_route_waypoint": True,
        "pass_through_time": pass_through_time,
    }
    if pass_through_platform is None:
        waypoint["_route_waypoint_edge_id"] = (
            _ICE_ZEVENAAR_PASS_THROUGH_EDGE_ID
        )
        waypoint["_route_waypoint_anchor"] = "east"
    stops.insert(insertion_index, waypoint)
    return stops


def _remove_route_waypoints(assignment):
    assignment["pass_through_stops"] = [
        {
            "station": stop["station"],
            "event_type": "pass_through",
            "event_time": stop.get("pass_through_time"),
            "earliest_time": stop.get("pass_through_earliest_time"),
            "latest_time": stop.get("pass_through_latest_time"),
            "platform": stop.get("platform"),
            "edge_id": str(stop["_route_waypoint_edge_id"]),
            "node_id": stop["stopping_node_id"],
        }
        for stop in assignment["station_stops"]
        if stop.get("_route_waypoint")
    ]
    keep_indices = [
        index
        for index, stop in enumerate(assignment["station_stops"])
        if not stop.get("_route_waypoint")
    ]
    assignment["station_stops"] = [
        assignment["station_stops"][index]
        for index in keep_indices
    ]
    assignment["stopping_node_ids"] = [
        assignment["stopping_node_ids"][index]
        for index in keep_indices
    ]
    return assignment


# CASE-STUDY CUSTOM RULE: Require edge 121 on the final inbound segment to
# Amsterdam Centraal, regardless of which stations are scheduled en route.
def _amsterdam_centraal_edge_segments(station_stops):
    station_names = [
        _station_name(stop.get("station"))
        for stop in station_stops
    ]
    if (
        len(station_names) < 2
        or station_names[-1] != "amsterdam centraal"
    ):
        return ()
    return ((
        _AMSTERDAM_CENTRAAL_INBOUND_REQUIRED_EDGE,
        len(station_names) - 2,
        len(station_names) - 1,
    ),)


def _route_waypoint_edge_segments(station_stops):
    required_segments = []
    for index, stop in enumerate(station_stops):
        edge_id = stop.get("_route_waypoint_edge_id")
        if edge_id is None:
            continue
        if index:
            start_index, end_index = index - 1, index
        elif index + 1 < len(station_stops):
            start_index, end_index = index, index + 1
        else:
            raise ValueError(
                f"Pass-through at {stop['station']!r} has no adjacent "
                "scheduled station"
            )
        required_segments.append((str(edge_id), start_index, end_index))
    return tuple(required_segments)


def _required_edge_ids_for_timetable_route(
    route,
    required_edge_sequences,
):
    station_stops = route["station_stops"]
    required_edge_ids = tuple(
        str(edge_id) for edge_id in route.get("required_edge_ids", ())
    )
    fallback_edge_ids = (
        ()
        if any(stop.get("platform") for stop in station_stops)
        else required_edge_sequences.get(
            route.get("required_edge_route_id", str(route["train_id"])),
            (),
        )
    )
    return required_edge_ids + tuple(
        str(edge_id) for edge_id in fallback_edge_ids
    )


def _shortest_route_for_stops(
    network_graph,
    station_stops,
    minimum_junction_angle=90.0,
    train_id="<unknown>",
    required_edge_ids=(),
    failure_diagnostic=None,
    allow_suffix_fallback=True,
    required_edge_segments=(),
    platform_constraints=None,
    excluded_edge_ids=(),
):
    """Prefer unplatformed paths, fewer reversals, fewer switch visits,
    fewer diverging switch movements, then length."""
    if len(station_stops) < 2:
        raise ValueError(f"Train {train_id!r} needs at least two stations")
    if not 0.0 <= minimum_junction_angle < 180.0:
        raise ValueError(
            "minimum_junction_angle must be between 0 and 180"
        )
    stations = [_station_name(stop.get("station")) for stop in station_stops]
    if any(station is None for station in stations):
        raise ValueError(
            f"Train {train_id!r} has a station stop with no station name"
        )

    required_edge_ids = tuple(str(edge_id) for edge_id in required_edge_ids)
    excluded_edge_ids = frozenset(
        str(edge_id) for edge_id in excluded_edge_ids
    )
    platform_constraints = platform_constraints or {}
    required_edge_segments = tuple(
        (str(edge_id), start_index, end_index)
        for edge_id, start_index, end_index in required_edge_segments
    )
    required_edge_segment_mask = (
        (1 << len(required_edge_segments)) - 1
    )
    if not any(stop.get("platform") for stop in station_stops):
        if not required_edge_ids:
            raise _InfeasibleRouteError(
                f"Train {train_id!r} has no scheduled platforms and no "
                "required-edge fallback"
            )

    platform_edge_records = (
        list(_all_edge_records(network_graph))
        if any(stop.get("platform") for stop in station_stops)
        else []
    )
    for stop in station_stops:
        platform = stop.get("platform")
        if not platform:
            continue
        station = _station_name(stop["station"])
        if any(
            _station_matches_edge(
                network_graph, first, second, attributes, station
            )
            and _edge_matches_platform(
                network_graph,
                first,
                second,
                attributes,
                station,
                platform,
                allow_suffix_fallback=allow_suffix_fallback,
            )
            for first, second, _key, attributes in platform_edge_records
        ):
            continue
        raise _InfeasibleRouteError(
            f"Train {train_id!r} requests platform {platform!r} at "
            f"{stop['station']!r}, but the network graph has no "
            "matching platform track"
        )

    if station_stops[0].get("_route_waypoint_edge_id") is not None:
        start = _route_waypoint_anchor_node(
            network_graph, station_stops[0]
        )
        oriented_starts = [
            (start, next_node, key, attributes)
            for next_node in network_graph.neighbors(start)
            for key, attributes in _edge_records(
                network_graph, start, next_node
            )
        ]
    elif station_stops[0].get("platform"):
        oriented_starts = []
        for first, second, key, attributes in platform_edge_records:
            if not _station_matches_edge(
                network_graph,
                first,
                second,
                attributes,
                stations[0],
            ):
                continue
            if _edge_matches_platform(
                network_graph,
                first,
                second,
                attributes,
                stations[0],
                station_stops[0]["platform"],
                allow_suffix_fallback=allow_suffix_fallback,
            ):
                oriented_starts.extend((
                    (first, second, key, attributes),
                    (second, first, key, attributes),
                ))
        if not oriented_starts:
            raise _InfeasibleRouteError(
                f"Train {train_id!r} requests platform "
                f"{station_stops[0]['platform']!r} at "
                f"{station_stops[0]['station']!r}, but the network graph "
                "has no matching platform track"
            )
    else:
        start_nodes = [
            node for node in network_graph
            if _node_station(network_graph, node) == stations[0]
            and _is_platform_end(network_graph, node)
        ]
        if not start_nodes:
            raise _InfeasibleRouteError(
                f"Train {train_id!r} starts at {station_stops[0]['station']!r}, "
                "but the network graph has no platform-end node there"
            )
        oriented_starts = [
            (start, next_node, key, attributes)
            for start in start_nodes
            for next_node in network_graph.neighbors(start)
            for key, attributes in _edge_records(
                network_graph, start, next_node
            )
        ]

    queue = []
    best = {}
    previous_states = {}
    initial_edges = {}
    counter = 0
    blocked_transitions = {
        "immediate_backtrack": 0,
        "future_stop_platform_order": 0,
        "directional_platform": 0,
        "required_edge_order": 0,
        "junction_angle": 0,
    }
    blocked_angle_node_ids = set()
    for first, second, key, attributes in oriented_starts:
        edge_id = attributes.get("edge_id")
        if edge_id is None or str(edge_id) in excluded_edge_ids:
            continue
        if not _edge_matches_directional_platforms(
            network_graph,
            first,
            second,
            attributes,
            platform_constraints,
        ):
            blocked_transitions["directional_platform"] += 1
            continue
        required_progress = _required_edge_progress(
            edge_id, required_edge_ids, 0
        )
        if required_progress is None:
            blocked_transitions["required_edge_order"] += 1
            continue
        segment_progress = _required_edge_segment_progress(
            edge_id,
            required_edge_segments,
            1,
            0,
        )
        state = (
            first,
            second,
            key,
            1,
            required_progress,
            segment_progress,
        )
        edge_station = _edge_station(
            network_graph, first, second, attributes
        )
        initial_cost = (
            int(
                _edge_has_platform_assignment(attributes)
                and edge_station
                not in _active_stop_stations(stations, 1)
            ),
            0,
            0,
            0,
            _edge_length(first, second, attributes),
        )
        if initial_cost < best.get(
            state, (math.inf, math.inf, math.inf, math.inf, math.inf)
        ):
            best[state] = initial_cost
            initial_edges[state] = (
                first,
                second,
                key,
                attributes,
            )
            heapq.heappush(queue, (initial_cost, counter, state))
            counter += 1

    final_state = None
    while queue:
        cost, _, state = heapq.heappop(queue)
        if cost != best.get(state):
            continue
        (
            previous,
            current,
            incoming_key,
            next_stop,
            next_required,
            next_required_segment_mask,
        ) = state
        if (
            next_stop == len(station_stops)
            and next_required == len(required_edge_ids)
            and next_required_segment_mask
            == required_edge_segment_mask
        ):
            final_state = state
            break
        incoming_attributes = (
            network_graph[previous][current][incoming_key]
            if network_graph.is_multigraph()
            else network_graph[previous][current]
        )
        active_stop_stations = _active_stop_stations(
            stations, next_stop
        )

        for next_node in network_graph.neighbors(current):
            if next_node == previous and not _is_platform_end(
                network_graph, current
            ):
                blocked_transitions["immediate_backtrack"] += 1
                continue
            for key, attributes in _edge_records(
                network_graph, current, next_node
            ):
                edge_id = attributes.get("edge_id")
                if edge_id is None or str(edge_id) in excluded_edge_ids:
                    continue
                edge_station = _edge_station(
                    network_graph, current, next_node, attributes
                )
                if not _edge_matches_directional_platforms(
                    network_graph,
                    current,
                    next_node,
                    attributes,
                    platform_constraints,
                ):
                    blocked_transitions["directional_platform"] += 1
                    continue
                if next_stop < len(station_stops):
                    target_station = stations[next_stop]
                    if (
                        edge_station in stations[next_stop + 1:]
                        and edge_station != target_station
                    ):
                        future_stop = next(
                            stop for stop in station_stops[next_stop + 1:]
                            if _station_name(stop["station"]) == edge_station
                        )
                        if (
                            future_stop.get("platform")
                            and _edge_matches_platform(
                                network_graph,
                                current,
                                next_node,
                                attributes,
                                edge_station,
                                future_stop["platform"],
                                allow_suffix_fallback=allow_suffix_fallback,
                            )
                        ):
                            blocked_transitions[
                                "future_stop_platform_order"
                            ] += 1
                            continue

                required_progress = _required_edge_progress(
                    edge_id,
                    required_edge_ids,
                    next_required,
                )
                if required_progress is None:
                    blocked_transitions["required_edge_order"] += 1
                    continue
                new_stop = _advance_stop(
                    network_graph,
                    current,
                    next_node,
                    attributes,
                    station_stops,
                    next_stop,
                    allow_suffix_fallback,
                )
                required_segment_progress = (
                    _required_edge_segment_progress(
                        edge_id,
                        required_edge_segments,
                        next_stop,
                        next_required_segment_mask,
                    )
                )

                station_context = _station_context(
                    network_graph,
                    previous,
                    current,
                    incoming_attributes,
                    next_node,
                    attributes,
                )
                if (
                    network_graph.degree(current) > 2
                    and not station_context.intersection(
                        active_stop_stations
                    )
                    and _junction_angle(
                        incoming_attributes, current, attributes
                    ) <= minimum_junction_angle
                ):
                    blocked_transitions["junction_angle"] += 1
                    blocked_angle_node_ids.add(
                        _diagnostic_node_id(network_graph, current)
                    )
                    continue

                platform_penalty = int(
                    _edge_has_platform_assignment(attributes)
                    and edge_station not in active_stop_stations
                )
                switch_crossing_penalty = int(
                    _is_switch_or_crossing(network_graph, current)
                    and not station_context.intersection(
                        active_stop_stations
                    )
                )
                switch_movement_penalty = int(
                    switch_crossing_penalty
                    and _switch_movement_penalty(
                        network_graph,
                        previous,
                        current,
                        incoming_key,
                        incoming_attributes,
                        attributes,
                    )
                )
                reversal_penalty = int(
                    next_node == previous
                    and edge_id == incoming_attributes.get("edge_id")
                )
                new_cost = (
                    cost[0] + platform_penalty,
                    cost[1] + reversal_penalty,
                    cost[2] + switch_crossing_penalty,
                    cost[3] + switch_movement_penalty,
                    cost[4] + _edge_length(
                        current, next_node, attributes
                    ),
                )
                new_state = (
                    current,
                    next_node,
                    key,
                    new_stop,
                    required_progress,
                    required_segment_progress,
                )
                if new_cost < best.get(
                    new_state,
                    (math.inf, math.inf, math.inf, math.inf, math.inf),
                ):
                    best[new_state] = new_cost
                    previous_states[new_state] = (
                        state,
                        (
                            current,
                            next_node,
                            key,
                            attributes,
                        ),
                    )
                    heapq.heappush(queue, (new_cost, counter, new_state))
                    counter += 1

    if final_state is None:
        if failure_diagnostic is not None:
            if best:
                furthest_stop_count = max(state[3] for state in best)
                furthest_states = [
                    state
                    for state in best
                    if state[3] == furthest_stop_count
                ]
                frontier_state = min(
                    furthest_states,
                    key=lambda state: best[state],
                )
                frontier_path = _state_path_to(
                    frontier_state, previous_states
                )
                frontier_nodes = [
                    frontier_path[0][0],
                    frontier_path[0][1],
                ]
                frontier_edges = [initial_edges[frontier_path[0]]]
                for path_state in frontier_path[1:]:
                    frontier_nodes.append(path_state[1])
                    frontier_edges.append(
                        previous_states[path_state][1]
                    )
                previous_node, current_node, incoming_key = (
                    frontier_state[:3]
                )
                incoming_attributes = (
                    network_graph[previous_node][current_node][incoming_key]
                    if network_graph.is_multigraph()
                    else network_graph[previous_node][current_node]
                )
                next_stop = (
                    station_stops[furthest_stop_count]
                    if furthest_stop_count < len(station_stops)
                    else None
                )
                last_stop = (
                    station_stops[furthest_stop_count - 1]
                    if furthest_stop_count
                    else None
                )
                frontier_node_ids = sorted(
                    {
                        str(_diagnostic_node_id(network_graph, state[1]))
                        for state in furthest_states
                    }
                )
                failure_diagnostic.update({
                    "failure_kind": "no_feasible_route",
                    "furthest_stop_count": furthest_stop_count,
                    "last_reached_stop": last_stop,
                    "next_stop": next_stop,
                    "frontier_node_id": _diagnostic_node_id(
                        network_graph, current_node
                    ),
                    "frontier_station": network_graph.nodes[
                        current_node
                    ].get("station"),
                    "frontier_previous_node_id": _diagnostic_node_id(
                        network_graph, previous_node
                    ),
                    "frontier_incoming_edge_id": incoming_attributes.get(
                        "edge_id"
                    ),
                    "frontier_state_count": len(furthest_states),
                    "frontier_node_ids": frontier_node_ids,
                    "frontier_path_node_ids": [
                        _diagnostic_node_id(network_graph, node)
                        for node in frontier_nodes
                    ],
                    "frontier_path_edge_ids": [
                        attributes.get("edge_id")
                        for _first, _second, _key, attributes
                        in frontier_edges
                    ],
                    "blocked_transitions": blocked_transitions,
                    "blocked_angle_node_ids": sorted(
                        blocked_angle_node_ids, key=str
                    ),
                })
            else:
                failure_diagnostic.update({
                    "failure_kind": "no_feasible_route",
                    "furthest_stop_count": 0,
                    "last_reached_stop": None,
                    "next_stop": station_stops[0],
                    "frontier_node_id": None,
                    "frontier_station": None,
                    "frontier_previous_node_id": None,
                    "frontier_incoming_edge_id": None,
                    "frontier_state_count": 0,
                    "frontier_node_ids": [],
                    "frontier_path_node_ids": [],
                    "frontier_path_edge_ids": [],
                    "blocked_transitions": blocked_transitions,
                    "blocked_angle_node_ids": sorted(
                        blocked_angle_node_ids, key=str
                    ),
                })
        segment_requirements = [
            (
                edge_id,
                station_stops[start_index]["station"],
                station_stops[end_index]["station"],
            )
            for edge_id, start_index, end_index
            in required_edge_segments
        ]
        segment_detail = (
            f" and required edge segments {segment_requirements!r}"
            if segment_requirements
            else ""
        )
        platform_detail = (
            f" and directional platform constraints "
            f"{platform_constraints!r}"
            if platform_constraints
            else ""
        )
        raise _InfeasibleRouteError(
            f"No feasible route for train {train_id!r} follows its station "
            f"sequence and required edges{segment_detail}{platform_detail}: "
            f"{station_stops!r}"
        )

    state_path = _state_path_to(final_state, previous_states)
    route_nodes = [state_path[0][0], state_path[0][1]]
    route_edges = [initial_edges[state_path[0]]]
    for route_state in state_path[1:]:
        route_nodes.append(route_state[1])
        route_edges.append(previous_states[route_state][1])

    stopping_node_ids, annotated_stops = _route_stopping_node_ids(
        network_graph,
        route_nodes,
        route_edges,
        station_stops,
        allow_suffix_fallback,
    )
    node_records = [
        {
            "node_id": network_graph.nodes[node].get("node_id"),
            "station": network_graph.nodes[node].get("station"),
        }
        for node in route_nodes
    ]
    return {
        "nodes": node_records,
        "node_ids": [record["node_id"] for record in node_records],
        "edge_ids": [
            attributes["edge_id"]
            for _first, _second, _key, attributes in route_edges
        ],
        "length_meters": best[final_state][4],
        "routing_objective": {
            "platform_track_penalties": best[final_state][0],
            "immediate_reversals": best[final_state][1],
            "switch_crossing_penalties": best[final_state][2],
            "switch_movement_penalties": best[final_state][3],
            "distance_meters": best[final_state][4],
        },
        "station_stops": annotated_stops,
        "stopping_node_ids": stopping_node_ids,
    }


def shortest_route_for_stops(
    network_graph,
    station_stops,
    minimum_junction_angle=90.0,
    train_id="<unknown>",
    required_edge_ids=(),
    failure_diagnostic=None,
    required_edge_segments=(),
    platform_constraints=None,
    excluded_edge_ids=(),
):
    """Prefer exact platforms and retry by base platform number if needed."""
    if not any(stop.get("platform") for stop in station_stops):
        assignment = _shortest_route_for_stops(
            network_graph,
            station_stops,
            minimum_junction_angle,
            train_id,
            required_edge_ids,
            failure_diagnostic,
            allow_suffix_fallback=False,
            required_edge_segments=required_edge_segments,
            platform_constraints=platform_constraints,
            excluded_edge_ids=excluded_edge_ids,
        )
        assignment["used_platform_suffix_fallback"] = False
        return assignment

    exact_failure = {}
    try:
        assignment = _shortest_route_for_stops(
            network_graph,
            station_stops,
            minimum_junction_angle,
            train_id,
            required_edge_ids,
            exact_failure,
            allow_suffix_fallback=False,
            required_edge_segments=required_edge_segments,
            platform_constraints=platform_constraints,
            excluded_edge_ids=excluded_edge_ids,
        )
        assignment["used_platform_suffix_fallback"] = False
        return assignment
    except _InfeasibleRouteError:
        suffix_failure = {}
        try:
            assignment = _shortest_route_for_stops(
                network_graph,
                station_stops,
                minimum_junction_angle,
                train_id,
                required_edge_ids,
                suffix_failure,
                allow_suffix_fallback=True,
                required_edge_segments=required_edge_segments,
                platform_constraints=platform_constraints,
                excluded_edge_ids=excluded_edge_ids,
            )
            assignment["used_platform_suffix_fallback"] = True
            return assignment
        except _InfeasibleRouteError:
            if failure_diagnostic is not None:
                failure_diagnostic.update(
                    suffix_failure or exact_failure
                )
            raise


def _shortest_timetable_route(
    network_graph,
    station_stops,
    minimum_junction_angle,
    train_id,
    required_edge_ids,
    failure_diagnostic=None,
    fallback_station_stops=None,
    excluded_edge_ids=(),
):
    stop_candidates = [station_stops]
    if (
        fallback_station_stops is not None
        and any(stop.get("_route_waypoint") for stop in station_stops)
    ):
        stop_candidates.append(fallback_station_stops)

    final_error = None
    final_failure = {}
    for candidate_index, candidate_stops in enumerate(stop_candidates):
        platform_constraints = (
            _amsterdam_centraal_platform_constraints(candidate_stops)
        )
        required_edge_segments = _amsterdam_centraal_edge_segments(
            candidate_stops
        ) + _route_waypoint_edge_segments(candidate_stops)
        optional_edge_segments = (
            _amsterdam_centraal_platform_edge_segments(candidate_stops)
        )
        edge_segment_attempts = [required_edge_segments]
        if optional_edge_segments:
            edge_segment_attempts.insert(
                0, required_edge_segments + optional_edge_segments
            )
        for edge_segments in edge_segment_attempts:
            attempt_failure = {}
            try:
                assignment = shortest_route_for_stops(
                    network_graph,
                    candidate_stops,
                    minimum_junction_angle=minimum_junction_angle,
                    train_id=train_id,
                    required_edge_ids=required_edge_ids,
                    failure_diagnostic=attempt_failure,
                    required_edge_segments=edge_segments,
                    platform_constraints=platform_constraints,
                    excluded_edge_ids=excluded_edge_ids,
                )
            except _InfeasibleRouteError as error:
                final_error = error
                final_failure = attempt_failure
                continue
            if failure_diagnostic is not None:
                failure_diagnostic.clear()
            used_platform_suffix_fallback = assignment.pop(
                "used_platform_suffix_fallback", False
            )
            used_optional_edge_segments = (
                bool(optional_edge_segments)
                and edge_segments
                == required_edge_segments + optional_edge_segments
            )
            assignment["routing_constraints"] = {
                "used_fallback_stops": candidate_index > 0,
                "route_waypoints": [
                    {
                        "station": stop["station"],
                        "platform": stop.get("platform"),
                    }
                    for stop in candidate_stops
                    if stop.get("_route_waypoint")
                ],
                "used_optional_edge_segments": (
                    used_optional_edge_segments
                ),
                "used_platform_suffix_fallback": (
                    used_platform_suffix_fallback
                ),
                "optional_edge_ids": [
                    edge_id
                    for edge_id, _start, _end in optional_edge_segments
                ],
            }
            return assignment

    if failure_diagnostic is not None:
        failure_diagnostic.clear()
        failure_diagnostic.update(final_failure)
    raise final_error


def _route_option_record(
    assignment,
    label,
    reason,
    selected=False,
    excluded_edge_id=None,
):
    objective = assignment["routing_objective"]
    return {
        "label": label,
        "reason": reason,
        "selected": selected,
        "excluded_edge_id": excluded_edge_id,
        "node_ids": list(assignment["node_ids"]),
        "edge_ids": [str(edge_id) for edge_id in assignment["edge_ids"]],
        "node_count": len(assignment["node_ids"]),
        "length_meters": assignment["length_meters"],
        "immediate_reversals": objective["immediate_reversals"],
        "platform_track_penalties": objective[
            "platform_track_penalties"
        ],
        "switch_crossing_penalties": objective[
            "switch_crossing_penalties"
        ],
        "routing_constraints": dict(
            assignment.get("routing_constraints", {})
        ),
        "routing_objective": dict(objective),
    }


def _route_option_reason(
    selected_option,
    alternative_option,
    excluded_edge_id,
):
    selected_constraints = selected_option.get("routing_constraints", {})
    alternative_constraints = alternative_option.get(
        "routing_constraints", {}
    )
    selected_waypoints = {
        (item["station"], item.get("platform"))
        for item in selected_constraints.get("route_waypoints", ())
    }
    alternative_waypoints = {
        (item["station"], item.get("platform"))
        for item in alternative_constraints.get("route_waypoints", ())
    }
    missing_waypoints = sorted(selected_waypoints - alternative_waypoints)
    if missing_waypoints:
        waypoint_names = ", ".join(
            f"{station} platform {platform}"
            if platform
            else station
            for station, platform in missing_waypoints
        )
        return (
            f"Alternative uses fallback routing and omits the route "
            f"waypoint(s) {waypoint_names}; the selected route satisfies "
            "those waypoints."
        )
    selected_optional_edges = set(
        map(str, selected_constraints.get("optional_edge_ids", ()))
    ) if selected_constraints.get("used_optional_edge_segments") else set()
    alternative_optional_edges = set(
        map(str, alternative_constraints.get("optional_edge_ids", ()))
    ) if alternative_constraints.get("used_optional_edge_segments") else set()
    missing_optional_edges = sorted(
        selected_optional_edges - alternative_optional_edges
    )
    if missing_optional_edges:
        return (
            "Alternative does not satisfy the optional platform-edge "
            f"preference(s) {', '.join(missing_optional_edges)}; the "
            "selected route satisfies them."
        )
    if (
        not selected_constraints.get("used_platform_suffix_fallback")
        and alternative_constraints.get("used_platform_suffix_fallback")
    ):
        return (
            "Alternative requires base-platform suffix fallback; the "
            "selected route matches the exact requested platforms."
        )

    selected_cost = selected_option["routing_objective"]
    alternative_cost = alternative_option["routing_objective"]
    metrics = (
        ("platform_track_penalties", "platform-track penalties"),
        ("immediate_reversals", "immediate reversals"),
        ("switch_crossing_penalties", "switch/crossing penalties"),
        ("switch_movement_penalties", "switch-movement penalties"),
        ("distance_meters", "distance"),
    )
    for metric, label in metrics:
        selected_value = selected_cost[metric]
        alternative_value = alternative_cost[metric]
        if selected_value == alternative_value:
            continue
        if metric == "distance_meters":
            selected_display = f"{selected_value:.2f} m"
            alternative_display = f"{alternative_value:.2f} m"
        else:
            selected_display = str(selected_value)
            alternative_display = str(alternative_value)
        if selected_value < alternative_value:
            return (
                f"Selected by the routing objective: {label} "
                f"{selected_display} vs {alternative_display}."
            )
        return (
            f"This diagnostic alternative has lower {label} "
            f"({alternative_display} vs {selected_display}), but was found "
            f"only after excluding edge {excluded_edge_id}; the selected "
            "route remains the production result."
        )
    return (
        "All routing-objective totals tie; the original route wins the "
        "stable search-order tie-break."
    )


def _collect_route_2761_options(
    network_graph,
    station_stops,
    fallback_station_stops,
    minimum_junction_angle,
    required_edge_ids,
    selected_assignment,
):
    options = [
        _route_option_record(
            selected_assignment,
            "Selected route",
            "This is the route returned by the normal timetable search.",
            selected=True,
        )
    ]
    selected_signature = (
        tuple(map(str, selected_assignment["node_ids"])),
        tuple(map(str, selected_assignment["edge_ids"])),
    )
    seen_signatures = {selected_signature}
    required_ids = {str(edge_id) for edge_id in required_edge_ids}
    platform_edge_ids = {
        str(attributes.get("edge_id"))
        for _first, _second, _key, attributes in _all_edge_records(
            network_graph
        )
        if _edge_has_platform_assignment(attributes)
        and attributes.get("edge_id") is not None
    }
    candidate_edge_ids = []
    seen_edge_ids = set()
    for edge_id in selected_assignment["edge_ids"]:
        edge_id = str(edge_id)
        if (
            edge_id in seen_edge_ids
            or edge_id in required_ids
            or edge_id in platform_edge_ids
        ):
            continue
        seen_edge_ids.add(edge_id)
        candidate_edge_ids.append(edge_id)

    max_attempts = min(8, len(candidate_edge_ids))
    if max_attempts == 1:
        sampled_indexes = [0]
    elif max_attempts:
        sampled_indexes = sorted({
            round(
                index * (len(candidate_edge_ids) - 1)
                / (max_attempts - 1)
            )
            for index in range(max_attempts)
        })
    else:
        sampled_indexes = []

    rejected_attempts = []
    for index in sampled_indexes:
        excluded_edge_id = candidate_edge_ids[index]
        try:
            alternative = _shortest_timetable_route(
                network_graph,
                station_stops,
                minimum_junction_angle,
                "2761",
                required_edge_ids,
                fallback_station_stops=fallback_station_stops,
                excluded_edge_ids=(excluded_edge_id,),
            )
            alternative = _remove_route_waypoints(alternative)
        except _InfeasibleRouteError as error:
            rejected_attempts.append({
                "excluded_edge_id": excluded_edge_id,
                "reason": str(error),
            })
            continue

        signature = (
            tuple(map(str, alternative["node_ids"])),
            tuple(map(str, alternative["edge_ids"])),
        )
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        options.append(_route_option_record(
            alternative,
            f"Alternative avoiding edge {excluded_edge_id}",
            _route_option_reason(
            selected_assignment,
            alternative,
                excluded_edge_id,
            ),
            excluded_edge_id=excluded_edge_id,
        ))
        if len(options) >= 5:
            break

    return {
        "train_id": "2761",
        "options": options,
        "rejected_attempts": rejected_attempts,
    }


def _route_routing_signature(station_stops):
    routing_fields = {
        "station",
        "platform",
        "_route_waypoint",
        "_route_waypoint_edge_id",
        "_route_waypoint_anchor",
    }
    return tuple(
        tuple(
            (key, json.dumps(value, sort_keys=True, default=str))
            for key, value in sorted(stop.items())
            if key in routing_fields or key.startswith("_route_waypoint")
        )
        for stop in station_stops
    )


def assign_timetable_routes(
    routes,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    required_edge_sequences=None,
    minimum_junction_angle=90.0,
    failure_diagnostics=None,
    route_option_diagnostics=None,
    alternate_arnhem_platforms=False,
    route_assignment_cache=None,
):
    """Assign routes, optionally reusing compatible cached assignments."""
    if not 0.0 <= minimum_junction_angle < 180.0:
        raise ValueError(
            "minimum_junction_angle must be between 0 and 180"
        )
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)
    required_edge_sequences = required_edge_sequences or {}

    assignments = []
    total_routes = len(routes)
    for processed, route in enumerate(routes, start=1):
        train_id = str(route["train_id"])
        station_stops = route["station_stops"]
        station_stops = _apply_amsterdam_centraal_platform_rules(
            station_stops
        )
        station_stops = _apply_ede_wageningen_terminal_platform_rule(
            station_stops
        )
        station_stops = _apply_train_specific_platform_rules(
            train_id, station_stops
        )
        if alternate_arnhem_platforms:
            station_stops = (
                _apply_alternate_arnhem_centraal_platform_rules(
                    station_stops
                )
            )
        station_stops = _route_stops_with_ice_zevenaar_pass_through(
            train_id, station_stops
        )
        route["station_stops"] = station_stops
        if len(station_stops) < 2:
            if (
                route_option_diagnostics is not None
                and train_id == "2761"
            ):
                route_option_diagnostics.append({
                    "train_id": train_id,
                    "options": [],
                    "rejected_attempts": [],
                    "failure": "Train 2761 has fewer than two station stops.",
                })
            if len(station_stops) == 1 and failure_diagnostics is not None:
                failure_diagnostics.append(
                    _single_station_route_diagnostic(
                        train_id, station_stops[0]
                    )
                )
            _report_timetable_progress(
                "Timetable route construction",
                processed,
                total_routes,
                f" ({len(assignments):,} assigned, "
                f"{processed - len(assignments):,} skipped)",
            )
            continue
        fallback_routing_stops = _route_stops_with_train_specific_waypoints(
            train_id,
            _route_stops_with_arnhem_utrecht_waypoints(
                _route_stops_with_arnhem_nijmegen_waypoints(station_stops)
            ),
        )
        routing_stops = _route_stops_with_train_specific_waypoints(
            train_id,
            _route_stops_with_arnhem_utrecht_waypoints(
                _route_stops_with_arnhem_nijmegen_waypoints(
                    _route_stops_with_amsterdam_centraal_waypoints(
                        station_stops
                    )
                )
            ),
        )
        required_edge_ids = _required_edge_ids_for_timetable_route(
            route, required_edge_sequences
        )
        route_cache_key = (
            str(Path(network_graph_file).resolve()),
            float(minimum_junction_angle),
            bool(alternate_arnhem_platforms),
            train_id,
            tuple(map(str, required_edge_ids)),
            _route_routing_signature(routing_stops),
            json.dumps(
                _route_routing_signature(fallback_routing_stops),
                sort_keys=True,
            ),
        )
        cached_route = (
            route_assignment_cache.get(route_cache_key)
            if route_assignment_cache is not None
            else None
        )
        if cached_route is not None:
            assignment = dict(cached_route["assignment"])
            if (
                route_option_diagnostics is not None
                and train_id == "2761"
            ):
                option_diagnostic = cached_route.get(
                    "route_option_diagnostic"
                )
                if option_diagnostic is None:
                    option_diagnostic = _collect_route_2761_options(
                        network_graph,
                        routing_stops,
                        fallback_routing_stops,
                        minimum_junction_angle,
                        required_edge_ids,
                        assignment,
                    )
                route_option_diagnostics.append(option_diagnostic)
            assignments.append({**route, **assignment})
            _report_timetable_progress(
                "Timetable route construction",
                processed,
                total_routes,
                f" ({len(assignments):,} assigned, "
                f"{processed - len(assignments):,} skipped)",
            )
            continue

        failure = {}
        try:
            assignment = _shortest_timetable_route(
                network_graph,
                routing_stops,
                minimum_junction_angle,
                train_id,
                required_edge_ids,
                failure,
                fallback_station_stops=fallback_routing_stops,
            )
            assignment = _remove_route_waypoints(assignment)
            option_diagnostic = None
            if (
                route_option_diagnostics is not None
                and train_id == "2761"
            ):
                option_diagnostic = _collect_route_2761_options(
                    network_graph,
                    routing_stops,
                    fallback_routing_stops,
                    minimum_junction_angle,
                    required_edge_ids,
                    assignment,
                )
                route_option_diagnostics.append(option_diagnostic)
            if route_assignment_cache is not None:
                route_assignment_cache[route_cache_key] = {
                    "assignment": dict(assignment),
                    "route_option_diagnostic": option_diagnostic,
                }
        except _InfeasibleRouteError as error:
            if failure_diagnostics is not None:
                failure_diagnostics.append(
                    _diagnose_failed_route(
                        network_graph,
                        train_id,
                        routing_stops,
                        minimum_junction_angle,
                        error,
                        failure,
                    )
                )
            if alternate_arnhem_platforms:
                print(
                    "Warning: alternate Arnhem assignment skipped "
                    f"train {train_id}: {error}"
                )
            if (
                route_option_diagnostics is not None
                and train_id == "2761"
            ):
                route_option_diagnostics.append({
                    "train_id": train_id,
                    "options": [],
                    "rejected_attempts": [],
                    "failure": str(error),
                })
            _report_timetable_progress(
                "Timetable route construction",
                processed,
                total_routes,
                f" ({len(assignments):,} assigned, "
                f"{processed - len(assignments):,} skipped)",
            )
            continue
        assignments.append({**route, **assignment})
        _report_timetable_progress(
            "Timetable route construction",
            processed,
            total_routes,
            f" ({len(assignments):,} assigned, "
            f"{processed - len(assignments):,} skipped)",
        )
    return assignments


ROUTE_DIAGNOSTIC_FIELDS = (
    "train_id",
    "stop_count",
    "stop_sequence",
    "furthest_stop_count",
    "last_reached_station",
    "last_reached_platform",
    "next_stop_number",
    "next_station",
    "next_platform",
    "frontier_node_id",
    "frontier_station",
    "frontier_previous_node_id",
    "frontier_incoming_edge_id",
    "frontier_state_count",
    "frontier_node_ids_json",
    "frontier_path_node_ids_json",
    "frontier_path_edge_ids_json",
    "blocked_immediate_backtracks",
    "blocked_future_platform_order",
    "blocked_directional_platform",
    "blocked_required_edge_order",
    "blocked_junction_angles",
    "blocked_angle_node_ids_json",
    "first_infeasible_leg_number",
    "first_infeasible_leg_from_station",
    "first_infeasible_leg_from_platform",
    "first_infeasible_leg_to_station",
    "first_infeasible_leg_to_platform",
    "first_infeasible_leg_error",
    "route_failure_error",
    "segment_diagnosis",
)


def _basic_route_failure_diagnostic(
    train_id,
    station_stops,
    error,
):
    return {
        "train_id": train_id,
        "stop_count": len(station_stops),
        "stop_sequence": " -> ".join(
            f"{stop.get('station', '')} "
            f"[{stop.get('platform') or 'unspecified'}]"
            for stop in station_stops
        ),
        "furthest_stop_count": 0,
        "last_reached_station": None,
        "last_reached_platform": None,
        "next_stop_number": None,
        "next_station": None,
        "next_platform": None,
        "frontier_node_id": None,
        "frontier_station": None,
        "frontier_previous_node_id": None,
        "frontier_incoming_edge_id": None,
        "frontier_state_count": 0,
        "frontier_node_ids_json": "[]",
        "frontier_path_node_ids_json": "[]",
        "frontier_path_edge_ids_json": "[]",
        "blocked_immediate_backtracks": 0,
        "blocked_future_platform_order": 0,
        "blocked_directional_platform": 0,
        "blocked_required_edge_order": 0,
        "blocked_junction_angles": 0,
        "blocked_angle_node_ids_json": "[]",
        "first_infeasible_leg_number": None,
        "first_infeasible_leg_from_station": None,
        "first_infeasible_leg_from_platform": None,
        "first_infeasible_leg_to_station": None,
        "first_infeasible_leg_to_platform": None,
        "first_infeasible_leg_error": "",
        "route_failure_error": str(error),
        "segment_diagnosis": "route setup infeasible",
    }


def _single_station_route_diagnostic(train_id, stop):
    return {
        "train_id": train_id,
        "stop_count": 1,
        "stop_sequence": (
            f"{stop['station']} "
            f"[{stop.get('platform') or 'unspecified'}]"
        ),
        "furthest_stop_count": 1,
        "last_reached_station": stop.get("station"),
        "last_reached_platform": stop.get("platform"),
        "next_stop_number": None,
        "next_station": None,
        "next_platform": None,
        "frontier_node_id": None,
        "frontier_station": None,
        "frontier_previous_node_id": None,
        "frontier_incoming_edge_id": None,
        "frontier_state_count": 0,
        "frontier_node_ids_json": "[]",
        "frontier_path_node_ids_json": "[]",
        "frontier_path_edge_ids_json": "[]",
        "blocked_immediate_backtracks": 0,
        "blocked_future_platform_order": 0,
        "blocked_directional_platform": 0,
        "blocked_required_edge_order": 0,
        "blocked_junction_angles": 0,
        "blocked_angle_node_ids_json": "[]",
        "first_infeasible_leg_number": None,
        "first_infeasible_leg_from_station": None,
        "first_infeasible_leg_from_platform": None,
        "first_infeasible_leg_to_station": None,
        "first_infeasible_leg_to_platform": None,
        "first_infeasible_leg_error": "",
        "route_failure_error": (
            f"Train {train_id!r} has only one scheduled station stop"
        ),
        "segment_diagnosis": "skipped: only one scheduled station stop",
    }


def _diagnose_failed_route(
    network_graph,
    train_id,
    station_stops,
    minimum_junction_angle,
    route_error,
    failure,
):
    if failure.get("failure_kind") != "no_feasible_route":
        return _basic_route_failure_diagnostic(
            train_id, station_stops, route_error
        )

    first_infeasible_leg = None
    for leg_index, (first_stop, second_stop) in enumerate(
        zip(station_stops, station_stops[1:]),
        start=1,
    ):
        try:
            shortest_route_for_stops(
                network_graph,
                [first_stop, second_stop],
                minimum_junction_angle=minimum_junction_angle,
                train_id=train_id,
            )
        except _InfeasibleRouteError as error:
            first_infeasible_leg = {
                "number": leg_index,
                "from_stop": first_stop,
                "to_stop": second_stop,
                "error": str(error),
            }
            break

    last_stop = failure["last_reached_stop"] or {}
    next_stop = failure["next_stop"] or {}
    blocked_transitions = failure["blocked_transitions"]
    if first_infeasible_leg:
        segment_diagnosis = "first adjacent stop pair is infeasible"
        from_stop = first_infeasible_leg["from_stop"]
        to_stop = first_infeasible_leg["to_stop"]
    else:
        segment_diagnosis = (
            "all adjacent stop pairs route independently; the full "
            "sequence cannot be joined"
        )
        from_stop = {}
        to_stop = {}

    return {
        "train_id": train_id,
        "stop_count": len(station_stops),
        "stop_sequence": " -> ".join(
            f"{stop['station']} "
            f"[{stop.get('platform') or 'unspecified'}]"
            for stop in station_stops
        ),
        "furthest_stop_count": failure["furthest_stop_count"],
        "last_reached_station": last_stop.get("station"),
        "last_reached_platform": last_stop.get("platform"),
        "next_stop_number": (
            failure["furthest_stop_count"] + 1 if next_stop else None
        ),
        "next_station": next_stop.get("station"),
        "next_platform": next_stop.get("platform"),
        "frontier_node_id": failure["frontier_node_id"],
        "frontier_station": failure["frontier_station"],
        "frontier_previous_node_id": failure["frontier_previous_node_id"],
        "frontier_incoming_edge_id": failure["frontier_incoming_edge_id"],
        "frontier_state_count": failure["frontier_state_count"],
        "frontier_node_ids_json": json.dumps(failure["frontier_node_ids"]),
        "frontier_path_node_ids_json": json.dumps(
            failure["frontier_path_node_ids"]
        ),
        "frontier_path_edge_ids_json": json.dumps(
            failure["frontier_path_edge_ids"]
        ),
        "blocked_immediate_backtracks": blocked_transitions[
            "immediate_backtrack"
        ],
        "blocked_future_platform_order": blocked_transitions[
            "future_stop_platform_order"
        ],
        "blocked_directional_platform": blocked_transitions[
            "directional_platform"
        ],
        "blocked_required_edge_order": blocked_transitions[
            "required_edge_order"
        ],
        "blocked_junction_angles": blocked_transitions["junction_angle"],
        "blocked_angle_node_ids_json": json.dumps(
            failure["blocked_angle_node_ids"]
        ),
        "first_infeasible_leg_number": (
            first_infeasible_leg["number"] if first_infeasible_leg else None
        ),
        "first_infeasible_leg_from_station": from_stop.get("station"),
        "first_infeasible_leg_from_platform": from_stop.get("platform"),
        "first_infeasible_leg_to_station": to_stop.get("station"),
        "first_infeasible_leg_to_platform": to_stop.get("platform"),
        "first_infeasible_leg_error": (
            first_infeasible_leg["error"] if first_infeasible_leg else ""
        ),
        "route_failure_error": str(route_error),
        "segment_diagnosis": segment_diagnosis,
    }


def diagnose_unroutable_timetable_routes(
    routes,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    required_edge_sequences=None,
    minimum_junction_angle=90.0,
    alternate_arnhem_platforms=False,
):
    """Report search frontiers and first infeasible stop segments."""
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)
    required_edge_sequences = required_edge_sequences or {}
    diagnostics = []
    total_routes = len(routes)

    for processed, route in enumerate(routes, start=1):
        train_id = str(route["train_id"])
        station_stops = _apply_amsterdam_centraal_platform_rules(
            route["station_stops"]
        )
        station_stops = _apply_ede_wageningen_terminal_platform_rule(
            station_stops
        )
        station_stops = _apply_train_specific_platform_rules(
            train_id, station_stops
        )
        if alternate_arnhem_platforms:
            station_stops = (
                _apply_alternate_arnhem_centraal_platform_rules(
                    station_stops
                )
            )
        station_stops = _route_stops_with_ice_zevenaar_pass_through(
            train_id, station_stops
        )
        route["station_stops"] = station_stops
        if len(station_stops) == 1:
            diagnostics.append(
                _single_station_route_diagnostic(
                    train_id, station_stops[0]
                )
            )
            _report_timetable_progress(
                "Timetable route diagnostics",
                processed,
                total_routes,
                f" ({len(diagnostics):,} failures found)",
            )
            continue
        fallback_routing_stops = _route_stops_with_train_specific_waypoints(
            train_id,
            _route_stops_with_arnhem_utrecht_waypoints(
                _route_stops_with_arnhem_nijmegen_waypoints(station_stops)
            ),
        )
        routing_stops = _route_stops_with_train_specific_waypoints(
            train_id,
            _route_stops_with_arnhem_utrecht_waypoints(
                _route_stops_with_arnhem_nijmegen_waypoints(
                    _route_stops_with_amsterdam_centraal_waypoints(
                        station_stops
                    )
                )
            ),
        )
        required_edge_ids = _required_edge_ids_for_timetable_route(
            route, required_edge_sequences
        )
        failure = {}
        try:
            _shortest_timetable_route(
                network_graph,
                routing_stops,
                minimum_junction_angle,
                train_id,
                required_edge_ids,
                failure,
                fallback_station_stops=fallback_routing_stops,
            )
        except _InfeasibleRouteError as error:
            if failure.get("failure_kind") != "no_feasible_route":
                diagnostics.append(
                    _basic_route_failure_diagnostic(
                        train_id, routing_stops, error
                    )
                )
                _report_timetable_progress(
                    "Timetable route diagnostics",
                    processed,
                    total_routes,
                    f" ({len(diagnostics):,} failures found)",
                )
                continue
            diagnostics.append(
                _diagnose_failed_route(
                    network_graph,
                    train_id,
                    routing_stops,
                    minimum_junction_angle,
                    error,
                    failure,
                )
            )
        else:
            _report_timetable_progress(
                "Timetable route diagnostics",
                processed,
                total_routes,
                f" ({len(diagnostics):,} failures found)",
            )
            continue
        _report_timetable_progress(
            "Timetable route diagnostics",
            processed,
            total_routes,
            f" ({len(diagnostics):,} failures found)",
        )
    return diagnostics


def write_route_diagnostics(diagnostics, output_file):
    """Write route failure details to a CSV diagnostic report."""
    output_file = ensure_parent_directory(output_file)
    with output_file.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=ROUTE_DIAGNOSTIC_FIELDS,
        )
        writer.writeheader()
        writer.writerows(diagnostics)


def _edge_map_route_categories(assignment):
    target_stations = {"amsterdam centraal", "amsterdam zuid"}
    station_names = [
        _station_name(stop.get("station"))
        for stop in assignment.get("station_stops", ())
    ]
    selected_positions = [
        index
        for index, station in enumerate(station_names)
        if station in target_stations
    ]
    if not selected_positions:
        return ("green",)

    visits_selected_station_mid_route = any(
        0 < index < len(station_names) - 1
        for index in selected_positions
    )
    categories = []
    if (
        station_names[0] in target_stations
        or visits_selected_station_mid_route
    ):
        categories.append("red")
    if (
        station_names[-1] in target_stations
        or visits_selected_station_mid_route
    ):
        categories.append("blue")
    return tuple(categories)


def write_arnhem_direction_map(
    assignments,
    network_graph,
    output_file=DEFAULT_ARNHEM_DIRECTION_MAP,
    window_label="all assigned routes",
):
    """Write a direction-of-travel map for Arnhem Centraal platform tracks."""
    if network_graph.is_multigraph():
        edge_records = network_graph.edges(keys=True, data=True)
    else:
        edge_records = (
            (first, second, None, attributes)
            for first, second, attributes in network_graph.edges(data=True)
        )

    arnhem_edges = {}
    for first, second, edge_key, attributes in edge_records:
        if _station_name(attributes.get("station")) != "arnhem centraal":
            continue
        edge_id = attributes.get("edge_id")
        if edge_id in (None, ""):
            edge_id = (
                edge_key
                if edge_key is not None
                else f"{first!r}:{second!r}"
            )
        edge_id = str(edge_id)
        if edge_id in arnhem_edges:
            raise ValueError(
                f"Arnhem platform edge ID {edge_id!r} is not unique"
            )
        arnhem_edges[edge_id] = {
            "first": first,
            "second": second,
            "attributes": attributes,
            "east_count": 0,
            "west_count": 0,
            "service_statuses": [],
        }

    nodes_by_id = {
        attributes["node_id"]: node
        for node, attributes in network_graph.nodes(data=True)
        if attributes.get("node_id") is not None
    }

    for assignment in assignments:
        train_id = str(assignment["train_id"])
        node_ids = assignment.get("node_ids", ())
        edge_ids = assignment.get("edge_ids", ())
        if len(node_ids) != len(edge_ids) + 1:
            raise ValueError(
                f"Assigned train {train_id!r} has mismatched node and "
                "edge traversal data for the Arnhem direction map"
            )

        station_stops = assignment.get("station_stops", ())
        stop_positions = []
        for stop_index, stop in enumerate(station_stops):
            if _station_name(stop.get("station")) != "arnhem centraal":
                continue
            stopping_node_id = stop.get("stopping_node_id")
            if stopping_node_id is None:
                stopping_node_ids = assignment.get(
                    "stopping_node_ids", ()
                )
                if stop_index < len(stopping_node_ids):
                    stopping_node_id = stopping_node_ids[stop_index]
            positions = [
                index
                for index, node_id in enumerate(node_ids)
                if node_id == stopping_node_id
            ]
            stop_positions.extend(
                (stop_index, position) for position in positions
            )

        for edge_index, value in enumerate(edge_ids):
            edge_id = str(value)
            edge = arnhem_edges.get(edge_id)
            if edge is None:
                continue
            first_id = node_ids[edge_index]
            second_id = node_ids[edge_index + 1]
            first = nodes_by_id.get(first_id)
            second = nodes_by_id.get(second_id)
            if (
                not isinstance(first, (tuple, list))
                or not isinstance(second, (tuple, list))
                or len(first) < 2
                or len(second) < 2
            ):
                raise ValueError(
                    f"Assigned train {train_id!r} uses Arnhem edge "
                    f"{edge_id!r} with nodes lacking coordinate pairs"
                )
            longitude_delta = float(second[0]) - float(first[0])
            if longitude_delta == 0:
                raise ValueError(
                    f"Assigned train {train_id!r} uses Arnhem edge "
                    f"{edge_id!r} without east-west movement"
                )
            direction = "east" if longitude_delta > 0 else "west"
            edge[f"{direction}_count"] += 1

            relevant_stop_positions = [
                (stop_index, position)
                for stop_index, position in stop_positions
                if position in (edge_index, edge_index + 1)
            ]
            status = "through"
            for stop_index, position in relevant_stop_positions:
                if (
                    stop_index == len(station_stops) - 1
                    or position == len(node_ids) - 1
                ):
                    status = "terminal"
                    break
                if (
                    node_ids[position - 1]
                    == node_ids[position + 1]
                ):
                    status = "reversing"
                    break
            edge["service_statuses"].append(status)

    max_route_count = max(
        (
            count
            for edge in arnhem_edges.values()
            for count in (edge["east_count"], edge["west_count"])
        ),
        default=0,
    )
    color_palettes = {
        "east": ((254, 202, 202), (178, 24, 43)),
        "west": ((222, 235, 247), (8, 81, 156)),
    }

    def color_for_direction(direction, count):
        start_color, end_color = color_palettes[direction]
        ratio = (count - 1) / max(1, max_route_count - 1)
        return tuple(
            round(start + (end - start) * ratio)
            for start, end in zip(start_color, end_color)
        )

    def color_for_edge(edge):
        east_count = edge["east_count"]
        west_count = edge["west_count"]
        if not east_count and not west_count:
            return "#a0a0a0", "Unused"
        if (
            east_count
            and west_count
            and edge["service_statuses"]
            and all(
                status in {"reversing", "terminal"}
                for status in edge["service_statuses"]
            )
        ):
            return "#000000", "Both directions; reversing/terminating only"

        active_colors = []
        if east_count:
            active_colors.append(color_for_direction("east", east_count))
        if west_count:
            active_colors.append(color_for_direction("west", west_count))
        channels = [
            round(
                sum(color[index] for color in active_colors)
                / len(active_colors)
            )
            for index in range(3)
        ]
        if east_count and west_count:
            classification = "Both directions"
        elif east_count:
            classification = "East only"
        else:
            classification = "West only"
        return (
            "#" + "".join(f"{channel:02x}" for channel in channels),
            classification,
        )

    features = []
    coordinates = []
    for edge_id, edge in arnhem_edges.items():
        geometry = edge["attributes"].get("geometry")
        if geometry is None:
            geometry = [edge["first"], edge["second"]]
        if hasattr(geometry, "coords"):
            geometry = list(getattr(geometry, "coords"))
        try:
            edge_coordinates = [
                [float(coordinate[0]), float(coordinate[1])]
                for coordinate in geometry
            ]
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError(
                f"Arnhem edge {edge_id!r} has invalid geometry"
            ) from error
        if len(edge_coordinates) < 2:
            raise ValueError(
                f"Arnhem edge {edge_id!r} has fewer than two geometry points"
            )

        color, classification = color_for_edge(edge)
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": edge_coordinates,
            },
            "properties": {
                "edge_id": edge_id,
                "platform": str(
                    edge["attributes"].get("platform_number", "")
                ),
                "east_count": edge["east_count"],
                "west_count": edge["west_count"],
                "classification": classification,
                "color": color,
            },
        })
        coordinates.extend(edge_coordinates)

    if coordinates:
        longitudes = [coordinate[0] for coordinate in coordinates]
        latitudes = [coordinate[1] for coordinate in coordinates]
        center = [
            (min(latitudes) + max(latitudes)) / 2,
            (min(longitudes) + max(longitudes)) / 2,
        ]
    else:
        longitudes = []
        latitudes = []
        center = [51.985, 5.9]

    network_map = folium.Map(
        location=center,
        zoom_start=16,
        tiles="OpenStreetMap",
    )
    if features:
        folium.GeoJson(
            {
                "type": "FeatureCollection",
                "features": features,
            },
            name="Arnhem Centraal platform tracks",
            style_function=lambda feature: {
                "color": feature["properties"]["color"],
                "weight": 5,
                "opacity": 0.9,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "platform",
                    "east_count",
                    "west_count",
                    "classification",
                ],
                aliases=[
                    "Platform",
                    "Eastbound traversals",
                    "Westbound traversals",
                    "Classification",
                ],
                sticky=True,
            ),
        ).add_to(network_map)
    if coordinates:
        network_map.fit_bounds([
            [min(latitudes), min(longitudes)],
            [max(latitudes), max(longitudes)],
        ])

    safe_window_label = html.escape(str(window_label))
    count_scale = f"1 to {max_route_count}" if max_route_count else "none"
    legend = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:9999;
                background:white;padding:10px;border:1px solid #777;
                max-width:340px">
      <b>Arnhem Centraal directions of travel</b><br>
      Window: {safe_window_label}<br>
      <span style="color:#b2182b">&#9632;</span>
      Red: trains travelling east<br>
      <div style="height:8px;width:200px;
                  background:linear-gradient(to right,#fecaca,#b2182b)">
      </div>
      <span style="color:#08519c">&#9632;</span>
      Blue: trains travelling west<br>
      <div style="height:8px;width:200px;
                  background:linear-gradient(to right,#deebf7,#08519c)">
      </div>
      <span style="color:#8c4c89">&#9632;</span>
      Purple: both directions; directional intensities are averaged<br>
      <span style="color:#000000">&#9632;</span>
      Black: both directions, with every train reversing or terminating
      at that platform<br>
      <span style="color:#a0a0a0">&#9632;</span>
      Gray: no assigned train traversals<br>
      {count_scale} traversals per direction. Repeated traversals count
      separately.
    </div>
    """
    network_map.get_root().html.add_child(folium.Element(legend))
    network_map.save(ensure_parent_directory(output_file))
    return Path(output_file)


def write_edge_train_count_map(
    assignments,
    network_graph,
    output_file=DEFAULT_EDGE_TRAIN_COUNT_MAP,
    window_label="all assigned routes",
):
    """Write per-edge route counts and opposing-direction route numbers."""
    if network_graph.is_multigraph():
        edge_records = network_graph.edges(keys=True, data=True)
    else:
        edge_records = (
            (first, second, None, attributes)
            for first, second, attributes in network_graph.edges(data=True)
        )

    edges = []
    route_counts_by_edge = {}
    edge_endpoint_node_ids = {}
    train_ids_by_edge_direction = {}
    for first, second, edge_key, attributes in edge_records:
        edge_id = attributes.get("edge_id")
        if edge_id in (None, ""):
            edge_id = (
                edge_key
                if edge_key is not None
                else f"{first!r}:{second!r}"
            )
        edge_id = str(edge_id)
        if edge_id in edge_endpoint_node_ids:
            raise ValueError(
                f"Edge ID {edge_id!r} is not unique in the infrastructure "
                "graph"
            )
        route_counts_by_edge.setdefault(edge_id, {
            "red": 0,
            "blue": 0,
            "green": 0,
        })
        edge_endpoint_node_ids[edge_id] = (
            network_graph.nodes[first].get("node_id"),
            network_graph.nodes[second].get("node_id"),
        )
        train_ids_by_edge_direction[edge_id] = {
            "forward": set(),
            "reverse": set(),
        }
        edges.append((first, second, edge_id, attributes))

    for assignment in assignments:
        train_id = str(assignment["train_id"])
        categories = _edge_map_route_categories(assignment)
        edge_ids = assignment["edge_ids"]
        node_ids = assignment.get("node_ids")
        if node_ids is None or len(node_ids) != len(edge_ids) + 1:
            raise ValueError(
                f"Assigned train {train_id!r} has mismatched node and "
                "edge traversal data for the train count map"
            )
        for edge_index, value in enumerate(edge_ids):
            edge_id = str(value)
            if edge_id not in route_counts_by_edge:
                raise ValueError(
                    f"Assigned train {train_id!r} uses edge {edge_id!r}, "
                    "which is absent from the infrastructure graph"
                )
            edge_start_id, edge_end_id = edge_endpoint_node_ids[edge_id]
            if edge_start_id is None or edge_end_id is None:
                raise ValueError(
                    f"Assigned train {train_id!r} uses edge {edge_id!r} "
                    "whose endpoints lack node IDs"
                )
            route_start_id = node_ids[edge_index]
            route_end_id = node_ids[edge_index + 1]
            if (
                route_start_id == edge_start_id
                and route_end_id == edge_end_id
            ):
                direction = "forward"
            elif (
                route_start_id == edge_end_id
                and route_end_id == edge_start_id
            ):
                direction = "reverse"
            else:
                raise ValueError(
                    f"Assigned train {train_id!r} traverses edge "
                    f"{edge_id!r} between nodes {route_start_id!r} and "
                    f"{route_end_id!r}, which do not match the "
                    "infrastructure edge endpoints"
                )
            train_ids_by_edge_direction[edge_id][direction].add(train_id)
            for category in categories:
                route_counts_by_edge[edge_id][category] += 1

    max_route_count = max(
        (
            count
            for counts in route_counts_by_edge.values()
            for count in counts.values()
        ),
        default=0,
    )
    color_palettes = {
        "red": ((254, 202, 202), (178, 24, 43)),
        "blue": ((222, 235, 247), (8, 81, 156)),
        "green": ((229, 245, 224), (35, 139, 69)),
    }

    def color_for_category(category, count):
        start_color, end_color = color_palettes[category]
        ratio = (count - 1) / max(1, max_route_count - 1)
        return tuple(
            round(start + (end - start) * ratio)
            for start, end in zip(start_color, end_color)
        )

    def color_for_counts(counts):
        active_colors = [
            color_for_category(category, count)
            for category, count in counts.items()
            if count
        ]
        if not active_colors:
            return "#a0a0a0"
        channels = [
            round(sum(color[index] for color in active_colors)
                  / len(active_colors))
            for index in range(3)
        ]
        return "#" + "".join(f"{channel:02x}" for channel in channels)

    features = []
    coordinates = []
    for first, second, edge_id, attributes in edges:
        geometry = attributes.get("geometry")
        if geometry is None:
            geometry = [first, second]
        if hasattr(geometry, "coords"):
            geometry = list(getattr(geometry, "coords"))
        try:
            edge_coordinates = [
                [float(coordinate[0]), float(coordinate[1])]
                for coordinate in geometry
            ]
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError(
                f"Edge {edge_id!r} has invalid geometry for the train "
                "count map"
            ) from error
        if len(edge_coordinates) < 2:
            raise ValueError(
                f"Edge {edge_id!r} has fewer than two geometry points"
            )

        route_counts = route_counts_by_edge[edge_id]
        directional_train_ids = train_ids_by_edge_direction[edge_id]
        forward_train_ids = directional_train_ids["forward"]
        reverse_train_ids = directional_train_ids["reverse"]
        if len(forward_train_ids) > len(reverse_train_ids):
            outnumbered_train_ids = reverse_train_ids
        elif len(reverse_train_ids) > len(forward_train_ids):
            outnumbered_train_ids = forward_train_ids
        else:
            outnumbered_train_ids = ()
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": edge_coordinates,
            },
            "properties": {
                "edge_id": edge_id,
                "red_count": route_counts["red"],
                "blue_count": route_counts["blue"],
                "green_count": route_counts["green"],
                "forward_train_count": len(forward_train_ids),
                "reverse_train_count": len(reverse_train_ids),
                "routes_outnumbered_by_opposite_direction": (
                    ", ".join(
                        html.escape(train_id)
                        for train_id in sorted(outnumbered_train_ids)
                    )
                    or "None"
                ),
                "color": color_for_counts(route_counts),
            },
        })
        coordinates.extend(edge_coordinates)

    if coordinates:
        longitudes = [coordinate[0] for coordinate in coordinates]
        latitudes = [coordinate[1] for coordinate in coordinates]
        center = [
            (min(latitudes) + max(latitudes)) / 2,
            (min(longitudes) + max(longitudes)) / 2,
        ]
    else:
        longitudes = []
        latitudes = []
        center = [52.1, 5.2]

    network_map = folium.Map(
        location=center,
        zoom_start=8,
        tiles="OpenStreetMap",
    )
    if features:
        folium.GeoJson(
            {
                "type": "FeatureCollection",
                "features": features,
            },
            name="Trains per edge",
            style_function=lambda feature: {
                "color": feature["properties"]["color"],
                "weight": 2 + min(
                    max(
                        feature["properties"]["red_count"],
                        feature["properties"]["blue_count"],
                        feature["properties"]["green_count"],
                    ),
                    4,
                ),
                "opacity": 0.85,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "edge_id",
                    "red_count",
                    "blue_count",
                    "green_count",
                    "forward_train_count",
                    "reverse_train_count",
                    "routes_outnumbered_by_opposite_direction",
                ],
                aliases=[
                    "Edge ID",
                    "Red: outbound from Centraal/Zuid",
                    "Blue: inbound to Centraal/Zuid",
                    "Green: visits neither",
                    "Unique trains, forward along edge",
                    "Unique trains, reverse along edge",
                    "Routes outnumbered by opposite-direction trains",
                ],
                sticky=True,
            ),
        ).add_to(network_map)
    if coordinates:
        network_map.fit_bounds([
            [min(latitudes), min(longitudes)],
            [max(latitudes), max(longitudes)],
        ])

    safe_window_label = html.escape(str(window_label))
    count_scale = f"1 to {max_route_count}" if max_route_count else "none"
    legend = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:9999;
                background:white;padding:10px;border:1px solid #777;
                max-width:320px">
      <b>Route traversals per corridor edge</b><br>
      Window: {safe_window_label}<br>
      <span style="color:#b2182b">&#9632;</span>
      Red: outbound from Amsterdam Centraal/Zuid<br>
      <div style="height:8px;width:200px;
                  background:linear-gradient(to right,#fecaca,#b2182b)">
      </div>
      <span style="color:#08519c">&#9632;</span>
      Blue: inbound to Amsterdam Centraal/Zuid<br>
      <div style="height:8px;width:200px;
                  background:linear-gradient(to right,#deebf7,#08519c)">
      </div>
      <span style="color:#238b45">&#9632;</span>
      Green: routes visiting neither station<br>
      <div style="height:8px;width:200px;
                  background:linear-gradient(to right,#e5f5e0,#238b45)">
      </div>
      {count_scale} traversals per type<br>
      Overlapping colors are averaged in RGB. Repeated traversals count
      separately.
    </div>
    """
    network_map.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl().add_to(network_map)
    network_map.save(ensure_parent_directory(output_file))
    return Path(output_file)


def _route_option_coordinates(route_option, network_graph, nodes_by_id):
    coordinates = []
    for index, edge_id in enumerate(route_option["edge_ids"]):
        first_id = route_option["node_ids"][index]
        second_id = route_option["node_ids"][index + 1]
        first = nodes_by_id.get(first_id)
        second = nodes_by_id.get(second_id)
        if first is None or second is None:
            raise ValueError(
                f"Route 2761 map references unknown node IDs "
                f"{first_id!r} and {second_id!r}"
            )
        matching_edges = [
            attributes
            for _key, attributes in _edge_records(
                network_graph, first, second
            )
            if str(attributes.get("edge_id")) == str(edge_id)
        ]
        if not matching_edges:
            raise ValueError(
                f"Route 2761 map cannot find edge {edge_id!r} between "
                f"node IDs {first_id!r} and {second_id!r}"
            )

        geometry = matching_edges[0].get("geometry")
        if geometry is None:
            geometry = [first, second]
        if hasattr(geometry, "coords"):
            geometry = list(geometry.coords)
        try:
            edge_coordinates = [
                [float(coordinate[0]), float(coordinate[1])]
                for coordinate in geometry
            ]
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError(
                f"Edge {edge_id!r} has invalid geometry for the "
                "Route 2761 options map"
            ) from error
        if len(edge_coordinates) < 2:
            raise ValueError(
                f"Edge {edge_id!r} has fewer than two geometry points"
            )

        first_point = [float(first[0]), float(first[1])]
        first_distance = sum(
            (edge_coordinates[0][axis] - first_point[axis]) ** 2
            for axis in range(2)
        )
        last_distance = sum(
            (edge_coordinates[-1][axis] - first_point[axis]) ** 2
            for axis in range(2)
        )
        if last_distance < first_distance:
            edge_coordinates.reverse()
        coordinates.extend(edge_coordinates)
    return coordinates


def write_route_2761_options_map(
    route_option_diagnostics,
    network_graph,
    output_file=DEFAULT_ROUTE_2761_OPTIONS_MAP,
):
    """Write the selected route and sampled feasible alternatives for train 2761."""
    diagnostic = next(
        (
            item
            for item in route_option_diagnostics
            if str(item.get("train_id")) == "2761"
        ),
        None,
    )
    options = diagnostic.get("options", []) if diagnostic else []
    nodes_by_id = {
        attributes["node_id"]: node
        for node, attributes in network_graph.nodes(data=True)
        if attributes.get("node_id") is not None
    }
    colors = ("#d73027", "#4575b4", "#fc8d59", "#1a9850")
    all_coordinates = []
    map_center = [52.1, 5.2]

    network_map = folium.Map(
        location=map_center,
        zoom_start=7,
        tiles="OpenStreetMap",
    )
    for index, option in enumerate(options):
        coordinates = _route_option_coordinates(
            option, network_graph, nodes_by_id
        )
        if not coordinates:
            continue
        all_coordinates.extend(coordinates)
        constraints = option["routing_constraints"]
        waypoint_labels = [
            f"{item['station']} platform {item['platform']}"
            if item.get("platform")
            else item["station"]
            for item in constraints.get("route_waypoints", ())
        ]
        if constraints.get("used_fallback_stops"):
            constraint_text = "Fallback station-stop set"
        elif waypoint_labels:
            constraint_text = "Waypoints: " + ", ".join(waypoint_labels)
        else:
            constraint_text = "Scheduled station stops"
        if constraints.get("used_platform_suffix_fallback"):
            constraint_text += "; base-platform suffix fallback"
        if constraints.get("used_optional_edge_segments"):
            optional_edges = ", ".join(
                map(str, constraints.get("optional_edge_ids", ()))
            )
            constraint_text += f"; optional edge preferences: {optional_edges}"
        tooltip_html = f"""
        <b>{html.escape(option['label'])}</b><br>
        Nodes: {option['node_count']}<br>
        Distance: {option['length_meters'] / 1000:.2f} km<br>
        Immediate reversals: {option['immediate_reversals']}<br>
        Platform-track penalties: {option['platform_track_penalties']}<br>
        Switch/crossing penalties: {option['switch_crossing_penalties']}<br>
        Switch-movement penalties: {
            option['routing_objective'].get('switch_movement_penalties', 0)
        }<br>
        Route constraints: {html.escape(constraint_text)}<br>
        Reason: {html.escape(option['reason'])}
        """
        color = "#151515" if option["selected"] else colors[
            (index - 1) % len(colors)
        ]
        layer = folium.FeatureGroup(
            name=option["label"],
            show=True,
        )
        folium.PolyLine(
            locations=[[point[1], point[0]] for point in coordinates],
            color=color,
            weight=6 if option["selected"] else 4,
            opacity=0.9 if option["selected"] else 0.75,
            dash_array=None if option["selected"] else "8 5",
            tooltip=folium.Tooltip(tooltip_html, sticky=True),
        ).add_to(layer)
        layer.add_to(network_map)

    if all_coordinates:
        longitudes = [point[0] for point in all_coordinates]
        latitudes = [point[1] for point in all_coordinates]
        network_map.fit_bounds([
            [min(latitudes), min(longitudes)],
            [max(latitudes), max(longitudes)],
        ])

    rejected_attempts = (
        diagnostic.get("rejected_attempts", []) if diagnostic else []
    )
    rejected_html = "".join(
        "<li>Excluding edge "
        f"{html.escape(str(attempt['excluded_edge_id']))}: "
        f"{html.escape(str(attempt['reason'])[:240])}</li>"
        for attempt in rejected_attempts
    )
    if diagnostic is None:
        status_html = (
            "<p>Train 2761 was not present in the routes assigned during "
            "this run.</p>"
        )
    elif diagnostic.get("failure"):
        status_html = (
            "<p>Train 2761 could not be assigned: "
            f"{html.escape(str(diagnostic['failure']))}</p>"
        )
    else:
        status_html = (
            "<p>Alternatives are the best feasible routes found after "
            "excluding one sampled non-platform edge from the selected "
            "route. This is diagnostic exploration; only the selected "
            "route is assigned.</p>"
        )
    legend = f"""
    <div style="position:fixed;bottom:24px;left:24px;z-index:9999;
                background:white;padding:12px;border:1px solid #666;
                max-width:430px;max-height:48vh;overflow:auto;
                pointer-events:none">
      <b>Train 2761 route options</b><br>
      {status_html}
      <b>Preference order:</b> platform-track penalties, immediate
      reversals, switch/crossing penalties, then distance.<br>
      Hover over a route for node count, distance, reversals, penalties,
      and the first objective difference explaining the comparison.
      {f"<b>Unroutable edge exclusions:</b><ul>{rejected_html}</ul>" if rejected_html else ""}
    </div>
    """
    network_map.get_root().html.add_child(folium.Element(legend))
    if options:
        folium.LayerControl(collapsed=False).add_to(network_map)
    network_map.save(ensure_parent_directory(output_file))
    return Path(output_file)


def filter_assignments_by_core_station_traversal(
    assignments,
    route_graphs,
    core_stations_file=DEFAULT_CORE_STATIONS_FILE,
):
    """Keep constructed routes that traverse at least two distinct core stations."""
    core_stations = load_core_station_names(core_stations_file)
    retained_assignments = []
    retained_route_graphs = {}
    for assignment in assignments:
        train_id = str(assignment["train_id"])
        route_graph = route_graphs.get(train_id)
        if route_graph is None:
            raise ValueError(
                f"Constructed route graph for train {train_id!r} is missing"
            )

        traversed_stations = {
            station
            for _node, attributes in route_graph.nodes(data=True)
            if (station := _station_name(attributes.get("station")))
        }
        for first, second, attributes in route_graph.edges(data=True):
            station = _edge_station(
                route_graph,
                first,
                second,
                attributes,
            )
            if station:
                traversed_stations.add(station)
        traversed_stations.update(
            station
            for stop in assignment.get("station_stops", ())
            if (station := _station_name(stop.get("station")))
        )

        if len(traversed_stations & core_stations) < 2:
            continue
        retained_assignments.append(assignment)
        retained_route_graphs[train_id] = route_graph
    return retained_assignments, retained_route_graphs


def _time_window_label(start_time, end_time):
    if start_time is None:
        return "all assigned routes"
    return f"{start_time} to {end_time}"


def _time_window_identity(start_time, end_time):
    if start_time is None and end_time is None:
        return None
    if start_time is None or end_time is None:
        raise ValueError("Both time-window start and end must be specified")
    return (
        _time_seconds(start_time, "window start"),
        _time_seconds(end_time, "window end"),
    )


def _time_window_output_suffix(start_time, end_time):
    identity = _time_window_identity(start_time, end_time)
    if identity is None:
        return "all_day"

    def format_seconds(seconds):
        whole_seconds = int(seconds)
        hours, remainder = divmod(whole_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}-{minutes:02d}-{seconds:02d}"

    return (
        f"{format_seconds(identity[0])}_to_"
        f"{format_seconds(identity[1])}"
    )


def _path_with_time_window_suffix(output_path, suffix):
    path = Path(output_path)
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def cleanup_stale_route_construction_outputs(current_outputs=()):
    """Remove obsolete files produced by earlier route-construction runs."""
    managed_outputs = (
        (
            INTERNAL_ROUTES_DIR,
            (
                "case_study_route_graphs*.pkl",
                "case_study_station_graph*.gpickle",
                "case_study_station_junction_graph*.gpickle",
            ),
        ),
        (
            OUTPUT_ROUTE_CONSTRUCTION_DIR,
            ("route_construction_unroutable_diagnostics*.csv",),
        ),
        (
            MAPS_DIR,
            ("route_construction_timetable_edge_train_counts*.html",),
        ),
        (
            SPECIFIC_MAPS_DIR,
            (
                "arnhem_centraal_directions_map*.html",
                "route_2761_options*.html",
            ),
        ),
    )
    cleanup_stale_output_files(
        (
            (output_directory, pattern)
            for output_directory, patterns in managed_outputs
            for pattern in patterns
        ),
        keep_paths=current_outputs,
    )


def construct_timetable_routes_for_time_windows(
    time_windows,
    clean_stale_outputs=False,
    **construction_options,
):
    """Construct each case, reusing per-route assignments by Arnhem variant."""
    windows = list(time_windows)
    if not windows:
        raise ValueError("At least one time window must be specified")

    identities = []
    for window in windows:
        if len(window) != 2:
            raise ValueError(
                f"Each time window must have a start and end: {window!r}"
            )
        identities.append(_time_window_identity(*window))
    if len(set(identities)) != len(identities):
        raise ValueError("Time windows must be unique")

    if not ACTIVE_CASE_STUDY_SCENARIOS:
        raise ValueError("At least one active case-study scenario is required")
    arnhem_platform_variants = tuple(dict.fromkeys(
        scenario[2] for scenario in ACTIVE_CASE_STUDY_SCENARIOS
    ))

    output_defaults = {
        "route_graph_output": DEFAULT_ROUTE_GRAPHS,
        "station_graph_output": DEFAULT_STATION_GRAPH,
        "station_junction_graph_output": DEFAULT_STATION_JUNCTION_GRAPH,
        "diagnostic_output": DEFAULT_ROUTE_DIAGNOSTICS,
        "edge_train_count_map_output": DEFAULT_EDGE_TRAIN_COUNT_MAP,
        "route_2761_options_map_output": DEFAULT_ROUTE_2761_OPTIONS_MAP,
        "arnhem_direction_map_output": DEFAULT_ARNHEM_DIRECTION_MAP,
    }
    prepared_cases = []
    route_graph_outputs = set()
    for start_time, end_time in windows:
        for alternate_arnhem_platforms in arnhem_platform_variants:
            options = dict(construction_options)
            options["time_window_start"] = start_time
            options["time_window_end"] = end_time
            options["alternate_arnhem_platforms"] = (
                alternate_arnhem_platforms
            )
            if "additional_route_files" not in options:
                options["additional_route_files"] = (
                    (DEFAULT_MAGLEV_ROUTES,)
                    if options.get("new_routes_file") is not None
                    else ()
                )

            time_window_suffix = _time_window_output_suffix(
                start_time,
                end_time,
            )
            route_graph_base = options.get(
                "route_graph_output",
                DEFAULT_ROUTE_GRAPHS,
            )
            options["route_graph_output"] = case_study_route_graph_path(
                route_graph_base,
                "all",
                "all",
                time_window_suffix,
                alternate_arnhem_platforms,
            )
            for (
                maglev_selection,
                freight_selection,
                scenario_alternate_arnhem,
            ) in ACTIVE_CASE_STUDY_SCENARIOS:
                route_graph_outputs.add(
                    case_study_route_graph_path(
                        route_graph_base,
                        maglev_selection,
                        freight_selection,
                        time_window_suffix,
                        scenario_alternate_arnhem,
                    )
                )

            suffix_parts = []
            if len(windows) > 1:
                suffix_parts.append(
                    _time_window_output_suffix(start_time, end_time)
                )
            if alternate_arnhem_platforms:
                suffix_parts.append("arnhem_alternate")
            if suffix_parts:
                suffix = "_".join(suffix_parts)
                for parameter, default_path in output_defaults.items():
                    if parameter == "route_graph_output":
                        continue
                    output_path = options.get(parameter, default_path)
                    if output_path is None:
                        continue
                    options[parameter] = _path_with_time_window_suffix(
                        output_path,
                        suffix,
                    )

            variant = (
                "arnhem_alternate"
                if alternate_arnhem_platforms
                else "main"
            )
            prepared_cases.append((
                start_time,
                end_time,
                variant,
                options,
                route_graph_base,
            ))

    if clean_stale_outputs:
        current_outputs = list(route_graph_outputs)
        current_outputs.extend([
            options.get(parameter, default_path)
            for _, _, _, options, _ in prepared_cases
            for parameter, default_path in output_defaults.items()
            if (
                parameter != "route_graph_output"
                and options.get(parameter, default_path) is not None
            )
        ])
        cleanup_stale_route_construction_outputs(current_outputs)

    results = {}
    route_assignment_caches = {
        "main": {},
        "arnhem_alternate": {},
    }
    for (
        start_time,
        end_time,
        variant,
        options,
        route_graph_base,
    ) in prepared_cases:
        window_results = results.setdefault(
            (start_time, end_time),
            {},
        )
        options["route_assignment_cache"] = (
            route_assignment_caches[variant]
        )
        assignments = construct_timetable_routes(**options)
        window_results[variant] = assignments
        route_graph_file = Path(options["route_graph_output"])
        with route_graph_file.open("rb") as handle:
            route_graphs = pickle.load(handle)
        time_window_suffix = _time_window_output_suffix(
            start_time,
            end_time,
        )
        for (
            maglev_selection,
            freight_selection,
            scenario_alternate_arnhem,
        ) in ACTIVE_CASE_STUDY_SCENARIOS:
            if scenario_alternate_arnhem != (variant == "arnhem_alternate"):
                continue
            if (
                maglev_selection == "all"
                and freight_selection == "all"
            ):
                continue
            filtered_route_graphs = filter_route_graphs_by_train_count(
                route_graphs,
                maglev_selection,
                freight_selection,
            )
            filtered_route_graph_file = case_study_route_graph_path(
                route_graph_base,
                maglev_selection,
                freight_selection,
                time_window_suffix,
                scenario_alternate_arnhem,
            )
            write_route_graphs(
                filtered_route_graphs,
                filtered_route_graph_file,
            )
    print(
        f"Generated {len(route_graph_outputs):,} case-study route graphs "
        "across the requested train, time-window, and Arnhem variants."
    )
    return results


def construct_timetable_routes(
    existing_timetable=DEFAULT_EXISTING_TIMETABLE,
    new_routes_file=None,
    required_edges_file=DEFAULT_REQUIRED_EDGES,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    minimum_junction_angle=90.0,
    time_window_start=DEFAULT_TIME_WINDOW_START,
    time_window_end=DEFAULT_TIME_WINDOW_END,
    route_graph_output=DEFAULT_ROUTE_GRAPHS,
    station_graph_output=DEFAULT_STATION_GRAPH,
    station_junction_graph_output=DEFAULT_STATION_JUNCTION_GRAPH,
    diagnostic_output=DEFAULT_ROUTE_DIAGNOSTICS,
    edge_train_count_map_output=DEFAULT_EDGE_TRAIN_COUNT_MAP,
    route_2761_options_map_output=DEFAULT_ROUTE_2761_OPTIONS_MAP,
    arnhem_direction_map_output=DEFAULT_ARNHEM_DIRECTION_MAP,
    alternate_arnhem_platforms=False,
    minimum_core_stops=None,
    additional_route_files=(),
    route_assignment_cache=None,
):
    """Build timetable graphs, optionally requiring core-area station calls."""
    routes = load_route_inputs(
        existing_timetable,
        new_routes_file,
        additional_route_files=additional_route_files,
    )
    if minimum_core_stops is not None:
        routes = filter_routes_by_minimum_core_stops(
            routes,
            minimum_core_stops,
        )
    route_count_before_filter = len(routes)
    routes = filter_routes_for_case_study_window(
        routes,
        time_window_start,
        time_window_end,
    )
    print(
        f"Case-study stop/window criteria retained {len(routes):,} of "
        f"{route_count_before_filter:,} input routes."
    )

    required_edge_sequences = (
        load_required_edge_sequences(required_edges_file)
        if new_routes_file is not None
        else {}
    )
    diagnostics = []
    route_option_diagnostics = []
    assignments = assign_timetable_routes(
        routes,
        network_graph_file=network_graph_file,
        required_edge_sequences=required_edge_sequences,
        minimum_junction_angle=minimum_junction_angle,
        failure_diagnostics=diagnostics,
        route_option_diagnostics=route_option_diagnostics,
        alternate_arnhem_platforms=alternate_arnhem_platforms,
        route_assignment_cache=route_assignment_cache,
    )
    write_route_diagnostics(diagnostics, diagnostic_output)
    route_graphs = build_route_graphs(assignments, network_graph_file)
    constructed_count = len(assignments)
    assignments, route_graphs = filter_assignments_by_core_station_traversal(
        assignments,
        route_graphs,
    )
    print(
        f"Core-station traversal filter retained {len(assignments):,} of "
        f"{constructed_count:,} constructed routes."
    )
    retained_train_ids = {
        str(assignment["train_id"]) for assignment in assignments
    }
    route_option_diagnostics = [
        diagnostic
        for diagnostic in route_option_diagnostics
        if str(diagnostic.get("train_id")) in retained_train_ids
    ]
    for assignment in assignments:
        route_graph = route_graphs[assignment["train_id"]]
        route_graph.graph["stopping_node_ids"] = list(
            assignment["stopping_node_ids"]
        )
        route_graph.graph["is_additional_route"] = bool(
            assignment.get("_is_additional_route", False)
        )
        if assignment.get("source_train_id") is not None:
            route_graph.graph["source_train_id"] = (
                assignment["source_train_id"]
            )
    label_train_connections(route_graphs)
    write_route_graphs(route_graphs, route_graph_output)

    station_stops_by_train = {
        assignment["train_id"]: [
            stop["station"] for stop in assignment["station_stops"]
        ]
        for assignment in assignments
    }
    with Path(network_graph_file).open("rb") as handle:
        infrastructure_graph = pickle.load(handle)
    write_edge_train_count_map(
        assignments,
        infrastructure_graph,
        edge_train_count_map_output,
        _time_window_label(time_window_start, time_window_end),
    )
    write_arnhem_direction_map(
        assignments,
        infrastructure_graph,
        arnhem_direction_map_output,
        _time_window_label(time_window_start, time_window_end),
    )
    write_route_2761_options_map(
        route_option_diagnostics,
        infrastructure_graph,
        route_2761_options_map_output,
    )
    write_station_graph(
        build_station_graph(route_graphs, station_stops_by_train),
        station_graph_output,
    )
    write_station_graph(
        build_station_junction_graph(
            route_graphs,
            infrastructure_graph,
            station_stops_by_train,
        ),
        station_junction_graph_output,
    )
    return assignments


def construct_alternate_arnhem_timetable_routes(
    existing_timetable=DEFAULT_EXISTING_TIMETABLE,
    new_routes_file=DEFAULT_NEW_ROUTES,
    required_edges_file=DEFAULT_REQUIRED_EDGES,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    minimum_junction_angle=90.0,
    time_window_start=DEFAULT_TIME_WINDOW_START,
    time_window_end=DEFAULT_TIME_WINDOW_END,
):
    """Build a separate case-study output using alternate Arnhem platforms."""
    return construct_timetable_routes(
        existing_timetable=existing_timetable,
        new_routes_file=new_routes_file,
        required_edges_file=required_edges_file,
        network_graph_file=network_graph_file,
        minimum_junction_angle=minimum_junction_angle,
        time_window_start=time_window_start,
        time_window_end=time_window_end,
        route_graph_output=DEFAULT_ALTERNATE_ARNHEM_ROUTE_GRAPHS,
        station_graph_output=DEFAULT_ALTERNATE_ARNHEM_STATION_GRAPH,
        station_junction_graph_output=(
            DEFAULT_ALTERNATE_ARNHEM_STATION_JUNCTION_GRAPH
        ),
        diagnostic_output=DEFAULT_ALTERNATE_ARNHEM_ROUTE_DIAGNOSTICS,
        edge_train_count_map_output=(
            DEFAULT_ALTERNATE_ARNHEM_EDGE_TRAIN_COUNT_MAP
        ),
        route_2761_options_map_output=(
            DEFAULT_ALTERNATE_ARNHEM_ROUTE_2761_OPTIONS_MAP
        ),
        arnhem_direction_map_output=DEFAULT_ALTERNATE_ARNHEM_DIRECTION_MAP,
        alternate_arnhem_platforms=True,
        additional_route_files=(
            (DEFAULT_MAGLEV_ROUTES,)
            if new_routes_file is not None
            else ()
        ),
    )


def construct_core_two_stops_17_18_timetable_routes(
    existing_timetable=DEFAULT_EXISTING_TIMETABLE,
    new_routes_file=DEFAULT_NEW_ROUTES,
    required_edges_file=DEFAULT_REQUIRED_EDGES,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    minimum_junction_angle=90.0,
    alternate_arnhem_platforms=False,
):
    """Build separate outputs for routes with two core stops, one 17:00-18:00."""
    if alternate_arnhem_platforms:
        route_graph_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_ROUTE_GRAPHS
        )
        station_graph_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_STATION_GRAPH
        )
        station_junction_graph_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_STATION_JUNCTION_GRAPH
        )
        diagnostic_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_ROUTE_DIAGNOSTICS
        )
        edge_train_count_map_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_EDGE_TRAIN_COUNT_MAP
        )
        route_2761_options_map_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_ROUTE_2761_OPTIONS_MAP
        )
        arnhem_direction_map_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_DIRECTION_MAP
        )
    else:
        route_graph_output = DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_GRAPHS
        station_graph_output = DEFAULT_CORE_TWO_STOPS_17_18_STATION_GRAPH
        station_junction_graph_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_STATION_JUNCTION_GRAPH
        )
        diagnostic_output = DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_DIAGNOSTICS
        edge_train_count_map_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_EDGE_TRAIN_COUNT_MAP
        )
        route_2761_options_map_output = (
            DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_2761_OPTIONS_MAP
        )
        arnhem_direction_map_output = DEFAULT_CORE_TWO_STOPS_17_18_DIRECTION_MAP

    return construct_timetable_routes(
        existing_timetable=existing_timetable,
        new_routes_file=new_routes_file,
        required_edges_file=required_edges_file,
        network_graph_file=network_graph_file,
        minimum_junction_angle=minimum_junction_angle,
        time_window_start="17:00:00",
        time_window_end="18:00:00",
        minimum_core_stops=2,
        route_graph_output=route_graph_output,
        station_graph_output=station_graph_output,
        station_junction_graph_output=station_junction_graph_output,
        diagnostic_output=diagnostic_output,
        edge_train_count_map_output=edge_train_count_map_output,
        route_2761_options_map_output=route_2761_options_map_output,
        arnhem_direction_map_output=arnhem_direction_map_output,
        alternate_arnhem_platforms=alternate_arnhem_platforms,
        additional_route_files=(
            (DEFAULT_MAGLEV_ROUTES,)
            if new_routes_file is not None
            else ()
        ),
    )


def _construct_timetable_routes_without_additional_routes(
    existing_timetable,
    required_edges_file,
    network_graph_file,
    minimum_junction_angle,
    core_two_stops_17_18,
    alternate_arnhem_platforms,
):
    suffix = "without_additional_routes"
    if core_two_stops_17_18:
        suffix = f"core_two_stops_17_18_{suffix}"
    if alternate_arnhem_platforms:
        suffix = f"{suffix}_arnhem_alternate"

    route_graph_outputs = {
        (False, False): DEFAULT_NO_ADDITIONAL_ROUTE_GRAPHS,
        (False, True): DEFAULT_NO_ADDITIONAL_ALTERNATE_ARNHEM_ROUTE_GRAPHS,
        (True, False): DEFAULT_CORE_TWO_STOPS_17_18_NO_ADDITIONAL_ROUTE_GRAPHS,
        (True, True):
            DEFAULT_CORE_TWO_STOPS_17_18_NO_ADDITIONAL_ALTERNATE_ARNHEM_ROUTE_GRAPHS,
    }
    return construct_timetable_routes(
        existing_timetable=existing_timetable,
        new_routes_file=None,
        required_edges_file=required_edges_file,
        network_graph_file=network_graph_file,
        minimum_junction_angle=minimum_junction_angle,
        time_window_start=(
            "17:00:00"
            if core_two_stops_17_18
            else DEFAULT_TIME_WINDOW_START
        ),
        time_window_end=(
            "18:00:00"
            if core_two_stops_17_18
            else DEFAULT_TIME_WINDOW_END
        ),
        minimum_core_stops=2 if core_two_stops_17_18 else None,
        route_graph_output=route_graph_outputs[
            (core_two_stops_17_18, alternate_arnhem_platforms)
        ],
        station_graph_output=(
            INTERNAL_ROUTES_DIR / f"case_study_station_graph_{suffix}.gpickle"
        ),
        station_junction_graph_output=(
            INTERNAL_ROUTES_DIR
            / f"case_study_station_junction_graph_{suffix}.gpickle"
        ),
        diagnostic_output=(
            OUTPUT_ROUTE_CONSTRUCTION_DIR
            / f"route_construction_unroutable_diagnostics_{suffix}.csv"
        ),
        edge_train_count_map_output=(
            MAPS_DIR
            / f"route_construction_timetable_edge_train_counts_{suffix}.html"
        ),
        route_2761_options_map_output=(
            SPECIFIC_MAPS_DIR / f"route_2761_options_{suffix}.html"
        ),
        arnhem_direction_map_output=(
            SPECIFIC_MAPS_DIR / f"arnhem_centraal_directions_map_{suffix}.html"
        ),
        alternate_arnhem_platforms=alternate_arnhem_platforms,
    )


def construct_timetable_routes_without_additional_routes(
    existing_timetable=DEFAULT_EXISTING_TIMETABLE,
    required_edges_file=DEFAULT_REQUIRED_EDGES,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    minimum_junction_angle=90.0,
    alternate_arnhem_platforms=False,
):
    """Build the full case-study route set without additional route blocks."""
    return _construct_timetable_routes_without_additional_routes(
        existing_timetable=existing_timetable,
        required_edges_file=required_edges_file,
        network_graph_file=network_graph_file,
        minimum_junction_angle=minimum_junction_angle,
        core_two_stops_17_18=False,
        alternate_arnhem_platforms=alternate_arnhem_platforms,
    )


def construct_core_two_stops_17_18_timetable_routes_without_additional_routes(
    existing_timetable=DEFAULT_EXISTING_TIMETABLE,
    required_edges_file=DEFAULT_REQUIRED_EDGES,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    minimum_junction_angle=90.0,
    alternate_arnhem_platforms=False,
):
    """Build the 17:00-18:00 subset without additional route blocks."""
    return _construct_timetable_routes_without_additional_routes(
        existing_timetable=existing_timetable,
        required_edges_file=required_edges_file,
        network_graph_file=network_graph_file,
        minimum_junction_angle=minimum_junction_angle,
        core_two_stops_17_18=True,
        alternate_arnhem_platforms=alternate_arnhem_platforms,
    )


def _run_route_construction_diagnostics(
    existing_timetable,
    new_routes_file,
    required_edges_file,
    network_graph_file,
    minimum_junction_angle,
    time_window_start,
    time_window_end,
    diagnostic_output,
    edge_train_count_map_output,
    arnhem_direction_map_output,
    route_2761_options_map_output,
    alternate_arnhem_platforms=False,
    additional_route_files=(),
):
    routes = load_route_inputs(
        existing_timetable,
        new_routes_file,
        additional_route_files=additional_route_files,
    )
    route_count_before_filter = len(routes)
    routes = filter_routes_for_case_study_window(
        routes,
        time_window_start,
        time_window_end,
    )
    print(
        f"Case-study stop/window criteria retained {len(routes):,} of "
        f"{route_count_before_filter:,} input routes."
    )
    required_edge_sequences = (
        load_required_edge_sequences(required_edges_file)
        if new_routes_file is not None
        else {}
    )
    diagnostics = []
    route_option_diagnostics = []
    assignments = assign_timetable_routes(
        routes,
        network_graph_file=network_graph_file,
        required_edge_sequences=required_edge_sequences,
        minimum_junction_angle=minimum_junction_angle,
        failure_diagnostics=diagnostics,
        route_option_diagnostics=route_option_diagnostics,
        alternate_arnhem_platforms=alternate_arnhem_platforms,
    )
    constructed_count = len(assignments)
    diagnostic_route_graphs = build_route_graphs(
        assignments,
        network_graph_file,
    )
    assignments, _ = filter_assignments_by_core_station_traversal(
        assignments,
        diagnostic_route_graphs,
    )
    print(
        f"Core-station traversal filter retained {len(assignments):,} "
        f"of {constructed_count:,} constructed routes."
    )
    retained_train_ids = {
        str(assignment["train_id"]) for assignment in assignments
    }
    route_option_diagnostics = [
        diagnostic
        for diagnostic in route_option_diagnostics
        if str(diagnostic.get("train_id")) in retained_train_ids
    ]
    with Path(network_graph_file).open("rb") as handle:
        infrastructure_graph = pickle.load(handle)
    write_edge_train_count_map(
        assignments,
        infrastructure_graph,
        edge_train_count_map_output,
        _time_window_label(time_window_start, time_window_end),
    )
    write_arnhem_direction_map(
        assignments,
        infrastructure_graph,
        arnhem_direction_map_output,
        _time_window_label(time_window_start, time_window_end),
    )
    write_route_2761_options_map(
        route_option_diagnostics,
        infrastructure_graph,
        route_2761_options_map_output,
    )
    write_route_diagnostics(diagnostics, diagnostic_output)
    print(
        f"Assigned {len(assignments):,} of {len(routes):,} filtered "
        "routes."
    )
    print(
        f"Wrote {len(diagnostics):,} route diagnostics to "
        f"{diagnostic_output}."
    )
    print(f"Refreshed edge train-count map at {edge_train_count_map_output}.")
    print(
        "Refreshed Arnhem direction map at "
        f"{arnhem_direction_map_output}."
    )
    print(
        "Refreshed Route 2761 options map at "
        f"{route_2761_options_map_output}."
    )
    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--existing-timetable",
        default=DEFAULT_EXISTING_TIMETABLE,
    )
    parser.add_argument(
        "--new-routes",
        default=DEFAULT_NEW_ROUTES,
        help=(
            "Full route-block CSV containing arrival, departure, and "
            f"pass-through events (default: {DEFAULT_NEW_ROUTES}); Maglev "
            f"routes are also loaded from {DEFAULT_MAGLEV_ROUTES}"
        ),
    )
    parser.add_argument(
        "--required-edges",
        default=DEFAULT_REQUIRED_EDGES,
    )
    parser.add_argument("--network-graph", default=DEFAULT_NETWORK_GRAPH)
    parser.add_argument(
        "--time-window",
        nargs=2,
        action="append",
        metavar=("START", "END"),
        dest="time_windows",
        help=(
            "Inclusive local-time window; repeat this option to generate "
            "separate outputs for multiple windows"
        ),
    )
    parser.add_argument(
        "--minimum-junction-angle",
        type=float,
        default=90.0,
    )
    parser.add_argument(
        "--time-window-start",
        default=None,
        help=(
            "Inclusive local-time window start (HH:MM or HH:MM:SS; "
            "use with --time-window-end; ignored when repeated "
            "--time-window pairs are provided."
        ),
    )
    parser.add_argument(
        "--time-window-end",
        default=None,
        help=(
            "Inclusive local-time window end (HH:MM or HH:MM:SS; "
            "use with --time-window-start; ignored when repeated "
            "--time-window pairs are provided."
        ),
    )
    parser.add_argument("--route-graphs", default=DEFAULT_ROUTE_GRAPHS)
    parser.add_argument("--station-graph", default=DEFAULT_STATION_GRAPH)
    parser.add_argument(
        "--edge-train-count-map",
        default=DEFAULT_EDGE_TRAIN_COUNT_MAP,
        help=(
            "HTML map of assigned train counts per corridor edge "
            f"(default: {DEFAULT_EDGE_TRAIN_COUNT_MAP})"
        ),
    )
    parser.add_argument(
        "--arnhem-direction-map",
        default=DEFAULT_ARNHEM_DIRECTION_MAP,
        help=(
            "HTML map of eastbound and westbound use of Arnhem Centraal "
            f"platform tracks (default: {DEFAULT_ARNHEM_DIRECTION_MAP})"
        ),
    )
    parser.add_argument(
        "--route-2761-options-map",
        default=DEFAULT_ROUTE_2761_OPTIONS_MAP,
        help=(
            "HTML map of the selected route and sampled alternatives for "
            f"train 2761 (default: {DEFAULT_ROUTE_2761_OPTIONS_MAP})"
        ),
    )
    parser.add_argument(
        "--station-junction-graph",
        default=DEFAULT_STATION_JUNCTION_GRAPH,
    )
    parser.add_argument(
        "--diagnostic-output",
        help=(
            "Attempt route assignment and write failure diagnostics to CSV "
            "without writing route graphs"
        ),
    )
    args = parser.parse_args()
    if args.time_windows:
        if (
            args.time_window_start is not None
            or args.time_window_end is not None
        ):
            raise ValueError(
                "Use either repeated --time-window pairs or the legacy "
                "--time-window-start/--time-window-end options, not both"
            )
        time_windows = [tuple(window) for window in args.time_windows]
    else:
        if (args.time_window_start is None) != (
            args.time_window_end is None
        ):
            raise ValueError(
                "Both time-window start and end must be specified"
            )
        if args.time_window_start is None:
            time_windows = list(DEFAULT_TIME_WINDOWS)
        else:
            time_windows = [(
                args.time_window_start,
                args.time_window_end,
            )]
    window_identities = [
        _time_window_identity(start, end)
        for start, end in time_windows
    ]
    if len(set(window_identities)) != len(window_identities):
        raise ValueError("Time windows must be unique")

    if args.diagnostic_output:
        diagnostic_cases = []
        diagnostic_arnhem_variants = tuple(dict.fromkeys(
            scenario[2] for scenario in ACTIVE_CASE_STUDY_SCENARIOS
        ))
        for start_time, end_time in time_windows:
            for alternate_arnhem_platforms in diagnostic_arnhem_variants:
                output_paths = {
                    "diagnostic_output": args.diagnostic_output,
                    "edge_train_count_map_output": args.edge_train_count_map,
                    "arnhem_direction_map_output": args.arnhem_direction_map,
                    "route_2761_options_map_output": (
                        args.route_2761_options_map
                    ),
                }
                suffix_parts = []
                if len(time_windows) > 1:
                    suffix_parts.append(
                        _time_window_output_suffix(start_time, end_time)
                    )
                if alternate_arnhem_platforms:
                    suffix_parts.append("arnhem_alternate")
                if suffix_parts:
                    suffix = "_".join(suffix_parts)
                    output_paths = {
                        key: _path_with_time_window_suffix(path, suffix)
                        for key, path in output_paths.items()
                    }
                diagnostic_cases.append(
                    (
                        start_time,
                        end_time,
                        alternate_arnhem_platforms,
                        output_paths,
                    )
                )
        current_diagnostic_outputs = [
            output_path
            for _, _, _, output_paths in diagnostic_cases
            for output_path in output_paths.values()
        ]
        cleanup_stale_output_files(
            (
                (
                    OUTPUT_ROUTE_CONSTRUCTION_DIR,
                    "route_construction_unroutable_diagnostics*.csv",
                ),
                (
                    MAPS_DIR,
                    "route_construction_timetable_edge_train_counts*.html",
                ),
                (
                    SPECIFIC_MAPS_DIR,
                    "arnhem_centraal_directions_map*.html",
                ),
                (SPECIFIC_MAPS_DIR, "route_2761_options*.html"),
            ),
            keep_paths=current_diagnostic_outputs,
        )
        for (
            start_time,
            end_time,
            alternate_arnhem_platforms,
            output_paths,
        ) in diagnostic_cases:
            _run_route_construction_diagnostics(
                existing_timetable=args.existing_timetable,
                new_routes_file=args.new_routes,
                required_edges_file=args.required_edges,
                network_graph_file=args.network_graph,
                minimum_junction_angle=args.minimum_junction_angle,
                time_window_start=start_time,
                time_window_end=end_time,
                alternate_arnhem_platforms=(
                    alternate_arnhem_platforms
                ),
                additional_route_files=(
                    (DEFAULT_MAGLEV_ROUTES,)
                    if args.new_routes is not None
                    else ()
                ),
                **output_paths,
            )
        return

    results = construct_timetable_routes_for_time_windows(
        time_windows,
        clean_stale_outputs=True,
        existing_timetable=args.existing_timetable,
        new_routes_file=args.new_routes,
        required_edges_file=args.required_edges,
        network_graph_file=args.network_graph,
        minimum_junction_angle=args.minimum_junction_angle,
        route_graph_output=args.route_graphs,
        station_graph_output=args.station_graph,
        station_junction_graph_output=args.station_junction_graph,
        edge_train_count_map_output=args.edge_train_count_map,
        arnhem_direction_map_output=args.arnhem_direction_map,
        route_2761_options_map_output=args.route_2761_options_map,
    )
    for (start_time, end_time), variants in results.items():
        for variant, assignments in variants.items():
            print(
                f"Generated {len(assignments):,} retained routes for "
                f"{_time_window_label(start_time, end_time)} "
                f"({variant})."
            )


if __name__ == "__main__":
    main()