"""
TO DO

Verify cant angle stuff
Verify slope angle stuff


"""


import csv
import pandas as pd
import math
import pickle
import re
import shutil
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path
import numpy as np
import networkx as nx
import scipy.interpolate as interp
from scipy.spatial import cKDTree
import geopandas as gpd
import folium
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point
from shapely.ops import transform as transform_geometry
from pyproj import Transformer

from Display_Routes import build_used_routes_network
from route_schedule_inputs import parse_full_route_blocks
from case_study_routes import ACTIVE_CASE_STUDY_SCENARIOS
from project_paths import (
    INPUT_ROLLING_STOCK_DIR,
    IMAGES_DIR,
    INTERNAL_NETWORK_DIR,
    INTERNAL_ROUTES_DIR,
    INTERNAL_RUNNING_TIME_DIR,
    INTERNAL_SCHEDULES_DIR,
    OUTPUT_RUNNING_TIME_DIR,
    OUTPUT_SCHEDULE_EXPORT_DIR,
    INPUT_SCHEDULES_DIR,
    SPECIFIC_MAPS_DIR,
    cleanup_stale_output_files,
    clear_generated_output_directory,
    ensure_parent_directory,
)


ROUTE_GRAPH_FILE = INTERNAL_ROUTES_DIR / "case_study_route_graphs.pkl"
EXISTING_ROUTE_STOPS_FILE = (
    OUTPUT_SCHEDULE_EXPORT_DIR / "ns_station_schedule_2026-12-01_routes.csv"
)
NEW_ROUTE_STOPS_FILE = INPUT_SCHEDULES_DIR / "new_rail_routes_full.csv"
MAGLEV_ROUTE_STOPS_FILE = INPUT_SCHEDULES_DIR / "new_rail_routes_maglev.csv"
ROUTE_DATA_FILE = INPUT_ROLLING_STOCK_DIR / "route_data.csv"
GTFS_SCHEDULE_FILE = INTERNAL_SCHEDULES_DIR / "ns_station_schedule.parquet"
ROLLING_STOCK_DATA_FILE = INPUT_ROLLING_STOCK_DIR / "rolling_stock_data.csv"
INFRASTRUCTURE_GRAPH_FILE = INTERNAL_NETWORK_DIR / "case_study_network.gpickle"
RESULTS_FILE = OUTPUT_RUNNING_TIME_DIR / "running_time_results.csv"
NODE_RESULTS_FILE = INTERNAL_RUNNING_TIME_DIR / "running_time_between_nodes.parquet"
BRAKING_TIME_FILE = INTERNAL_RUNNING_TIME_DIR / "braking_times_by_node.parquet"
ROUTE_ERRORS_FILE = OUTPUT_RUNNING_TIME_DIR / "running_time_errors.csv"
ROUTE_DATA_FOLDER = INTERNAL_RUNNING_TIME_DIR / "by_route"
ROUTE_MAP_FOLDER = SPECIFIC_MAPS_DIR / "route_speed_maps"
CURVATURE_RADIUS_MAP_FILE = (
    ROUTE_MAP_FOLDER / "maglev_curvature_radius.html"
)
SPEED_PROFILE_IMAGE_DIR = IMAGES_DIR / "speed_profiles"
METRIC_CRS = "EPSG:28992"
MAX_LATERAL_ACCELERATION_G = 0.15
MAX_MAGLEV_LATERAL_ACCELERATION_G = 0.102
MAX_MAGLEV_CANT_ANGLE_RADIANS = math.radians(12)
train_type = "conventional"
ROUTE_TRAVEL_TIME_CACHE = {}
ROUTE_NUMBER_CACHE = {}
SAVED_ROUTE_VISUALIZATION_SIGNATURES = set()


def load_route_station_stops(csv_file):
    """Return only arrival/departure stations from the timetable CSV."""
    with open(csv_file, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route file {csv_file!r} is empty")

    full_route_blocks = parse_full_route_blocks(rows, csv_file)
    if full_route_blocks is not None:
        station_stops = {}
        for train_id, events in full_route_blocks.items():
            stops = []
            for event in events:
                event_type = " ".join(
                    event["event"].casefold().replace("-", " ").split()
                )
                if event_type not in {"arrive", "arrival", "depart", "departure"}:
                    continue
                station = event["station"]
                if not stops or stops[-1] != station:
                    stops.append(station)
            if not stops:
                raise ValueError(
                    f"Train {train_id!r} has no arrival/departure stations "
                    f"in {csv_file!r}"
                )
            station_stops[train_id] = stops
        return station_stops

    event_blocks = []
    for time_column, header in enumerate(rows[0]):
        if (
            header.strip().casefold() == "time"
            and time_column >= 2
            and time_column + 1 < len(rows[0])
            and rows[0][time_column + 1].strip().casefold() == "platform"
        ):
            station_column = time_column - 1
            train_id = rows[0][station_column].strip()
            if train_id:
                event_blocks.append((station_column, train_id))

    station_stops = {}
    if event_blocks:
        for station_column, train_id in event_blocks:
            stops = []
            for row in rows[1:]:
                if station_column >= len(row):
                    continue
                station = row[station_column].strip()
                if station and (not stops or stops[-1] != station):
                    stops.append(station)
            station_stops[train_id] = stops
    else:
        for column, header in enumerate(rows[0]):
            train_id = header.strip()
            if not train_id:
                continue
            stops = []
            for row in rows[1:]:
                if column >= len(row):
                    continue
                station = row[column].strip()
                if station and (not stops or stops[-1] != station):
                    stops.append(station)
            station_stops[train_id] = stops
    if not station_stops:
        raise ValueError(f"No train station stops found in {csv_file!r}")
    return station_stops


def load_route_station_stops_files(*csv_files):
    """Merge station stops from multiple timetable CSV files."""
    if not csv_files:
        raise ValueError("At least one station-stop CSV file is required")
    station_stops = {}
    for csv_file in csv_files:
        for train_id, stops in load_route_station_stops(csv_file).items():
            if train_id in station_stops:
                raise ValueError(
                    f"Train ID {train_id} appears in multiple station-stop "
                    f"files"
                )
            station_stops[train_id] = stops
    return station_stops


def load_route_event_endpoints(csv_file):
    """Return each full-route block's first and last station event."""
    with open(csv_file, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route file {csv_file!r} is empty")
    route_blocks = parse_full_route_blocks(rows, csv_file)
    if route_blocks is None:
        return {}

    endpoints = {}
    for train_id, events in route_blocks.items():
        stations = [event["station"] for event in events if event["station"]]
        if not stations:
            raise ValueError(
                f"Train {train_id!r} has no station events in {csv_file!r}"
            )
        endpoints[train_id] = (stations[0], stations[-1])
    return endpoints


def load_route_stop_durations(csv_file=ROUTE_DATA_FILE):
    """Return the scheduled stop duration in seconds for each train route."""
    with open(csv_file, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route data file {csv_file!r} is empty")

    duration_row = next(
        (
            row for row in rows
            if row and row[0].strip().lower() == "stop duration (s)"
        ),
        None,
    )
    if duration_row is None:
        raise ValueError(
            f"Route data file {csv_file!r} has no stop duration row"
        )

    stop_durations = {}
    for column, route_id in enumerate(rows[0][1:], start=1):
        route_id = route_id.strip()
        if not route_id:
            continue
        try:
            stop_durations[route_id] = float(duration_row[column])
        except (IndexError, ValueError) as error:
            raise ValueError(
                f"Invalid stop duration for route {route_id!r}"
            ) from error
    if not stop_durations:
        raise ValueError(f"No route stop durations found in {csv_file!r}")
    return stop_durations


def load_route_train_types(csv_file=ROUTE_DATA_FILE):
    """Return the rolling-stock type for each train route."""
    with open(csv_file, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route data file {csv_file!r} is empty")
    type_row = next(
        (
            row for row in rows
            if row and row[0].strip().lower() == "train type"
        ),
        None,
    )
    if type_row is None:
        raise ValueError(f"Route data file {csv_file!r} has no train type row")
    train_types = {}
    for column, route_id in enumerate(rows[0][1:], start=1):
        route_id = route_id.strip()
        if not route_id:
            continue
        try:
            train_types[route_id] = type_row[column].strip()
        except IndexError as error:
            raise ValueError(
                f"Invalid train type for route {route_id!r}"
            ) from error
    if not train_types:
        raise ValueError(f"No route train types found in {csv_file!r}")
    return train_types


def load_gtfs_route_train_types(parquet_file=GTFS_SCHEDULE_FILE):
    """Map known GTFS service classes to their assumed rolling-stock types."""
    frame = pd.read_parquet(parquet_file)
    required_columns = {"route_id", "service_type"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"GTFS schedule {parquet_file!r} is missing columns "
            f"{', '.join(sorted(missing_columns))}; rerun the schedule exporter"
        )

    service_types_by_route = {}
    for route_id, service_type in zip(
        frame["route_id"],
        frame["service_type"],
    ):
        if pd.isna(route_id) or pd.isna(service_type):
            raise ValueError(
                f"GTFS schedule {parquet_file!r} contains a missing route ID "
                "or service type"
            )
        route_id = str(route_id).strip()
        service_type = " ".join(str(service_type).strip().casefold().split())
        if not route_id or not service_type:
            raise ValueError(
                f"GTFS schedule {parquet_file!r} contains an empty route ID "
                "or service type"
            )
        service_types_by_route.setdefault(route_id, set()).add(service_type)

    train_types = {}
    for route_id, service_types in service_types_by_route.items():
        if len(service_types) != 1:
            raise ValueError(
                f"GTFS schedule {parquet_file!r} has conflicting service "
                f"types for route {route_id!r}: "
                f"{', '.join(sorted(service_types))}"
            )
        service_type = next(iter(service_types))
        if service_type.startswith("sprinter"):
            train_types[route_id] = "SLT-6"
        elif service_type.startswith(("re", "rs")):
            train_types[route_id] = "SLT-6"
        elif service_type.startswith("intercity") or (
            service_type.startswith("ic")
            and not service_type.startswith("ice")
        ):
            train_types[route_id] = "VIRM-6"
    return train_types


def _route_source_train_id(route_graph, train_id):
    graph_metadata = getattr(route_graph, "graph", {})
    return str(graph_metadata.get("source_train_id") or train_id).strip()


def _route_input_for_train(
    input_by_train,
    train_id,
    route_graph,
    default=None,
):
    for candidate in (
        train_id,
        str(train_id),
        _route_source_train_id(route_graph, train_id),
    ):
        if candidate in input_by_train:
            return input_by_train[candidate]
    return default


def apply_train_number_rolling_stock_overrides(
    route_graphs,
    station_stops_by_train,
    train_types_by_train,
    route_endpoints_by_train=None,
):
    """Apply rolling-stock rules for maglev and Amsterdam freight trains."""
    resolved_types = dict(train_types_by_train)
    amsterdam_centraal = "amsterdam centraal"
    route_endpoints_by_train = route_endpoints_by_train or {}
    for train_id in route_graphs:
        route_graph = route_graphs[train_id]
        train_number = _route_source_train_id(route_graph, train_id)
        train_number_prefix = train_number[:1].casefold()
        if train_number_prefix == "m":
            resolved_types[train_id] = "Maglev"
            continue
        if train_number_prefix != "f":
            continue

        endpoints = (
            route_endpoints_by_train.get(train_id)
            or route_endpoints_by_train.get(train_number)
        )
        if endpoints is None:
            station_stops = _route_input_for_train(
                station_stops_by_train,
                train_id,
                route_graph,
            )
            if station_stops is None:
                station_stops = ()
            if not station_stops:
                continue
            endpoints = (station_stops[0], station_stops[-1])
        first_station, last_station = (
            " ".join(str(station).strip().casefold().split())
            for station in endpoints
        )
        if first_station == amsterdam_centraal:
            resolved_types[train_id] = "Freight Train Full"
        elif last_station == amsterdam_centraal:
            resolved_types[train_id] = "Freight Train Empty"
    return resolved_types


def load_rolling_stock_data(csv_file=ROLLING_STOCK_DATA_FILE):
    """Load rolling-stock attributes and their composite aggregation rules."""
    frame = pd.read_csv(csv_file, index_col=0, encoding="utf-8-sig")
    normalized_rows = {
        str(index).strip().casefold().replace("_", " "): index
        for index in frame.index
        if not pd.isna(index) and str(index).strip()
    }
    if "max speed (km/h)" not in normalized_rows:
        raise ValueError(
            f"Rolling-stock file {csv_file!r} has no maximum-speed row"
        )
    behaviour_column = next(
        (
            column for column in frame.columns
            if str(column).strip().casefold() == "combined behaviour"
        ),
        None,
    )
    if behaviour_column is None:
        raise ValueError(
            f"Rolling-stock file {csv_file!r} has no Combined Behaviour column"
        )
    return frame, normalized_rows, behaviour_column

    """Numerically calculate braking time from ``speed_limit`` to zero.

    The braking force is combined with Davis resistance for conventional
    trains and aerodynamic resistance for maglev trains.
    """
    attributes = resolve_rolling_stock_attributes(
        train_type,
        rolling_stock_data,
    )
    brake_acceleration = attributes.get("brake acceleration (m/s^2)")
    if brake_acceleration is None or brake_acceleration <= 0:
        raise ValueError(
            f"Rolling-stock data for {train_type!r} has no positive "
            "brake acceleration"
        )
    speed_limit = float(speed_limit)
    if not np.isfinite(speed_limit) or speed_limit < 0:
        raise ValueError("speed_limit must be finite and non-negative")
    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("time_step must be finite and positive")
    if speed_limit == 0:
        return 0.0

    mass = attributes["mass (kg)"]
    rotating_factor = attributes.get("rotating mass factor", 1.0)
    brake_force = brake_acceleration * rotating_factor * mass
    normalized_type = str(train_type).strip().casefold()
    if normalized_type == "maglev":
        required = ("drag coefficient", "width (m)", "height (m)")
        if any(attributes.get(name) is None for name in required):
            raise ValueError(
                f"Maglev type {train_type!r} lacks aerodynamic data"
            )
        air_density = 1.204
        frontal_area = attributes["width (m)"] * attributes["height (m)"]

        def resistance(speed):
            return calculate_air_resistance(
                speed,
                attributes["drag coefficient"],
                air_density,
                frontal_area,
            )
    else:
        required = (
            "constant resistance (n)",
            "linear resistance (ns/m)",
            "quadratic resistance (ns^2/m^2)",
        )
        if any(attributes.get(name) is None for name in required):
            raise ValueError(
                f"Conventional type {train_type!r} lacks Davis resistance data"
            )

        def resistance(speed):
            return calculate_davis_resistance(attributes, speed)

    _velocities, _distances, times = get_brake_curve(
        0,
        speed_limit,
        0.0,
        brake_force,
        mass,
        9.81,
        np.array([0.0]),
        rotating_factor,
        resistance,
        dt=time_step,
        return_times=True,
    )
    return float(times[-1]) if times else 0.0
    """Return normalized-route nodes at every speed-limit change."""
    distances = np.asarray(results[7], dtype=float)
    speed_limits = np.asarray(results[10], dtype=float)
    change_points = find_speed_limit_changes(speed_limits)
    return [
        {
            "node": index + 1,
            "index": int(point),
            "distance": float(distances[point]),
            "previous_speed_limit": float(speed_limits[point - 1]),
        }
        for index, point in enumerate(change_points)
        if point > 0
    ]

# Write braking times to a Parquet file.
def write_braking_time_parquet(route_data_by_train, train_types_by_train, rolling_stock_data, output_file=BRAKING_TIME_FILE,):
    """Write stopping times before every node in each train route.

    Rows are ordered route-node ordinals and columns are train routes. Each
    cell is the time in seconds to stop from the preceding route node's speed
    limit using that route's rolling-stock type. The first route node has no
    preceding node and therefore receives a braking time of zero.
    """
    route_nodes = {}
    braking_times_by_profile = {}
    for train_id, (_route_network, results) in route_data_by_train.items():
        train_type = train_types_by_train.get(train_id)
        if train_type is None:
            raise KeyError(f"No train type found for route {train_id!r}")
        all_route_nodes = results[13]
        available_node_ids = {
            route_node["node_id"] for route_node in all_route_nodes
        }
        missing_pass_through_nodes = [
            stop.get("node_id")
            for stop in _route_network.graph.get("pass_through_stops", ())
            if stop.get("node_id") not in available_node_ids
        ]
        if missing_pass_through_nodes:
            raise ValueError(
                f"Route {train_id!r} has pass-through node(s) missing from "
                f"the braking profile: {missing_pass_through_nodes}"
            )
        profile_key = (
            id(results),
            str(train_type).strip().casefold(),
        )
        if profile_key in braking_times_by_profile:
            route_nodes[train_id] = braking_times_by_profile[profile_key]
            continue

        speed_limits = np.asarray(results[10], dtype=float)
        alphas_uniform = np.asarray(results[8], dtype=float)
        distances = np.asarray(results[7], dtype=float)
        attributes = resolve_rolling_stock_attributes(
            train_type,
            rolling_stock_data,
        )
        mass = attributes["mass (kg)"]
        rotating_factor = attributes.get("rotating mass factor", 1.0)
        brake_force = (
            attributes["brake acceleration (m/s^2)"]
            * rotating_factor
            * mass
        )
        is_maglev = all(
            component.strip().casefold() == "maglev"
            for component in str(train_type).split("+")
        )
        resistance_function = _create_resistance_function(
            attributes,
            is_maglev,
        )
        route_node_times = {}
        for node_index, route_node in enumerate(all_route_nodes):
            if node_index == 0:
                route_node_times[route_node["node_id"]] = 0.0
                continue

            previous_node_distance = all_route_nodes[node_index - 1]["distance"]
            previous_speed_limit = float(np.interp(
                previous_node_distance,
                distances,
                speed_limits,
            ))
            brake_index = min(
                len(alphas_uniform) - 1,
                max(
                    1,
                    int(np.searchsorted(
                        distances,
                        previous_node_distance,
                        side="left",
                    )),
                ),
            )
            if previous_speed_limit <= 0:
                route_node_times[route_node["node_id"]] = 0.0
            else:
                route_node_times[route_node["node_id"]] = (
                    _calculate_braking_time_to_target(
                        previous_speed_limit,
                        0.0,
                        brake_force,
                        mass,
                        9.81,
                        alphas_uniform[brake_index - 1],
                        rotating_factor,
                        resistance_function,
                        dt=0.1,
                    )
                )
        route_nodes[train_id] = route_node_times
        braking_times_by_profile[profile_key] = route_node_times

    route_ids = list(route_nodes)
    node_ids = sorted({
        node_id
        for values in route_nodes.values()
        for node_id in values
    })
    output = pd.DataFrame(
        [
            [
                f"Node {node_id}",
                *[
                    values.get(node_id, np.nan)
                    for values in (
                        route_nodes[train_id] for train_id in route_ids
                    )
                ],
            ]
            for node_id in node_ids
        ],
        columns=["Node"] + [f"Route {train_id}" for train_id in route_ids],
    )
    ensure_parent_directory(output_file)
    output.to_parquet(output_file, index=False)

#handles multiple train sets being coupled together
def resolve_rolling_stock_attributes(vehicle_type, rolling_stock_data,):
    """Resolve a single or combined vehicle type using the CSV rules."""
    frame, normalized_rows, behaviour_column = rolling_stock_data
    is_combined_vehicle = "+" in str(vehicle_type)
    components = [
        component.strip()
        for component in str(vehicle_type).split("+")
        if component.strip()
    ]
    if not components:
        raise ValueError("Vehicle type cannot be empty")

    component_columns = {}
    for component in components:
        key = component.casefold()
        matches = [
            column for column in frame.columns
            if str(column).strip().casefold() == key
        ]
        if not matches:
            raise ValueError(
                f"Vehicle type {component!r} is not present in rolling-stock data"
            )
        component_columns[component] = matches[0]

    attributes = {}
    for normalized_row, row_name in normalized_rows.items():
        if normalized_row in {"combined behaviour", "sources"}:
            continue
        values = []
        for component in components:
            value = frame.at[row_name, component_columns[component]]
            if pd.isna(value) or not str(value).strip():
                continue
            try:
                values.append(float(value))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid {row_name!r} value for vehicle {component!r}"
                ) from error
        if not values:
            continue
        if not is_combined_vehicle or len(values) == 1:
            combined_value = values[0]
        else:
            behaviour = str(
                frame.at[row_name, behaviour_column]
            ).strip().casefold()
            if behaviour == "sum":
                combined_value = sum(values)
            elif behaviour == "min":
                combined_value = min(values)
            elif behaviour == "max":
                combined_value = max(values)
            elif behaviour == "give error if not equal":
                if not np.allclose(values, values[0]):
                    raise ValueError(
                        f"Cannot combine {vehicle_type!r}: values for "
                        f"{row_name!r} are not equal"
                    )
                combined_value = values[0]
            elif behaviour == "weighted average, based on length":
                length_row = normalized_rows.get("length (m)")
                if length_row is None:
                    raise ValueError(
                        f"Cannot combine {vehicle_type!r}: length data is "
                        f"required for {row_name!r}"
                    )
                lengths = [
                    float(frame.at[length_row, component_columns[component]])
                    for component in components
                ]
                if any(length <= 0 for length in lengths):
                    raise ValueError(
                        f"Cannot combine {vehicle_type!r}: length data must "
                        f"be positive for {row_name!r}"
                    )
                combined_value = np.average(values, weights=lengths)
            elif pd.isna(frame.at[row_name, behaviour_column]) and np.allclose(
                values,
                values[0],
            ):
                combined_value = values[0]
            else:
                raise ValueError(
                    f"Unsupported Combined Behaviour {behaviour!r} "
                    f"for {row_name!r}"
                )
        attributes[normalized_row] = combined_value
    return attributes


def _route_points(route_network, include_speed_limits=False, include_route_segments=False,):
    """Extract ordered x/y/z points and optional infrastructure limits."""
    def same_point(first, second):
        return math.hypot(
            float(first[0]) - float(second[0]),
            float(first[1]) - float(second[1]),
        ) <= 1e-6

    node_by_id = {
        attributes["node_id"]: node
        for node, attributes in route_network.nodes(data=True)
        if attributes.get("node_id") is not None
    }
    route_node_ids = route_network.graph.get("route_node_ids", ())
    waypoints = [node_by_id[node_id] for node_id in route_node_ids]
    if not waypoints:
        raise ValueError("Route network has no ordered route nodes")

    coordinates = []
    infrastructure_speed_limits = []
    route_segments = []
    assigned_edges = route_network.graph.get("assigned_edges", [])
    for segment_index, (start, end) in enumerate(zip(waypoints, waypoints[1:])):
        try:
            path = nx.shortest_path(route_network, start, end)
        except nx.NetworkXNoPath as error:
            raise ValueError(
                f"No directed path between route nodes {start!r} and {end!r}"
            ) from error
        segment_start = len(coordinates)
        segment_station = None
        segment_edges = []
        for first, second in zip(path, path[1:]):
            edge_data = route_network.get_edge_data(first, second)
            if not edge_data:
                raise ValueError(
                    f"Missing edge data for route edge {first!r}->{second!r}"
                )
            attributes = next(iter(edge_data.values()))
            if segment_station is None:
                segment_station = attributes.get("station")
            geometry = attributes.get("geometry")
            if not geometry:
                geometry = [first, second]
            edge_speed_limit_kmh = (
                _edge_speed_limit_kmh(attributes)
                if include_speed_limits
                else None
            )
            edge_speed_limits = (
                [
                    (
                        edge_speed_limit_kmh / 3.6
                        if edge_speed_limit_kmh is not None
                        else float("inf")
                    )
                ]
                * len(geometry)
                if include_speed_limits
                else []
            )
            if same_point(geometry[-1], first):
                geometry = list(reversed(geometry))
                edge_speed_limits.reverse()
            if not same_point(geometry[0], first):
                raise ValueError(
                    f"Edge geometry does not start at route node {first!r}"
                )
            shares_previous_point = (
                bool(coordinates)
                and same_point(geometry[0], coordinates[-1])
            )
            if shares_previous_point and not segment_edges:
                segment_start = len(coordinates) - 1
            edge_start = (
                len(coordinates) - 1
                if shares_previous_point
                else len(coordinates)
            )
            if shares_previous_point:
                if include_speed_limits and edge_speed_limits:
                    infrastructure_speed_limits[-1] = (
                        edge_speed_limits[0]
                    )
                geometry = geometry[1:]
                edge_speed_limits = edge_speed_limits[1:]
            coordinates.extend(geometry)
            if include_speed_limits:
                infrastructure_speed_limits.extend(edge_speed_limits)
            segment_edges.append({
                "edge_id": attributes.get("edge_id"),
                "origin": first,
                "destination": second,
                "start_index": edge_start,
                "end_index": len(coordinates) - 1,
            })

        if include_route_segments and len(coordinates) > segment_start:
            route_segments.append({
                "start_index": segment_start,
                "end_index": len(coordinates) - 1,
                "path_nodes": path,
                "station": segment_station,
                "edge_id": (
                    assigned_edges[segment_index]
                    if segment_index < len(assigned_edges)
                    else None
                ),
                "edges": segment_edges,
            })

    if len(coordinates) < 2:
        raise ValueError("Route network contains fewer than two input points")
    if include_speed_limits:
        result = coordinates, infrastructure_speed_limits
        if include_route_segments:
            return (*result, route_segments)
        return result
    return coordinates


@lru_cache(maxsize=16)
def _crs_transformer(source_crs, target_crs):
    return Transformer.from_crs(
        source_crs,
        target_crs,
        always_xy=True,
    )


def _coordinate_transformer(source_crs):
    return _crs_transformer(source_crs, METRIC_CRS)


def _projected_coordinate(coordinate, source_crs="EPSG:4326"):
    """Return a coordinate in the metric CRS used by route calculations."""
    x, y = _coordinate_transformer(str(source_crs)).transform(
        float(coordinate[0]),
        float(coordinate[1]),
    )
    return Point(x, y)


def _projected_geometry(geometry, source_crs="EPSG:4326"):
    """Project a shapely geometry without constructing a GeoSeries."""
    transformer = _coordinate_transformer(str(source_crs))
    return transform_geometry(transformer.transform, geometry)


def _projected_node_cell(projected_point, cell_size=0.05):
    return (
        math.floor(projected_point.x / cell_size),
        math.floor(projected_point.y / cell_size),
    )


def _split_edge_geometry_at_point(geometry, point):
    """Split an edge's coordinate sequence at its nearest point to ``point``."""
    coordinates = list(geometry)
    if len(coordinates) < 2:
        raise ValueError("Cannot split an edge with fewer than two coordinates")

    line = LineString(coordinates)
    distance = line.project(point)
    if distance <= 1e-12 or distance >= line.length - 1e-12:
        return None

    traversed = 0.0
    for index, (first, second) in enumerate(
        zip(coordinates, coordinates[1:])
    ):
        segment_length = math.hypot(
            second[0] - first[0],
            second[1] - first[1],
        )
        if traversed + segment_length >= distance - 1e-12:
            fraction = (
                0.0 if segment_length == 0
                else (distance - traversed) / segment_length
            )
            cut_coordinate = tuple(
                first[dimension]
                + fraction * (second[dimension] - first[dimension])
                for dimension in range(min(len(first), len(second)))
            )
            left = coordinates[:index + 1] + [cut_coordinate]
            right = [cut_coordinate] + coordinates[index + 1:]
            if len(left) < 2 or len(right) < 2:
                return None
            return left, right, cut_coordinate
        traversed += segment_length
    return None


def _edge_speed_limit_kmh(attributes):
    """Return the original tagged speed limit in km/h, if one is present."""
    for key in (
        "speed_limit_conventional_kmh",
        "speed_limit_kmh",
        "speed_limit",
        "speed_limits",
        "maxspeed",
        "maxspeed:forward",
        "maxspeed:backward",
    ):
        value = attributes.get(key)
        if value is None:
            continue
        candidates = (
            value if isinstance(value, (list, tuple, set)) else [value]
        )
        speeds = []
        for candidate in candidates:
            text = str(candidate).lower().replace(",", ".")
            match = re.search(r"\d+(?:\.\d+)?", text)
            if match is None:
                continue
            speed = float(match.group())
            if "mph" in text:
                speed *= 1.609344
            elif "m/s" in text or "ms-1" in text:
                speed *= 3.6
            if np.isfinite(speed) and speed >= 0:
                speeds.append(speed)
        if speeds:
            return min(speeds)
    return None


def _mark_speed_limit_change(
    graph,
    node,
    vehicle_category,
    before_kmh,
    after_kmh,
    train_id,
    source,
    edge_ids=(),
):
    """Tag a graph node and retain the limits on both sides of the change."""
    node_attributes = graph.nodes[node]
    node_attributes[f"speed limit change: {vehicle_category}"] = True
    details = {
        "vehicle_category": vehicle_category,
        "speed_limit_before_kmh": float(before_kmh),
        "speed_limit_after_kmh": float(after_kmh),
        "train_id": str(train_id),
        "source": source,
    }
    node_attributes.setdefault("speed_limit_change_details", [])
    if details not in node_attributes["speed_limit_change_details"]:
        node_attributes["speed_limit_change_details"].append(details)
    node_attributes.setdefault("speed_limit_change_edge_ids", [])
    for edge_id in edge_ids:
        edge_id = str(edge_id)
        if edge_id not in node_attributes["speed_limit_change_edge_ids"]:
            node_attributes["speed_limit_change_edge_ids"].append(edge_id)


def _add_original_speed_tag_change_nodes(
    infrastructure_graph,
    route_graphs,
):
    """Mark every graph or route node where adjacent original tags differ."""
    infrastructure_nodes_by_id = {
        attributes.get("node_id"): node
        for node, attributes in infrastructure_graph.nodes(data=True)
        if attributes.get("node_id") is not None
    }
    infrastructure_points = None
    infrastructure_tree = None
    added = 0
    if not infrastructure_graph.graph.get(
        "_original_speed_tag_changes_processed",
        False,
    ):
        for node in infrastructure_graph:
            incident_limits = []
            for _first, _second, attributes in infrastructure_graph.edges(
                node,
                data=True,
            ):
                speed_limit = _edge_speed_limit_kmh(attributes)
                edge_id = attributes.get("edge_id")
                if speed_limit is not None and edge_id is not None:
                    incident_limits.append((str(edge_id), speed_limit))
            transitions = set()
            for index, (first_edge_id, first_limit) in enumerate(
                incident_limits
            ):
                for second_edge_id, second_limit in incident_limits[index + 1:]:
                    if (
                        first_edge_id != second_edge_id
                        and not math.isclose(
                            first_limit,
                            second_limit,
                            abs_tol=1e-6,
                        )
                    ):
                        transitions.add((
                            first_edge_id,
                            first_limit,
                            second_edge_id,
                            second_limit,
                        ))
            for (
                first_edge_id,
                first_limit,
                second_edge_id,
                second_limit,
            ) in transitions:
                _mark_speed_limit_change(
                    infrastructure_graph,
                    node,
                    "conventional",
                    first_limit,
                    second_limit,
                    "infrastructure",
                    "original_edge_tag",
                    edge_ids=(first_edge_id, second_edge_id),
                )
                added += 1
        infrastructure_graph.graph[
            "_original_speed_tag_changes_processed"
        ] = True

    for train_id, route_graph in route_graphs.items():
        assigned_edges = list(route_graph.graph.get("assigned_edges", ()))
        route_node_ids = list(route_graph.graph.get("route_node_ids", ()))
        if len(route_node_ids) != len(assigned_edges) + 1:
            continue
        nodes_by_id = {
            attributes.get("node_id"): node
            for node, attributes in route_graph.nodes(data=True)
            if attributes.get("node_id") is not None
        }
        edges_by_id = {}
        for _first, _second, attributes in route_graph.edges(data=True):
            edge_id = attributes.get("edge_id")
            if edge_id is not None:
                edges_by_id.setdefault(str(edge_id), []).append(attributes)

        edge_limits = []
        for edge_id in assigned_edges:
            candidates = edges_by_id.get(str(edge_id), ())
            limits = [
                _edge_speed_limit_kmh(attributes)
                for attributes in candidates
            ]
            limits = [limit for limit in limits if limit is not None]
            edge_limits.append(min(limits) if limits else None)

        for edge_index in range(1, len(assigned_edges)):
            before_kmh = edge_limits[edge_index - 1]
            after_kmh = edge_limits[edge_index]
            if (
                before_kmh is None
                or after_kmh is None
                or math.isclose(before_kmh, after_kmh, abs_tol=1e-6)
            ):
                continue
            node_id = route_node_ids[edge_index]
            route_node = nodes_by_id.get(node_id)
            if route_node is None:
                continue
            infrastructure_node = infrastructure_nodes_by_id.get(node_id)
            if infrastructure_node is None:
                if infrastructure_points is None:
                    infrastructure_points = list(
                        infrastructure_nodes_by_id.items()
                    )
                    if infrastructure_points:
                        infrastructure_tree = cKDTree([
                            (
                                projected.x,
                                projected.y,
                            )
                            for projected in (
                                _projected_coordinate(node)
                                for _existing_id, node
                                in infrastructure_points
                            )
                        ])
                if infrastructure_tree is None:
                    continue
                projected_route_node = _projected_coordinate(route_node)
                distance, nearest_index = infrastructure_tree.query(
                    (projected_route_node.x, projected_route_node.y),
                    distance_upper_bound=0.05,
                )
                infrastructure_node = (
                    infrastructure_points[nearest_index][1]
                    if np.isfinite(distance)
                    and nearest_index < len(infrastructure_points)
                    else None
                )
                if infrastructure_node is None:
                    continue
                infrastructure_nodes_by_id[node_id] = infrastructure_node
            _mark_speed_limit_change(
                infrastructure_graph,
                infrastructure_node,
                "conventional",
                before_kmh,
                after_kmh,
                train_id,
                "original_edge_tag",
                edge_ids=(
                    assigned_edges[edge_index - 1],
                    assigned_edges[edge_index],
                ),
            )
            _mark_speed_limit_change(
                route_graph,
                route_node,
                "conventional",
                before_kmh,
                after_kmh,
                train_id,
                "original_edge_tag",
                edge_ids=(
                    assigned_edges[edge_index - 1],
                    assigned_edges[edge_index],
                ),
            )
            added += 1
    return added


def _split_graph_edge_at_node(
    graph,
    node,
    edge_ids,
    edges_by_id=None,
):
    """Split graph edges with matching IDs that contain the supplied node."""
    split_count = 0
    edge_ids = {str(edge_id) for edge_id in edge_ids}
    projected_point = _projected_coordinate(node)
    if edges_by_id is None:
        edge_candidates = list(graph.edges(keys=True, data=True))
    else:
        edge_candidates = [
            edge
            for edge_id in edge_ids
            for edge in edges_by_id.get(edge_id, ())
        ]
    for first, second, key, attributes in edge_candidates:
        edge_id = str(attributes.get("edge_id"))
        if edge_id not in edge_ids or not graph.has_edge(first, second, key):
            continue
        geometry = attributes.get("geometry") or [first, second]
        if Point(geometry[-1]).distance(Point(first)) < Point(
            geometry[0]
        ).distance(Point(first)):
            geometry = list(reversed(geometry))
        line = LineString(geometry)
        projected_line = _projected_geometry(line)
        if projected_line.distance(projected_point) > 0.25:
            continue
        projected_distance = projected_line.project(projected_point)
        if (
            projected_distance <= 0.05
            or projected_line.length - projected_distance <= 0.05
        ):
            continue
        cut = projected_line.interpolate(projected_distance)
        geographic_x, geographic_y = _crs_transformer(
            METRIC_CRS,
            "EPSG:4326",
        ).transform(cut.x, cut.y)
        split_geometry = _split_edge_geometry_at_point(
            geometry,
            Point(geographic_x, geographic_y),
        )
        if split_geometry is None:
            continue
        left_geometry, right_geometry, _cut_coordinate = split_geometry
        original_length = LineString(geometry).length
        left_length = LineString(left_geometry).length
        right_length = LineString(right_geometry).length
        left_attributes = {**attributes, "geometry": left_geometry}
        right_attributes = {**attributes, "geometry": right_geometry}
        if original_length > 0:
            for length_attribute in ("length", "length_m", "length_meters"):
                length = attributes.get(length_attribute)
                if isinstance(length, (int, float)):
                    left_attributes[length_attribute] = (
                        length * left_length / original_length
                    )
                    right_attributes[length_attribute] = (
                        length * right_length / original_length
                    )
        graph.remove_edge(first, second, key)
        graph.add_edge(
            first,
            node,
            key=key,
            **left_attributes,
        )
        graph.add_edge(
            node,
            second,
            key=key,
            **right_attributes,
        )
        if edges_by_id is not None:
            edges_by_id[edge_id] = [
                edge
                for edge in edges_by_id.get(edge_id, ())
                if not (
                    edge[0] == first
                    and edge[1] == second
                    and edge[2] == key
                )
            ]
            edges_by_id[edge_id].extend((
                (first, node, key, left_attributes),
                (node, second, key, right_attributes),
            ))
        split_count += 1
    return split_count


def _propagate_speed_limit_change_nodes(infrastructure_graph, route_graphs):
    """Copy shared speed-change nodes and split their edges in route graphs."""
    changes = [
        (node, dict(attributes))
        for node, attributes in infrastructure_graph.nodes(data=True)
        if any(
            key.startswith("speed limit change:")
            for key in attributes
        )
    ]
    changes_by_edge_id = {}
    for node, attributes in changes:
        for edge_id in attributes.get("speed_limit_change_edge_ids", ()):
            changes_by_edge_id.setdefault(str(edge_id), []).append(
                (node, attributes)
            )
    for     _train_id, route_graph in route_graphs.items():
        node_ids = {
            attributes.get("node_id"): node
            for node, attributes in route_graph.nodes(data=True)
            if attributes.get("node_id") is not None
        }
        route_edge_ids = {
            str(edge_id)
            for edge_id in route_graph.graph.get("assigned_edges", ())
        }
        route_changes = {}
        for edge_id in route_edge_ids:
            for node, attributes in changes_by_edge_id.get(edge_id, ()):
                route_changes[attributes.get("node_id")] = (
                    node,
                    attributes,
                )
        edges_by_id = {}
        for first, second, key, attributes in route_graph.edges(
            keys=True,
            data=True,
        ):
            edge_id = attributes.get("edge_id")
            if edge_id is not None:
                edges_by_id.setdefault(str(edge_id), []).append(
                    (first, second, key, attributes)
                )
        route_changed = False
        for node, attributes in route_changes.values():
            node_id = attributes.get("node_id")
            route_node = node_ids.get(node_id)
            if route_node is None:
                route_node = node
                route_graph.add_node(route_node, **attributes)
                node_ids[node_id] = route_node
            else:
                route_graph.nodes[route_node].update(attributes)
            split_count = _split_graph_edge_at_node(
                route_graph,
                route_node,
                set(attributes.get("speed_limit_change_edge_ids", ())),
                edges_by_id=edges_by_id,
            )
            route_changed = route_changed or split_count > 0
        if route_changed:
            _expand_route_node_sequence(route_graph)


def _expand_route_node_sequence(route_graph):
    """Insert speed-change nodes into each route's ordered node/edge arrays."""
    route_node_ids = list(route_graph.graph.get("route_node_ids", ()))
    assigned_edges = list(route_graph.graph.get("assigned_edges", ()))
    if len(route_node_ids) != len(assigned_edges) + 1:
        return
    node_by_id = {
        attributes.get("node_id"): node
        for node, attributes in route_graph.nodes(data=True)
        if attributes.get("node_id") is not None
    }
    edge_graphs = {}
    for first, second, attributes in route_graph.edges(data=True):
        edge_id = attributes.get("edge_id")
        if edge_id is not None:
            edge_graphs.setdefault(str(edge_id), nx.Graph()).add_edge(
                first,
                second,
            )
    expanded_nodes = [route_node_ids[0]]
    expanded_edges = []
    for edge_index, edge_id in enumerate(assigned_edges):
        start = node_by_id.get(route_node_ids[edge_index])
        end = node_by_id.get(route_node_ids[edge_index + 1])
        if start is None or end is None:
            expanded_nodes.append(route_node_ids[edge_index + 1])
            expanded_edges.append(edge_id)
            continue
        edge_graph = edge_graphs.get(str(edge_id))
        if edge_graph is None:
            expanded_nodes.append(route_node_ids[edge_index + 1])
            expanded_edges.append(edge_id)
            continue
        try:
            path = nx.shortest_path(edge_graph, start, end)
        except nx.NetworkXNoPath:
            path = [start, end]
        for node in path[1:]:
            expanded_nodes.append(route_graph.nodes[node].get("node_id", node))
            expanded_edges.append(edge_id)
    route_graph.graph["route_node_ids"] = expanded_nodes
    route_graph.graph["assigned_edges"] = expanded_edges


def _speed_limit_change_profile_key(
    route_network,
    results,
    vehicle_category,
):
    """Identify graph mutations already applied for a calculated profile."""
    distances = np.asarray(results[7], dtype=float)
    speed_limits = np.asarray(results[10], dtype=float)
    return (
        tuple(route_network.graph.get("route_node_ids", ())),
        tuple(route_network.graph.get("assigned_edges", ())),
        vehicle_category,
        tuple(distances.tolist()),
        tuple(speed_limits.tolist()),
    )


def _route_edges_at_distance(route_edges, edge_ends, distance):
    """Find the route edges covering a distance without scanning the route."""
    tolerance = 1e-6
    index = bisect_left(edge_ends, distance - tolerance)
    matches = []
    while (
        index < len(route_edges)
        and route_edges[index]["start_distance"] <= distance + tolerance
    ):
        edge = route_edges[index]
        if edge["end_distance"] >= distance - tolerance:
            matches.append(edge)
        index += 1
    return matches


def _route_speed_limit_change_samples(
    route_network,
    results,
    vehicle_category,
):
    """Map recorded limit transitions to their nearest route geometry point."""
    coordinates, geometry_limits = _route_points(
        route_network,
        include_speed_limits=True,
    )
    projected_route = _projected_geometry(LineString(coordinates))
    geometry_distances = np.r_[
        0.0,
        np.cumsum(np.hypot(
            np.diff(projected_route.xy[0]),
            np.diff(projected_route.xy[1]),
        )),
    ]

    if vehicle_category == "maglev":
        source_distances = np.asarray(results[7], dtype=float)
        source_limits = np.asarray(results[10], dtype=float)
    else:
        source_distances = geometry_distances
        source_limits = np.asarray(geometry_limits, dtype=float)
    if source_distances.shape != source_limits.shape:
        raise ValueError(
            "Speed-limit distances and values must have matching shapes"
        )

    change_samples = []
    for change_index in find_speed_limit_changes(source_limits):
        before_limit = float(source_limits[change_index - 1])
        after_limit = float(source_limits[change_index])
        if not (
            np.isfinite(before_limit)
            and np.isfinite(after_limit)
        ):
            continue
        source_distance = float(source_distances[change_index])
        if vehicle_category == "maglev":
            right_index = int(np.searchsorted(
                geometry_distances,
                source_distance,
                side="left",
            ))
            candidate_indices = {
                max(0, min(len(geometry_distances) - 1, right_index)),
                max(0, min(len(geometry_distances) - 1, right_index - 1)),
            }
            geometry_index = min(
                candidate_indices,
                key=lambda index: abs(
                    geometry_distances[index] - source_distance
                ),
            )
        else:
            geometry_index = change_index
        change_samples.append((
            float(geometry_distances[geometry_index]),
            before_limit,
            after_limit,
        ))
    return coordinates, projected_route, change_samples


def add_speed_limit_change_nodes(
    infrastructure_graph,
    route_data_by_train,
    route_graphs=None,
    train_types_by_train=None,
    processed_profile_keys=None,
):
    """Split shared infrastructure edges at bucketed route speed-limit changes."""
    if not infrastructure_graph.is_multigraph():
        raise TypeError("Infrastructure graph must be a multigraph")
    route_graphs = {} if route_graphs is None else route_graphs
    train_types_by_train = (
        {} if train_types_by_train is None else train_types_by_train
    )
    processed_profile_keys = (
        set() if processed_profile_keys is None else processed_profile_keys
    )
    original_tag_changes = _add_original_speed_tag_change_nodes(
        infrastructure_graph,
        route_graphs,
    )

    pending_profiles = []
    profiles_seen = set()
    for train_id, (route_network, results) in route_data_by_train.items():
        train_type = str(
            train_types_by_train.get(train_id, "")
        ).strip().casefold()
        vehicle_category = (
            "maglev" if "maglev" in train_type else "conventional"
        )
        profile_key = _speed_limit_change_profile_key(
            route_network,
            results,
            vehicle_category,
        )
        if (
            profile_key in profiles_seen
            or profile_key in processed_profile_keys
        ):
            continue
        profiles_seen.add(profile_key)
        pending_profiles.append((
            train_id,
            route_network,
            results,
            vehicle_category,
            profile_key,
        ))

    node_by_projected_location = {}
    projected_existing_nodes = []
    if pending_profiles:
        for node, _attributes in infrastructure_graph.nodes(data=True):
            projected = _projected_coordinate(node)
            location_key = (round(projected.x, 3), round(projected.y, 3))
            node_by_projected_location[location_key] = node
            projected_existing_nodes.append((node, projected, location_key))
    projected_nodes_by_cell = {}
    for node, projected, _location_key in projected_existing_nodes:
        projected_nodes_by_cell.setdefault(
            _projected_node_cell(projected),
            [],
        ).append((node, projected))
    integer_node_ids = [
        attributes["node_id"]
        for _, attributes in infrastructure_graph.nodes(data=True)
        if isinstance(attributes.get("node_id"), int)
    ]
    next_node_id = max(
        infrastructure_graph.graph.get("_next_node_id", 1),
        max(integer_node_ids, default=0) + 1,
    )
    infrastructure_graph.graph["_next_node_id"] = next_node_id
    infrastructure_edges_by_id = {}
    if pending_profiles:
        for first, second, key, attributes in infrastructure_graph.edges(
            keys=True,
            data=True,
        ):
            edge_id = attributes.get("edge_id")
            if edge_id is not None:
                infrastructure_edges_by_id.setdefault(
                    str(edge_id),
                    [],
                ).append((first, second, key, attributes))
    nodes_added = 0

    for (
        train_id,
        route_network,
        results,
        vehicle_category,
        profile_key,
    ) in pending_profiles:
        distances = np.asarray(results[7], dtype=float)
        speed_limits = np.asarray(results[10], dtype=float)
        if distances.shape != speed_limits.shape:
            raise ValueError(
                f"Route {train_id!r} has mismatched speed-limit and "
                "distance profiles"
            )
        route_edges = results[14]
        route_edge_ends = [
            float(edge["end_distance"])
            for edge in route_edges
        ]
        (
            coordinates,
            projected_route,
            change_samples,
        ) = _route_speed_limit_change_samples(
            route_network,
            results,
            vehicle_category,
        )

        for change_distance, before_limit, after_limit in change_samples:
            if (
                change_distance <= 0
                or change_distance >= projected_route.length
            ):
                continue
            route_point = projected_route.interpolate(change_distance)
            projected_point = route_point

            matching_route_edges = _route_edges_at_distance(
                route_edges,
                route_edge_ends,
                change_distance,
            )
            if not matching_route_edges:
                raise ValueError(
                    f"Route {train_id!r} speed-limit change at "
                    f"{change_distance:.3f} m is not covered by a route edge"
                )

            location_key = (
                round(projected_point.x, 3),
                round(projected_point.y, 3),
            )
            existing_node = node_by_projected_location.get(location_key)
            if existing_node is None:
                nearest = None
                cell_x, cell_y = _projected_node_cell(projected_point)
                for x_cell in range(cell_x - 1, cell_x + 2):
                    for y_cell in range(cell_y - 1, cell_y + 2):
                        for node, projected in projected_nodes_by_cell.get(
                            (x_cell, y_cell),
                            (),
                        ):
                            distance = math.hypot(
                                projected.x - projected_point.x,
                                projected.y - projected_point.y,
                            )
                            if distance <= 0.05 and (
                                nearest is None or distance < nearest[1]
                            ):
                                nearest = (node, distance)
                if nearest is not None:
                    existing_node = nearest[0]

            if existing_node is not None:
                _mark_speed_limit_change(
                    infrastructure_graph,
                    existing_node,
                    vehicle_category,
                    before_limit * 3.6,
                    after_limit * 3.6,
                    train_id,
                    (
                        "calculated_speed_limit_profile"
                        if vehicle_category == "maglev"
                        else "original_edge_tag"
                    ),
                    edge_ids=(
                        edge["edge_id"]
                        for edge in matching_route_edges
                    ),
                )
                node_by_projected_location[location_key] = existing_node
                continue

            if existing_node is None:
                edge_ids = {
                    str(edge["edge_id"])
                    for edge in matching_route_edges
                }
                candidates = [
                    candidate
                    for edge_id in edge_ids
                    for candidate
                    in infrastructure_edges_by_id.get(edge_id, ())
                ]
                nearest_candidate = None
                for first, second, key, attributes in candidates:
                    geometry = attributes.get("geometry") or [first, second]
                    line = LineString(geometry)
                    line_projected = _projected_geometry(line)
                    distance_to_edge = line_projected.distance(projected_point)
                    if (
                        nearest_candidate is None
                        or distance_to_edge < nearest_candidate[0]
                    ):
                        nearest_candidate = (
                            distance_to_edge,
                            first,
                            second,
                            key,
                            attributes,
                            geometry,
                            line_projected,
                        )
                if (
                    nearest_candidate is None
                    or nearest_candidate[0] > 0.25
                ):
                    raise ValueError(
                        f"Cannot locate shared infrastructure edge for "
                        f"route {train_id!r} speed-limit change at "
                        f"{change_distance:.3f} m"
                    )

                (
                    _distance_to_edge,
                    first,
                    second,
                    edge_key,
                    attributes,
                    geometry,
                    line_projected,
                ) = nearest_candidate
                if Point(geometry[-1]).distance(Point(first)) < Point(
                    geometry[0]
                ).distance(Point(first)):
                    geometry = list(reversed(geometry))
                projected_cut = line_projected.interpolate(
                    line_projected.project(projected_point)
                )
                geographic_x, geographic_y = _crs_transformer(
                    METRIC_CRS,
                    "EPSG:4326",
                ).transform(projected_cut.x, projected_cut.y)
                split_geometry = _split_edge_geometry_at_point(
                    geometry,
                    Point(geographic_x, geographic_y),
                )
                if split_geometry is None:
                    endpoint = min(
                        (
                            (first, _projected_coordinate(first)),
                            (second, _projected_coordinate(second)),
                        ),
                        key=lambda candidate: candidate[1].distance(
                            projected_point
                        ),
                    )
                    endpoint = endpoint[0]
                    existing_node = endpoint
                    node_by_projected_location[location_key] = endpoint
                    _mark_speed_limit_change(
                        infrastructure_graph,
                        endpoint,
                        vehicle_category,
                        before_limit * 3.6,
                        after_limit * 3.6,
                        train_id,
                        (
                            "calculated_speed_limit_profile"
                            if vehicle_category == "maglev"
                            else "original_edge_tag"
                        ),
                        edge_ids=edge_ids,
                    )
                    continue

                left_geometry, right_geometry, cut_coordinate = split_geometry
                cut_key = (
                    round(_projected_coordinate(cut_coordinate).x, 3),
                    round(_projected_coordinate(cut_coordinate).y, 3),
                )
                existing_node = node_by_projected_location.get(cut_key)
                if existing_node is None:
                    existing_node = cut_coordinate[:2]
                    infrastructure_graph.add_node(
                        existing_node,
                        node_id=next_node_id,
                        speed_limit_change_generated=True,
                    )
                    node_by_projected_location[cut_key] = existing_node
                    cut_projected = _projected_coordinate(existing_node)
                    projected_existing_nodes.append((
                        existing_node,
                        cut_projected,
                        cut_key,
                    ))
                    projected_nodes_by_cell.setdefault(
                        _projected_node_cell(cut_projected),
                        [],
                    ).append((existing_node, cut_projected))
                    next_node_id += 1
                    infrastructure_graph.graph["_next_node_id"] = next_node_id
                    nodes_added += 1
                node_by_projected_location[location_key] = existing_node

                edge_attributes = dict(attributes)
                edge_attributes["geometry"] = left_geometry
                original_length = LineString(geometry).length
                if original_length > 0:
                    left_ratio = LineString(left_geometry).length / original_length
                    for length_attribute in (
                        "length",
                        "length_m",
                        "length_meters",
                    ):
                        length = attributes.get(length_attribute)
                        if isinstance(length, (int, float)):
                            edge_attributes[length_attribute] = (
                                length * left_ratio
                            )
                infrastructure_graph.remove_edge(first, second, edge_key)
                infrastructure_graph.add_edge(
                    first,
                    existing_node,
                    key=edge_key,
                    **edge_attributes,
                )
                right_attributes = dict(attributes)
                right_attributes["geometry"] = right_geometry
                if original_length > 0:
                    right_ratio = LineString(right_geometry).length / original_length
                    for length_attribute in (
                        "length",
                        "length_m",
                        "length_meters",
                    ):
                        length = attributes.get(length_attribute)
                        if isinstance(length, (int, float)):
                            right_attributes[length_attribute] = (
                                length * right_ratio
                            )
                infrastructure_graph.add_edge(
                    existing_node,
                    second,
                    key=edge_key,
                    **right_attributes,
                )
                for edge_id in edge_ids:
                    indexed_edges = infrastructure_edges_by_id.setdefault(
                        edge_id,
                        [],
                    )
                    indexed_edges[:] = [
                        candidate
                        for candidate in indexed_edges
                        if not (
                            candidate[0] == first
                            and candidate[1] == second
                            and candidate[2] == edge_key
                        )
                    ]
                    indexed_edges.extend((
                        (first, existing_node, edge_key, edge_attributes),
                        (
                            existing_node,
                            second,
                            edge_key,
                            right_attributes,
                        ),
                    ))
            _mark_speed_limit_change(
                infrastructure_graph,
                existing_node,
                vehicle_category,
                before_limit * 3.6,
                after_limit * 3.6,
                train_id,
                (
                    "calculated_speed_limit_profile"
                    if vehicle_category == "maglev"
                    else "original_edge_tag"
                ),
                edge_ids=(
                    edge["edge_id"]
                    for edge in matching_route_edges
                ),
            )
        processed_profile_keys.add(profile_key)

    _propagate_speed_limit_change_nodes(
        infrastructure_graph,
        route_graphs,
    )
    return nodes_added + original_tag_changes


def _assign_graph_edge_speed_limits(
    infrastructure_graph,
    route_speed_profiles,
):
    """Assign available conventional and maglev limits to every graph edge.

    Conventional values come from the original infrastructure tags. Maglev
    values come only from calculated maglev profiles. If several routes give
    different maglev values for one edge, keep the lowest (conservative)
    value. A missing maglev profile is recorded as ``None``; missing
    conventional limits are reported rather than inferred.
    """
    if infrastructure_graph.number_of_edges() == 0:
        return

    profiles_by_edge = {}
    for train_id, vehicle_category, route_network, results in route_speed_profiles:
        distances = np.asarray(results[7], dtype=float)
        speed_limits = np.asarray(results[10], dtype=float)
        if distances.shape != speed_limits.shape:
            raise ValueError(
                f"Route {train_id!r} has mismatched speed-limit and "
                "distance profiles"
            )
        coordinates = _route_points(route_network)
        projected_route = gpd.GeoSeries(
            [LineString(coordinates)],
            crs="EPSG:4326",
        ).to_crs(METRIC_CRS).iloc[0]
        for route_edge in results[14]:
            edge_id = route_edge.get("edge_id")
            if edge_id is None:
                continue
            profiles_by_edge.setdefault(
                str(edge_id),
                [],
            ).append((
                str(train_id),
                vehicle_category,
                projected_route,
                float(route_edge["start_distance"]),
                float(route_edge["end_distance"]),
                distances,
                speed_limits,
            ))

    missing = []
    for first, second, _key, attributes in infrastructure_graph.edges(
        keys=True,
        data=True,
    ):
        edge_id = attributes.get("edge_id")
        if edge_id is None:
            missing.append((None, first, second, ("conventional", "maglev")))
            attributes["speed_limit_conventional_kmh"] = None
            attributes["speed_limit_maglev_kmh"] = None
            attributes["speed_limit_conventional_source"] = None
            attributes["speed_limit_maglev_source"] = None
            continue
        edge_id = str(edge_id)
        geometry = attributes.get("geometry") or [first, second]
        projected_edge = gpd.GeoSeries(
            [LineString(geometry)],
            crs="EPSG:4326",
        ).to_crs(METRIC_CRS).iloc[0]
        midpoint = projected_edge.interpolate(projected_edge.length / 2)
        maglev_values = []
        for (
            _train_id,
            vehicle_category,
            projected_route,
            start_distance,
            end_distance,
            distances,
            speed_limits,
        ) in profiles_by_edge.get(edge_id, ()):
            if projected_route.distance(midpoint) > 0.5:
                continue
            route_distance = projected_route.project(midpoint)
            if (
                route_distance < start_distance - 0.5
                or route_distance > end_distance + 0.5
            ):
                continue
            speed_limit = float(np.interp(
                route_distance,
                distances,
                speed_limits,
            ) * 3.6)
            if (
                vehicle_category == "maglev"
                and np.isfinite(speed_limit)
                and speed_limit >= 0
            ):
                maglev_values.append(speed_limit)

        conventional = _edge_speed_limit_kmh(attributes)
        if conventional is not None:
            attributes["speed_limit_conventional_source"] = (
                "infrastructure_graph"
            )
        maglev = min(maglev_values) if maglev_values else None
        attributes["speed_limit_maglev_source"] = (
            "calculated_maglev_profile" if maglev is not None else None
        )

        if conventional is None:
            attributes["speed_limit_conventional_kmh"] = None
            attributes["speed_limit_maglev_kmh"] = (
                float(maglev) if maglev is not None else None
            )
            missing.append((edge_id, first, second, ("conventional",)))
        else:
            attributes["speed_limit_conventional_kmh"] = float(conventional)
            attributes["speed_limit_maglev_kmh"] = (
                float(maglev) if maglev is not None else None
            )

    if missing:
        details = "; ".join(
            f"edge {edge_id!r} ({first!r}->{second!r}): "
            f"missing {', '.join(categories)}"
            for edge_id, first, second, categories in missing[:20]
        )
        remaining_count = len(missing) - 20
        if remaining_count > 0:
            details += f"; and {remaining_count} more edge(s)"
        raise ValueError(
            "Cannot assign a conventional speed limit to every "
            f"infrastructure edge: {details}"
        )


def _copy_edge_speed_limits_to_route_graphs(
    infrastructure_graph,
    route_graphs,
):
    """Copy the matching main-graph edge limits into each route subgraph."""
    main_edges_by_id = {}
    for first, second, _key, attributes in infrastructure_graph.edges(
        keys=True,
        data=True,
    ):
        edge_id = attributes.get("edge_id")
        if edge_id is not None:
            main_edges_by_id.setdefault(str(edge_id), []).append(
                (first, second, attributes)
            )

    for train_id, route_graph in route_graphs.items():
        for first, second, _key, attributes in route_graph.edges(
            keys=True,
            data=True,
        ):
            edge_id = attributes.get("edge_id")
            candidates = main_edges_by_id.get(str(edge_id), ())
            if not candidates:
                raise ValueError(
                    f"Route {train_id!r} edge {edge_id!r} is missing from "
                    "the infrastructure graph"
                )
            geometry = attributes.get("geometry") or [first, second]
            projected_edge = gpd.GeoSeries(
                [LineString(geometry)],
                crs="EPSG:4326",
            ).to_crs(METRIC_CRS).iloc[0]
            midpoint = projected_edge.interpolate(projected_edge.length / 2)
            nearest = min(
                candidates,
                key=lambda candidate: gpd.GeoSeries(
                    [LineString(
                        candidate[2].get("geometry")
                        or [candidate[0], candidate[1]]
                    )],
                    crs="EPSG:4326",
                ).to_crs(METRIC_CRS).iloc[0].distance(midpoint),
            )
            main_attributes = nearest[2]
            for key in (
                "speed_limit_conventional_kmh",
                "speed_limit_maglev_kmh",
                "speed_limit_conventional_source",
                "speed_limit_maglev_source",
            ):
                if key not in main_attributes:
                    raise ValueError(
                        f"Infrastructure edge {edge_id!r} lacks {key}"
                    )
                attributes[key] = main_attributes[key]


def _station_stop_distances(route_network, route_segments, coordinates, distances, station_stops,):
    """Return stops at the second labelled node of each non-origin station.

    The first station in ``station_stops`` is the route origin and is not a
    stopping point. For every later requested station, traversal must reach
    the second node labelled with that station before the train stops. This
    deliberately uses ordered route nodes rather than segment lengths or the
    number of platform edges.
    """
    if not station_stops:
        return []

    origin_station = station_stops[0]
    requested_stations = set(station_stops[1:]) - {origin_station}
    if not requested_stations:
        return []

    def station_key(station):
        return " ".join(str(station).split()).casefold()

    occurrences = {
        station_key(station): []
        for station in requested_stations
    }
    seen_nodes = set()
    for segment in route_segments:
        start_index = segment["start_index"]
        end_index = segment["end_index"]
        if end_index < start_index:
            continue
        coordinate_slice = coordinates[start_index:end_index + 1]
        distance_slice = distances[start_index:end_index + 1]
        for node in segment["path_nodes"]:
            if node in seen_nodes:
                continue
            seen_nodes.add(node)
            station = route_network.nodes[node].get("station")
            normalized_station = station_key(station)
            if normalized_station not in occurrences:
                continue
            if not coordinate_slice:
                continue
            node_index = min(
                range(len(coordinate_slice)),
                key=lambda index: (
                    (float(coordinate_slice[index][0]) - float(node[0])) ** 2
                    + (float(coordinate_slice[index][1]) - float(node[1])) ** 2
                ),
            )
            occurrences[normalized_station].append(
                float(distance_slice[node_index])
            )

    stop_distances = []
    for station in station_stops[1:]:
        normalized_station = station_key(station)
        if normalized_station not in occurrences:
            continue
        station_occurrences = occurrences[normalized_station]
        if len(station_occurrences) < 2:
            raise ValueError(
                f"Station {station!r} has only "
                f"{len(station_occurrences)} labelled route node(s); "
                "the stopping rule requires the second labelled node."
            )
        stop_distances.append(station_occurrences[1])
    return sorted(stop_distances)


def _simplified_route_events(route_network, infrastructure_graph, route_segments, coordinates, distances,):
    """Return simplified station/junction events and their route distances."""
    events = []
    for segment in route_segments:
        start_index = segment["start_index"]
        end_index = segment["end_index"]
        for node in segment["path_nodes"]:
            station = route_network.nodes[node].get("station")
            if station not in (None, "None"):
                event_node = station
            elif infrastructure_graph.degree(node) > 2:
                event_node = node
            else:
                continue

            node_index = min(
                range(start_index, end_index + 1),
                key=lambda index: math.hypot(
                    float(coordinates[index][0]) - float(node[0]),
                    float(coordinates[index][1]) - float(node[1]),
                ),
            )
            if events and events[-1]["node"] == event_node:
                continue
            events.append({
                "node": event_node,
                "distance": float(distances[node_index]),
            })
    return events


def _route_node_events(route_network, route_segments, coordinates, distances):
    """Return every ordered route node and its distance along the route."""
    events = []
    seen_nodes = set()
    for segment in route_segments:
        start_index = segment["start_index"]
        end_index = segment["end_index"]
        coordinate_slice = coordinates[start_index:end_index + 1]
        distance_slice = distances[start_index:end_index + 1]
        for node in segment["path_nodes"]:
            if node in seen_nodes or not coordinate_slice:
                continue
            seen_nodes.add(node)
            coordinate_index = min(
                range(len(coordinate_slice)),
                key=lambda index: (
                    (float(coordinate_slice[index][0]) - float(node[0])) ** 2
                    + (float(coordinate_slice[index][1]) - float(node[1])) ** 2
                ),
            )
            events.append({
                "node": node,
                "node_id": route_network.nodes[node]["node_id"],
                "station": route_network.nodes[node].get("station"),
                "distance": float(distance_slice[coordinate_index]),
            })
    events.sort(key=lambda event: event["distance"])
    return events


def _speed_color(speed_kmh, minimum_speed, maximum_speed):
    """Return a blue-to-green-to-red color for a speed value."""
    if maximum_speed <= minimum_speed:
        ratio = 0.0
    else:
        ratio = (speed_kmh - minimum_speed) / (maximum_speed - minimum_speed)
    ratio = max(0.0, min(1.0, ratio))
    if ratio <= 0.5:
        red = 0
        green = round(510 * ratio)
        blue = round(255 * (1 - 2 * ratio))
    else:
        red = round(510 * (ratio - 0.5))
        green = round(255 * (1 - 2 * (ratio - 0.5)))
        blue = 0
    return f"#{red:02x}{green:02x}{blue:02x}"


def write_first_train_speed_map(route_network, positions, velocities, train_id, output_file,):
    """Write an HTML map of the first train's simulated route speed."""
    coordinates = _route_points(route_network)
    projected_line = gpd.GeoSeries(
        [LineString(coordinates)], crs="EPSG:4326"
    ).to_crs(METRIC_CRS).iloc[0]
    projected_coordinates = list(projected_line.coords)
    route_distances = [0.0]
    for first, second in zip(projected_coordinates, projected_coordinates[1:]):
        route_distances.append(
            route_distances[-1]
            + math.hypot(second[0] - first[0], second[1] - first[1])
        )

    speeds_kmh = np.asarray(velocities) * 3.6
    minimum_speed = float(speeds_kmh.min())
    maximum_speed = float(speeds_kmh.max())
    center = [
        sum(float(coordinate[1]) for coordinate in coordinates) / len(coordinates),
        sum(float(coordinate[0]) for coordinate in coordinates) / len(coordinates),
    ]
    speed_map = folium.Map(location=center, zoom_start=10, control_scale=True)

    for index, (first, second) in enumerate(zip(coordinates, coordinates[1:])):
        midpoint_distance = (
            route_distances[index] + route_distances[index + 1]
        ) / 2
        speed = float(np.interp(midpoint_distance, positions, speeds_kmh))
        folium.PolyLine(
            locations=[
                [float(first[1]), float(first[0])],
                [float(second[1]), float(second[0])],
            ],
            color=_speed_color(speed, minimum_speed, maximum_speed),
            weight=5,
            opacity=0.9,
            tooltip=f"Train {train_id}: {speed:.1f} km/h",
        ).add_to(speed_map)

    legend = f"""
    <div style="position: fixed; bottom: 30px; left: 30px;
                width: 230px; z-index: 9999; background: white;
                border: 2px solid grey; padding: 8px;">
      <b>Train {train_id} speed</b><br>
      <div style="height: 12px; margin: 5px 0; background:
           linear-gradient(to right, blue, green, red);"></div>
      <span style="float: left;">{minimum_speed:.1f} km/h</span>
      <span style="float: right;">{maximum_speed:.1f} km/h</span>
    </div>
    """
    speed_map.get_root().html.add_child(folium.Element(legend))
    speed_map.fit_bounds([
        [min(float(coordinate[1]) for coordinate in coordinates),
         min(float(coordinate[0]) for coordinate in coordinates)],
        [max(float(coordinate[1]) for coordinate in coordinates),
         max(float(coordinate[0]) for coordinate in coordinates)],
    ])
    speed_map.save(output_file)


def write_maglev_speed_limit_map(
    route_data_by_train,
    group_examples,
    output_file,
    train_types_by_train=None,
):
    """Write a layered HTML map of calculated maglev route speed limits."""
    route_groups = []
    for example_train_id in group_examples.values():
        route_network, results = route_data_by_train[example_train_id]
        train_ids = [
            train_id
            for train_id, route_data in route_data_by_train.items()
            if route_data is route_data_by_train[example_train_id]
        ]
        maglev_train_ids = [
            train_id
            for train_id in train_ids
            if (
                str(train_types_by_train.get(train_id, "")).strip().casefold()
                == "maglev"
                if train_types_by_train is not None
                else str(train_id).strip().casefold().startswith("m")
            )
        ]
        if maglev_train_ids:
            route_groups.append(
                (route_network, results, maglev_train_ids)
            )

    if not route_groups:
        return

    all_speed_limits = np.concatenate([
        np.asarray(results[10], dtype=float) * 3.6
        for _route_network, results, _train_ids in route_groups
    ])
    minimum_speed = float(np.nanmin(all_speed_limits))
    maximum_speed = float(np.nanmax(all_speed_limits))

    all_coordinates = [
        coordinate
        for route_network, _results, _train_ids in route_groups
        for coordinate in _route_points(route_network)
    ]
    center = [
        sum(float(coordinate[1]) for coordinate in all_coordinates)
        / len(all_coordinates),
        sum(float(coordinate[0]) for coordinate in all_coordinates)
        / len(all_coordinates),
    ]
    speed_map = folium.Map(location=center, zoom_start=8, control_scale=True)

    for route_network, results, train_ids in route_groups:
        coordinates = _route_points(route_network)
        projected_line = gpd.GeoSeries(
            [LineString(coordinates)], crs="EPSG:4326"
        ).to_crs(METRIC_CRS).iloc[0]
        projected_coordinates = np.asarray(projected_line.coords)
        route_distances = np.r_[
            0.0,
            np.cumsum(np.hypot(
                np.diff(projected_coordinates[:, 0]),
                np.diff(projected_coordinates[:, 1]),
            )),
        ]
        distances = np.asarray(results[7], dtype=float)
        speed_limits = np.asarray(results[10], dtype=float) * 3.6
        layer = folium.FeatureGroup(
            name=f"Trains {', '.join(map(str, train_ids))}",
            show=True,
        )
        for index, (first, second) in enumerate(
            zip(coordinates, coordinates[1:])
        ):
            midpoint_distance = (
                route_distances[index] + route_distances[index + 1]
            ) / 2
            speed_limit = float(np.interp(
                midpoint_distance,
                distances,
                speed_limits,
            ))
            folium.PolyLine(
                locations=[
                    [float(first[1]), float(first[0])],
                    [float(second[1]), float(second[0])],
                ],
                color=_speed_color(
                    speed_limit,
                    minimum_speed,
                    maximum_speed,
                ),
                weight=5,
                opacity=0.9,
                tooltip=(
                    f"Trains {', '.join(map(str, train_ids))}: "
                    f"{speed_limit:.1f} km/h"
                ),
            ).add_to(layer)
        layer.add_to(speed_map)

    folium.LayerControl(collapsed=False).add_to(speed_map)
    legend = f"""
    <div style="position: fixed; bottom: 30px; left: 30px;
                width: 250px; z-index: 9999; background: white;
                border: 2px solid grey; padding: 8px;">
      <b>Calculated maglev speed limit</b><br>
      <div style="height: 12px; margin: 5px 0; background:
           linear-gradient(to right, blue, green, red);"></div>
      <span style="float: left;">{minimum_speed:.1f} km/h</span>
      <span style="float: right;">{maximum_speed:.1f} km/h</span>
    </div>
    """
    speed_map.get_root().html.add_child(folium.Element(legend))
    speed_map.fit_bounds([
        [
            min(float(coordinate[1]) for coordinate in all_coordinates),
            min(float(coordinate[0]) for coordinate in all_coordinates),
        ],
        [
            max(float(coordinate[1]) for coordinate in all_coordinates),
            max(float(coordinate[0]) for coordinate in all_coordinates),
        ],
    ])
    output_file = ensure_parent_directory(output_file)
    speed_map.save(output_file)


def write_curvature_radius_map(
    route_data_by_train,
    group_examples,
    output_file=CURVATURE_RADIUS_MAP_FILE,
    train_types_by_train=None,
):
    """Map curvature radius along the full maglev route groups."""
    route_sections = []
    for example_train_id in group_examples.values():
        route_network, results = route_data_by_train[example_train_id]
        train_ids = [
            train_id
            for train_id, route_data in route_data_by_train.items()
            if route_data is route_data_by_train[example_train_id]
        ]
        maglev_train_ids = [
            train_id
            for train_id in train_ids
            if (
                str(train_types_by_train.get(train_id, "")).strip().casefold()
                == "maglev"
                if train_types_by_train is not None
                else str(train_id).strip().casefold().startswith("m")
            )
        ]
        if not maglev_train_ids:
            continue

        coordinates = _route_points(route_network)
        projected_line = gpd.GeoSeries(
            [LineString(coordinates)], crs="EPSG:4326"
        ).to_crs(METRIC_CRS).iloc[0]
        projected_coordinates = np.asarray(projected_line.coords)
        route_distances = np.r_[
            0.0,
            np.cumsum(np.hypot(
                np.diff(projected_coordinates[:, 0]),
                np.diff(projected_coordinates[:, 1]),
            )),
        ]
        start_distance = 0.0
        end_distance = float(route_distances[-1])
        sample_distances = np.asarray(results[7], dtype=float)
        radii = np.asarray(results[9], dtype=float)
        section_segments = []
        for index, (first, second) in enumerate(
            zip(coordinates, coordinates[1:])
        ):
            segment_start = float(route_distances[index])
            segment_end = float(route_distances[index + 1])
            clipped_start = max(segment_start, start_distance)
            clipped_end = min(segment_end, end_distance)
            segment_length = segment_end - segment_start
            if clipped_end <= clipped_start or segment_length <= 0:
                continue

            start_ratio = (clipped_start - segment_start) / segment_length
            end_ratio = (clipped_end - segment_start) / segment_length
            clipped_first = [
                float(first[coordinate_index])
                + start_ratio * (
                    float(second[coordinate_index])
                    - float(first[coordinate_index])
                )
                for coordinate_index in range(2)
            ]
            clipped_second = [
                float(first[coordinate_index])
                + end_ratio * (
                    float(second[coordinate_index])
                    - float(first[coordinate_index])
                )
                for coordinate_index in range(2)
            ]
            midpoint_distance = (clipped_start + clipped_end) / 2
            radius = float(np.interp(
                midpoint_distance,
                sample_distances,
                radii,
            ))
            section_segments.append((
                clipped_first,
                clipped_second,
                radius / 1000,
            ))

        if section_segments:
            route_sections.append((
                maglev_train_ids,
                section_segments,
            ))

    if not route_sections:
        return

    all_radii = [
        segment[2]
        for _train_ids, segments in route_sections
        for segment in segments
    ]
    minimum_radius = min(all_radii)
    maximum_radius = max(all_radii)
    minimum_log_radius = math.log10(minimum_radius)
    maximum_log_radius = math.log10(maximum_radius)
    all_map_coordinates = [
        coordinate
        for _train_ids, segments in route_sections
        for first, second, _radius in segments
        for coordinate in (first, second)
    ]
    center = [
        sum(coordinate[1] for coordinate in all_map_coordinates)
        / len(all_map_coordinates),
        sum(coordinate[0] for coordinate in all_map_coordinates)
        / len(all_map_coordinates),
    ]
    curvature_map = folium.Map(
        location=center,
        zoom_start=14,
        control_scale=True,
    )
    for train_ids, segments in route_sections:
        layer = folium.FeatureGroup(
            name=f"Trains {', '.join(map(str, train_ids))}",
            show=True,
        )
        for first, second, radius_km in segments:
            folium.PolyLine(
                locations=[
                    [first[1], first[0]],
                    [second[1], second[0]],
                ],
                color=_speed_color(
                    math.log10(radius_km),
                    minimum_log_radius,
                    maximum_log_radius,
                ),
                weight=6,
                opacity=0.9,
                tooltip=(
                    f"Trains {', '.join(map(str, train_ids))}: "
                    f"curvature radius {radius_km:.2f} km"
                ),
            ).add_to(layer)
        layer.add_to(curvature_map)

    folium.LayerControl(collapsed=False).add_to(curvature_map)
    legend = f"""
    <div style="position: fixed; bottom: 30px; left: 30px;
                width: 250px; z-index: 9999; background: white;
                border: 2px solid grey; padding: 8px;">
      <b>Curvature radius along full maglev routes</b><br>
      Logarithmic colour scale; hover for the radius value.<br>
      <div style="height: 12px; margin: 5px 0; background:
           linear-gradient(to right, blue, green, red);"></div>
      <span style="float: left;">{minimum_radius:.2f} km</span>
      <span style="float: right;">{maximum_radius:.2f} km</span>
    </div>
    """
    curvature_map.get_root().html.add_child(folium.Element(legend))
    curvature_map.fit_bounds([
        [
            min(coordinate[1] for coordinate in all_map_coordinates),
            min(coordinate[0] for coordinate in all_map_coordinates),
        ],
        [
            max(coordinate[1] for coordinate in all_map_coordinates),
            max(coordinate[0] for coordinate in all_map_coordinates),
        ],
    ])
    output_file = ensure_parent_directory(output_file)
    curvature_map.save(output_file)


def get_brake_curve(i, v_max, v_target, F_brake, m, g, alphas_uniform, rotating_factor, resistance_function, dx=1, dt=0.1, return_times=False,):
    velocities = []
    distances = []
    times = []

    v_current = v_max
    x_current = 0
    elapsed = 0.0

    while(v_current > v_target): 
        distances.append(x_current)
        velocities.append(v_current)
        times.append(elapsed)

        # Same braking equation as main simulation
        resistance = resistance_function(v_current)
        dv = (
            F_brake
            - m * g * math.sin(alphas_uniform[i - 1])
            - resistance
        ) * dt / (rotating_factor * m)
        if not np.isfinite(dv) or dv <= 0:
            raise RuntimeError("Brake curve calculation did not converge")
        dv = min(dv, v_current - v_target)
        v_current -= dv
        
        # Calculate distance traveled in this time step
        x_current += v_current * dt
        elapsed += dt

    # Interpolate to get velocities at regular distance intervals
    if len(distances) > 1:
        brake_curve_interpolated = np.interp(np.arange(0, x_current, dx), distances, velocities)
    else:
        brake_curve_interpolated = np.array([v_max])
    
    if return_times:
        times.append(elapsed)
        return brake_curve_interpolated, np.asarray(distances), np.asarray(times)
    return brake_curve_interpolated


def _calculate_braking_time_to_target(
    initial_speed,
    target_speed,
    brake_force,
    mass,
    gravity,
    track_angle,
    rotating_factor,
    resistance_function,
    dt=0.1,
):
    """Integrate braking to a target speed without constructing unused curves."""
    current_speed = initial_speed
    elapsed = 0.0
    while current_speed > target_speed:
        dv = (
            brake_force
            - mass * gravity * math.sin(track_angle)
            - resistance_function(current_speed)
        ) * dt / (rotating_factor * mass)
        if not np.isfinite(dv) or dv <= 0:
            raise RuntimeError("Brake curve calculation did not converge")
        current_speed -= min(dv, current_speed - target_speed)
        elapsed += dt
    return elapsed


def _calculate_brake_limit_profile(
    speed_limits,
    distances,
    maximum_speed,
    brake_force,
    mass,
    gravity,
    track_angles,
    rotating_factor,
    resistance_function,
):
    """Propagate braking constraints backward over the sampled speed limits."""
    speed_limits = np.asarray(speed_limits, dtype=float)
    distances = np.asarray(distances, dtype=float)
    track_angles = np.asarray(track_angles, dtype=float)
    if (
        speed_limits.ndim != 1
        or distances.shape != speed_limits.shape
        or track_angles.shape != speed_limits.shape
    ):
        raise ValueError(
            "speed_limits, distances, and track_angles must be equal-length "
            "one-dimensional arrays"
        )
    if speed_limits.size == 0:
        return speed_limits.copy()
    if np.any(np.diff(distances) <= 0):
        raise ValueError("distances must be strictly increasing")

    brake_limits = np.minimum(speed_limits, maximum_speed)
    for index in range(len(speed_limits) - 2, -1, -1):
        target_speed = brake_limits[index + 1]
        maximum_at_index = brake_limits[index]
        if maximum_at_index <= target_speed:
            continue
        distance_step = distances[index + 1] - distances[index]

        def braking_residual(candidate_speed):
            deceleration = (
                brake_force
                - mass * gravity * math.sin(track_angles[index])
                - resistance_function(candidate_speed)
            ) / (rotating_factor * mass)
            if not np.isfinite(deceleration) or deceleration <= 0:
                raise RuntimeError("Brake curve calculation did not converge")
            return (
                candidate_speed**2
                - target_speed**2
                - 2 * deceleration * distance_step
            )

        if braking_residual(maximum_at_index) <= 0:
            continue

        lower_speed = target_speed
        upper_speed = maximum_at_index
        for _ in range(40):
            candidate_speed = (lower_speed + upper_speed) / 2
            if braking_residual(candidate_speed) > 0:
                upper_speed = candidate_speed
            else:
                lower_speed = candidate_speed
        brake_limits[index] = lower_speed
    return brake_limits


def find_speed_limit_changes(speed_limits):
    tolerance = 1E-6
    change_points = [
        i for i in range(1, len(speed_limits))
        if not np.isclose(
            speed_limits[i],
            speed_limits[i - 1],
            rtol=0.0,
            atol=tolerance,
            equal_nan=True,
        )
    ]

    return change_points

def calculate_speed_limit(r, g, max_centripetal_acceleration, vehicle_max_speed, theta=0, vehicle_type=None, infrastructure_speed_limit=None,):
    """Return the applicable speed limit in metres per second.

    Non-maglev vehicles use a finite infrastructure limit in preference to
    the geometric limit. ``max_centripetal_acceleration`` is expressed as a
    fraction of gravity; the vehicle maximum remains an upper bound.
    """
    vehicle_type = train_type if vehicle_type is None else vehicle_type
    if (
        str(vehicle_type).lower() != "maglev"
        and infrastructure_speed_limit is not None
    ):
        if isinstance(
            infrastructure_speed_limit, (int, float, np.number)
        ):
            infrastructure_limit = float(infrastructure_speed_limit)
        else:
            infrastructure_limit = parse_speed_limit(
                infrastructure_speed_limit
            )
        if np.isfinite(infrastructure_limit):
            return min(infrastructure_limit, vehicle_max_speed)

    lateral_acceleration = max_centripetal_acceleration * g
    geometric_max = math.sqrt(
        r * (
            lateral_acceleration / math.cos(theta)
            + g * math.tan(theta)
        )
    )
    return min(geometric_max, vehicle_max_speed)

def calculate_air_resistance(v, C_d, rho, A):
    return 0.5*C_d*rho*A*v**2

def parse_speed_limit(value):
    """Return a GeoJSON speed limit in m/s, or infinity when it is unavailable."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("inf")

    match = re.search(r"\d+(?:\.\d+)?", str(value))
    if match is None:
        return float("inf")

    return float(match.group()) / 3.6

def standardize_speed_limits(speed_limits, distances=None, section_length_m=2000, max_interval_samples=None):
    """Standardize speed limits by fixed track sections.

    If distances are supplied, each section is a block of track of length
    section_length_m (default 2000 m). The standardized limit for every point in a
    section is the minimum speed limit seen anywhere in that section.

    The legacy sample-based behavior is retained as a fallback for callers that do
    not provide distances.
    """
    speed_limits = np.asarray(speed_limits, dtype=float)
    standardized = speed_limits.copy()

    if speed_limits.size == 0:
        return standardized

    if distances is not None:
        distances = np.asarray(distances, dtype=float)
        if distances.shape[0] != speed_limits.shape[0]:
            raise ValueError("speed_limits and distances must have the same length")

        section_ids = np.floor(distances / section_length_m).astype(int)
        for section_id in np.unique(section_ids):
            idx = np.where(section_ids == section_id)[0]
            if idx.size == 0:
                continue
            minimum = speed_limits[idx].min()
            standardized[idx] = minimum
        return standardized

    if max_interval_samples is None:
        return standardized

    tolerance = 1E-6
    standardized = speed_limits.copy()
    if len(speed_limits) < 2:
        return standardized

    change_points = find_speed_limit_changes(speed_limits)

    if len(change_points) < 2:
        return standardized

    change_groups = []
    for change_point in change_points:
        if (not change_groups or
                change_point - change_groups[-1][-1] >= max_interval_samples):
            change_groups.append([change_point])
        else:
            change_groups[-1].append(change_point)

    for group in change_groups:
        if len(group) < 2:
            continue

        start = group[0]
        end = group[-1]
        minimum = min(speed_limits[change_point] for change_point in group)
        standardized[start:end + 1] = [minimum] * (end - start + 1)

    return standardized


def _standardize_speed_limits_by_station_pairs(
    speed_limits,
    distances,
    station_stop_distances,
    built_in_limit_mask,
):
    """Bucket calculated limits between consecutive station stops.

    Each station pair uses a bucket width of twice its distance in kilometres
    divided by that distance rounded to the nearest kilometre. Built-in limits
    are retained; bucket minima are applied only where those limits are absent.
    """
    speed_limits = np.asarray(speed_limits, dtype=float)
    distances = np.asarray(distances, dtype=float)
    built_in_limit_mask = np.asarray(built_in_limit_mask, dtype=bool)
    if (
        speed_limits.ndim != 1
        or distances.ndim != 1
        or built_in_limit_mask.ndim != 1
        or speed_limits.shape != distances.shape
        or speed_limits.shape != built_in_limit_mask.shape
    ):
        raise ValueError(
            "speed_limits, distances, and built_in_limit_mask "
            "must be one-dimensional arrays of equal length"
        )
    if np.any(np.diff(distances) < 0):
        raise ValueError("distances must be in non-decreasing order")
    if speed_limits.size == 0:
        return speed_limits.copy()

    station_distances = np.asarray(station_stop_distances, dtype=float)
    if station_distances.size == 0:
        return speed_limits.copy()
    if not np.all(np.isfinite(station_distances)):
        raise ValueError("station_stop_distances must be finite")

    boundaries = np.unique(
        np.concatenate((
            [distances[0]],
            station_distances,
            [distances[-1]],
        ))
    )
    standardized = speed_limits.copy()
    pair_count = len(boundaries) - 1
    for pair_index, (start_distance, end_distance) in enumerate(
        zip(boundaries, boundaries[1:])
    ):
        pair_distance_m = end_distance - start_distance
        if pair_distance_m <= 0:
            continue

        pair_distance_km = pair_distance_m / 1000
        rounded_distance_km = max(
            1,
            int(math.floor(pair_distance_km + 0.5)),
        )
        bucket_width_m = 2 * pair_distance_m / rounded_distance_km
        bucket_count = int(math.ceil(rounded_distance_km / 2))
        for bucket_index in range(bucket_count):
            bucket_start = start_distance + bucket_index * bucket_width_m
            bucket_end = min(end_distance, bucket_start + bucket_width_m)
            in_bucket = distances >= bucket_start
            if (
                pair_index == pair_count - 1
                and bucket_index == bucket_count - 1
            ):
                in_bucket &= distances <= bucket_end
            else:
                in_bucket &= distances < bucket_end

            missing_limit = in_bucket & ~built_in_limit_mask
            unbucketed_limits = speed_limits[in_bucket & np.isfinite(speed_limits)]
            if missing_limit.any() and unbucketed_limits.size:
                standardized[missing_limit] = unbucketed_limits.min()

    return standardized


def _infrastructure_limit_mask(
    sample_distances,
    infrastructure_distances,
    infrastructure_limits,
    uses_infrastructure_limits,
):
    sample_distances = np.asarray(sample_distances, dtype=float)
    if not uses_infrastructure_limits:
        return np.zeros(sample_distances.shape, dtype=bool)
    return np.interp(
        sample_distances,
        infrastructure_distances,
        np.isfinite(infrastructure_limits).astype(float),
    ) >= 0.5


def calculate_speed_limit_geojson(geojson, g, max_centripetal_acceleration, vehicle_max_speed):
    """Calculate speed limits for a GeoJSON track.

    The speed limit is the minimum of the geometric limit and the vehicle's maximum
    speed. The geometric limit is based on the radius of curvature and the maximum
    centripetal acceleration.
    """
    if not geojson or 'features' not in geojson:
        raise ValueError("Invalid GeoJSON data")

    features = geojson['features']
    if not features:
        raise ValueError("GeoJSON has no features")

    speed_limits = []
    for feature in features:
        geometry = feature.get('geometry')
        if not geometry or geometry.get('type') != 'LineString':
            continue

        coordinates = geometry.get('coordinates', [])
        if len(coordinates) < 2:
            continue


    x = coordinates['x'].to_numpy()
    y = coordinates['y'].to_numpy()
    z = coordinates['elevation'].to_numpy()

    # Calculate radius of curvature for each segment
    alphas = [0.0] #track slope at each point
    speed_limits = []
        
    #calculating distance along track for each point and radius of curvature of each point
    d = 0 #cumulative distance along track to make the loop work
    s = [0] #distance along track at each point
    for i in range(1, len(x)):
        d += math.sqrt((x[i] - x[i - 1])**2 + (y[i] - y[i - 1])**2)
                
        s.append(d)
        
        for i in range(1, len(z)):
            delta_s = s[i] - s[i - 1]
            delta_z = z[i] - z[i - 1]
            alphas.append(math.atan2(delta_z, delta_s))
        
        ###THIS CORRESPONDS TO s, but does not correspond to s after it is normalized
        alphas = np.array(alphas) #track angle at each point, in radians
                
        spline_x = interp.UnivariateSpline(s, x, k = 5)
        spline_y = interp.UnivariateSpline(s, y, k = 5)
        spline_alphas = interp.UnivariateSpline(s, alphas, k = 5)

        #normalizing size of s steps    
        S = np.linspace(s[0], s[-1], S_POINTS)
        alphas_uniform = spline_alphas(S)
        
        derivative_x_1 = spline_x(S, nu = 1)
        derivative_y_1 = spline_y(S, nu = 1)

        derivative_x_2 = spline_x(S, nu = 2)
        derivative_y_2 = spline_y(S, nu = 2)

        #both values are placeholders because I don't have data
        thetas_conventional = np.full(len(S), 0.25) #track cant angle at each point, in radians
        thetas_maglev = np.full(len(S), 0.1) #track cant angle at each point, in radians
                
        curvature = abs(
            derivative_x_1 * derivative_y_2
            - derivative_y_1 * derivative_x_2
        ) / np.maximum(
            (derivative_x_1**2 + derivative_y_1**2)**(3 / 2),
            1e-12,
        )
        radii_of_curvature = 1 / np.maximum(curvature, 1e-12)
        
        for i in range(len(radii_of_curvature)):
            speed_limits.append(calculate_speed_limit(radii_of_curvature[i], g, MAX_CENTRIPETAL_ACCELERATION, MAX_TRAIN_SPEED, thetas_conventional[i]))

    return speed_limits

def calculate_davis_resistance(rolling_stock_attributes, v,):
    """Calculate Davis resistance in newtons for speed ``v`` in m/s."""
    return (
        rolling_stock_attributes["constant resistance (n)"]
        + rolling_stock_attributes["linear resistance (ns/m)"] * v
        + rolling_stock_attributes["quadratic resistance (ns^2/m^2)"] * v**2
    )

def calculate_magnetic_resistance(rolling_stock_attributes, v):
    """Calculate magnetic resistance in newtons for speed ``v`` in m/s."""
    n_em = rolling_stock_attributes["number of cars"]
    F_maglev = (
        rolling_stock_attributes["max tractive force (n)"]
        / (1000 * n_em)
    )
    P_LG = 75 # kW per car for levitation and onboard electronics

    if v>100/3.6:
        # This auxiliary power is not propulsion power.
        F_LG = 1000*n_em*(P_LG/v-0.2)
    else:
        F_LG = 0

    F_EM = 1000*n_em*(0.1*math.sqrt(v)+0.02*v**0.7)

    F_magnetic = F_LG+F_EM
    return F_magnetic


def _next_departure_speed_limit(position, distances, speed_limits, brake_limits):
    """Return the next sampled speed limit when departing a zero-speed point."""
    next_index = int(np.searchsorted(distances, position, side="right"))
    if next_index >= len(distances):
        return None
    next_limit = min(speed_limits[next_index], brake_limits[next_index])
    if next_limit > 0.05:
        return float(position), float(next_limit)
    if (
        next_index + 1 < len(distances)
        and distances[next_index] - position <= 0.1
    ):
        following_limit = min(
            speed_limits[next_index + 1],
            brake_limits[next_index + 1],
        )
        if following_limit > 0.05:
            return float(distances[next_index]), float(following_limit)
    return None


def _create_resistance_function(rolling_stock_attributes, is_maglev):
    if is_maglev:
        air_density = 1.204
        frontal_area = (
            rolling_stock_attributes["width (m)"]
            * rolling_stock_attributes["height (m)"]
        )

        def resistance(speed):
            return (
                calculate_air_resistance(
                    speed,
                    rolling_stock_attributes["drag coefficient"],
                    air_density,
                    frontal_area,
                )
                + calculate_magnetic_resistance(
                    rolling_stock_attributes,
                    speed,
                )
            )

        return resistance
    return lambda speed: calculate_davis_resistance(
        rolling_stock_attributes,
        speed,
    )


def calculate_route_data(route_network, station_stops_for_route=(), infrastructure_graph=None, vehicle_type="conventional", rolling_stock_data=None, route_id=None,):
    """Calculate running data using the configured constant traction for maglev."""
    if rolling_stock_data is None:
        raise ValueError("Rolling-stock data is required for route calculation")
    attributes = resolve_rolling_stock_attributes(
        vehicle_type,
        rolling_stock_data,
    )
    required_attributes = [
        "mass (kg)",
        "brake acceleration (m/s^2)",
        "max tractive force (n)",
        "max speed (km/h)",
    ]
    normalized_vehicle_type = str(vehicle_type).strip().casefold()
    is_maglev = all(
        component.strip() == "maglev"
        for component in normalized_vehicle_type.split("+")
    )
    if is_maglev:
        required_attributes.extend([
            "length (m)",
            "width (m)",
            "height (m)",
            "drag coefficient",
            "number of cars",
            "max tractive force (n)",
        ])
    else:
        required_attributes.extend([
            "power (w)",
            "quadratic resistance (ns^2/m^2)",
            "constant resistance (n)",
        ])
    missing_attributes = [
        attribute for attribute in required_attributes
        if attribute not in attributes
    ]
    if missing_attributes:
        raise ValueError(
            f"Rolling-stock data for {vehicle_type!r} is missing: "
            + ", ".join(missing_attributes)
        )
    rotating_factor = attributes.get("rotating mass factor", 1.0)
    m = attributes["mass (kg)"]
    brake_acceleration = attributes["brake acceleration (m/s^2)"]
    g = 9.81 #gravity constant, m/s^2
    max_lateral_acceleration_g = (
        MAX_MAGLEV_LATERAL_ACCELERATION_G
        if is_maglev
        else MAX_LATERAL_ACCELERATION_G
    )
    MAX_TRAIN_SPEED = attributes["max speed (km/h)"] / 3.6
    F_max = attributes["max tractive force (n)"]
    if is_maglev:
        F_maglev = F_max
    F_brake = brake_acceleration * rotating_factor * m
    resistance_function = _create_resistance_function(
        attributes,
        is_maglev,
    )
    S_POINTS = 50000

    coordinates, infrastructure_speed_limits, route_segments = _route_points(
        route_network,
        include_speed_limits=True,
        include_route_segments=True,
    )
    x = []
    y = []
    z = []
    projected_line = gpd.GeoSeries(
        [LineString(coordinates)], crs="EPSG:4326"
    ).to_crs(METRIC_CRS).iloc[0]
    for original_coordinate, projected_coordinate in zip(
        coordinates, projected_line.coords
    ):
        x.append(projected_coordinate[0])
        y.append(projected_coordinate[1])
        z.append(original_coordinate[2] if len(original_coordinate) > 2 else 0.0)

    if len(x) < 2:
        raise ValueError("GeoJSON must contain at least one LineString with two points")

    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    infrastructure_speed_limits = np.asarray(infrastructure_speed_limits)

    
    alphas = [0.0] #track slope at each point
    speed_limits = []

    #calculating distance along track for each point and radius of curvature of each point
    d = 0 #cumulative distance along track to make the loop work
    s = [0] #distance along track at each point
    for i in range(1, len(x)):
        d += math.sqrt((x[i] - x[i - 1])**2 + (y[i] - y[i - 1])**2)
        
        s.append(d)

    if infrastructure_graph is None:
        infrastructure_graph = route_network
    route_events = _simplified_route_events(
        route_network,
        infrastructure_graph,
        route_segments,
        coordinates,
        np.asarray(s),
    )
    route_node_events = _route_node_events(
        route_network,
        route_segments,
        coordinates,
        np.asarray(s),
    )
    route_edge_events = []
    for segment in route_segments:
        for edge in segment["edges"]:
            route_edge_events.append({
                "edge_id": edge["edge_id"],
                "origin": route_network.nodes[edge["origin"]].get(
                    "node_id",
                    edge["origin"],
                ),
                "destination": route_network.nodes[edge["destination"]].get(
                    "node_id",
                    edge["destination"],
                ),
                "start_distance": float(s[edge["start_index"]]),
                "end_distance": float(s[edge["end_index"]]),
            })

    for i in range(1, len(z)):
        delta_s = s[i] - s[i - 1]
        delta_z = z[i] - z[i - 1]
        alphas.append(math.atan2(delta_z, delta_s))

    ###THIS CORRESPONDS TO s, but does not correspond to s after it is normalized
    alphas = np.array(alphas) #track angle at each point, in radians
        
    curvature_line = LineString(np.column_stack((x, y))).simplify(
        1.0,
        preserve_topology=False,
    )
    curvature_coordinates = np.asarray(curvature_line.coords)
    curvature_x = curvature_coordinates[:, 0]
    curvature_y = curvature_coordinates[:, 1]
    curvature_s = np.r_[
        0.0,
        np.cumsum(np.hypot(
            np.diff(curvature_x),
            np.diff(curvature_y),
        )),
    ]
    spline_x = interp.UnivariateSpline(
        curvature_s,
        curvature_x,
        k=3,
        s=1000.0,
    )
    spline_y = interp.UnivariateSpline(
        curvature_s,
        curvature_y,
        k=3,
        s=1000.0,
    )
    spline_alphas = interp.UnivariateSpline(s, alphas, k = 5)

    #normalizing size of s steps    
    S = np.linspace(s[0], s[-1], S_POINTS)
    alphas_uniform = spline_alphas(S)

    curvature_S = np.linspace(curvature_s[0], curvature_s[-1], S_POINTS)
    derivative_x_1 = spline_x(curvature_S, nu=1)
    derivative_y_1 = spline_y(curvature_S, nu=1)
        
    derivative_x_2 = spline_x(curvature_S, nu=2)
    derivative_y_2 = spline_y(curvature_S, nu=2)

    #both values are placeholders because I don't have data
    thetas_conventional = np.full(len(S), 0.25) #track cant angle at each point, in radians
    thetas_maglev = np.full(
        len(S),
        MAX_MAGLEV_CANT_ANGLE_RADIANS,
    )
        
    curvature = abs(
        derivative_x_1 * derivative_y_2
        - derivative_y_1 * derivative_x_2
    ) / np.maximum(
        (derivative_x_1**2 + derivative_y_1**2)**(3 / 2),
        1e-12,
    )
    radii_of_curvature = 1 / np.maximum(curvature, 1e-12)

    infrastructure_limits_curvature = np.interp(
        curvature_S,
        np.asarray(s),
        infrastructure_speed_limits,
        left=infrastructure_speed_limits[0],
        right=infrastructure_speed_limits[-1],
    )
    curvature_speed_limits = []
    for i, radius in enumerate(radii_of_curvature):
           curvature_speed_limits.append(calculate_speed_limit(
               radius,
               g,
               max_lateral_acceleration_g,
               MAX_TRAIN_SPEED,
               (
                   thetas_maglev[i]
                   if is_maglev
                   else thetas_conventional[i]
               ),
               vehicle_type="maglev" if is_maglev else normalized_vehicle_type,
               infrastructure_speed_limit=infrastructure_limits_curvature[i],
           ))

    radii_of_curvature = np.interp(
        S,
        curvature_S,
        radii_of_curvature,
    )
    speed_limits = np.interp(
        S,
        curvature_S,
        curvature_speed_limits,
    )

    times = [0]
    positions = [0]
    velocities = [0]
    c_accelerations = [0]
    x_accelerations = [0]
    c_forces = [0]
    x_forces = [0]

    t=0
    x=S[0] #should always be equal to 0, but in case it isn't this ensures there is no error
    v=0
    dt = 0.1 #seconds
    i=0 #index for distance-based arrays
    k=1 #index for time-based arrays
    dv = 0
    iteration_count = 0

    station_stop_distances = _station_stop_distances(
        route_network,
        route_segments,
        coordinates,
        np.asarray(s),
        station_stops_for_route,
    )
    built_in_limit_mask = _infrastructure_limit_mask(
        S,
        curvature_S,
        infrastructure_limits_curvature,
        uses_infrastructure_limits=not is_maglev,
    )
    speed_limits = _standardize_speed_limits_by_station_pairs(
        speed_limits,
        S,
        station_stop_distances,
        built_in_limit_mask,
    )
    for stop_distance in station_stop_distances:
        stop_index = min(
            len(speed_limits) - 1,
            int(np.searchsorted(S, stop_distance, side="left")),
        )
        speed_limits[stop_index] = 0

    max_iterations = 100000  # Prevent infinite loops

    brake_limits = _calculate_brake_limit_profile(
        speed_limits,
        S,
        MAX_TRAIN_SPEED,
        F_brake,
        m,
        g,
        alphas_uniform,
        rotating_factor,
        resistance_function,
    )

    while(x < S[-1]):
        iteration_count += 1
        if iteration_count > max_iterations:
            route_identifier = (
                route_id
                if route_id is not None
                else route_network.graph.get("route_node_ids", "unknown")
            )
            print(
                f"Warning: Max iterations ({max_iterations}) reached for "
                f"route {route_identifier!r}. Stopping simulation."
            )
            break
        
        # If very close to end and velocity is near 0, exit
        if S[-1] - x < 1.0 and v < 0.01:
            x = S[-1]
            break
        
        strategy = ""
        dv = 0  

        # Look ahead to the speed limit at the next position
        x_new = positions[k-1]+v*dt
        limit_at_new_position = np.interp(x_new, S, speed_limits)
        brake_limit_at_new_position = np.interp(x_new, S, brake_limits)
        
        # The effective speed limit is the minimum of speed limit and brake limit
        effective_limit_at_new_position = min(limit_at_new_position, brake_limit_at_new_position)

        if (effective_limit_at_new_position<velocities[k-1]) and strategy == "":
            strategy = "braking"
        elif (
            velocities[k - 1] == 0
            and effective_limit_at_new_position <= 0.05
        ):
            departure_limit = _next_departure_speed_limit(
                x_new,
                S,
                speed_limits,
                brake_limits,
            )
            if departure_limit is not None:
                x_new, effective_limit_at_new_position = departure_limit
                strategy = "accelerating"
            else:
                strategy = "max_speed"
        elif(effective_limit_at_new_position-velocities[k-1])<0.05 and strategy == "":
            strategy = "max_speed"
        elif((velocities[k-1]-effective_limit_at_new_position)<0.05 and strategy == ""):
            strategy = "accelerating"

        if strategy == "accelerating" and velocities[k-1] !=0:
            tractive_force = (
                F_maglev
                if is_maglev
                else min(
                    attributes["power (w)"] / velocities[k - 1],
                    F_max,
                )
            )
            dv = (
                tractive_force
                - m * g * math.sin(alphas_uniform[i - 1])
                - resistance_function(velocities[k - 1])
            ) * dt / (rotating_factor * m)
            v_new = velocities[k-1]+dv
            # Cap acceleration to not exceed effective limit
            v_new = min(v_new, effective_limit_at_new_position)
            # Recalculate dv to match capped velocity
            dv = v_new - velocities[k-1]
        
        #handles initial case where velocity is 0
        elif strategy == "accelerating" and velocities[k-1] == 0:
            tractive_force = F_maglev if is_maglev else F_max
            dv = (
                tractive_force
                - m * g * math.sin(alphas_uniform[i - 1])
                - resistance_function(velocities[k - 1])
            ) * dt / (rotating_factor * m)
            v_new = velocities[k-1]+dv
            # Cap acceleration to not exceed effective limit
            v_new = min(v_new, effective_limit_at_new_position)
            # Recalculate dv to match capped velocity
            dv = v_new - velocities[k-1]

        
        if strategy == "max_speed":
            v_new = v
            dv = 0

        elif strategy == "braking":
            dv = (
                F_brake
                - m * g * math.sin(alphas_uniform[i - 1])
                - resistance_function(velocities[k - 1])
            ) * dt / (rotating_factor * m)
            
            v_new = velocities[k-1] - dv
            if v_new < 0:
                v_new = 0.0

        positions.append(x_new)
        velocities.append(v_new)
        times.append(t + dt)
        c_accelerations.append(v_new**2/radii_of_curvature[i])
        x_accelerations.append(dv/dt)
        c_forces.append(
            m * v_new**2 / radii_of_curvature[i]
        )
        x_forces.append(m * dv / dt)

        x=x_new
        v=v_new
        t+=dt
        k+=1

        #update i so that it corresponds to different array shape for S, speed_limits, alphas
        while(x>S[i] and i < len(S)-1):
            i+=1

    
    return (
        times,
        positions,
        velocities,
        c_accelerations,
        x_accelerations,
        c_forces,
        x_forces,
        S,
        alphas_uniform,
        radii_of_curvature,
        speed_limits,
        brake_limits,
        route_events,
        route_node_events,
        route_edge_events,
    )
 

def _route_calculation_signature(route_network, station_stops, vehicle_type):
    """Return canonical route geometry, limits, stops, and stock identity."""
    coordinates, speed_limits, route_segments = _route_points(
        route_network,
        include_speed_limits=True,
        include_route_segments=True,
    )
    geometry_signature = tuple(
        tuple(round(float(value), 9) for value in coordinate)
        for coordinate in coordinates
    )
    speed_limit_signature = tuple(
        "inf" if not np.isfinite(limit) else round(float(limit), 9)
        for limit in speed_limits
    )
    projected_coordinates = np.asarray(
        _projected_geometry(LineString(coordinates)).coords,
        dtype=float,
    )
    route_distances = np.r_[
        0.0,
        np.cumsum(np.hypot(
            np.diff(projected_coordinates[:, 0]),
            np.diff(projected_coordinates[:, 1]),
        )),
    ]
    station_positions = []
    seen_nodes = set()
    for segment in route_segments:
        start_index = segment["start_index"]
        end_index = segment["end_index"]
        coordinate_slice = coordinates[start_index:end_index + 1]
        distance_slice = route_distances[start_index:end_index + 1]
        for node in segment["path_nodes"]:
            if node in seen_nodes:
                continue
            seen_nodes.add(node)
            station = route_network.nodes[node].get("station")
            if station in (None, "", "None"):
                continue
            node_index = min(
                range(len(coordinate_slice)),
                key=lambda index: (
                    (float(coordinate_slice[index][0]) - float(node[0])) ** 2
                    + (float(coordinate_slice[index][1]) - float(node[1])) ** 2
                ),
            )
            station_positions.append((
                " ".join(str(station).split()).casefold(),
                round(float(distance_slice[node_index]), 3),
            ))
    stop_distance_signature = tuple(station_positions)

    return (
        geometry_signature,
        speed_limit_signature,
        tuple(station_stops),
        stop_distance_signature,
        str(vehicle_type).strip(),
    )


def _route_event_results(route_network, infrastructure_graph):
    """Rebuild route event metadata without recalculating train dynamics."""
    coordinates, _limits, route_segments = _route_points(
        route_network,
        include_speed_limits=True,
        include_route_segments=True,
    )
    projected_route = _projected_geometry(LineString(coordinates))
    projected_coordinates = np.asarray(projected_route.coords, dtype=float)
    distances = np.r_[
        0.0,
        np.cumsum(np.hypot(
            np.diff(projected_coordinates[:, 0]),
            np.diff(projected_coordinates[:, 1]),
        )),
    ]
    return (
        _simplified_route_events(
            route_network,
            infrastructure_graph,
            route_segments,
            coordinates,
            distances,
        ),
        _route_node_events(
            route_network,
            route_segments,
            coordinates,
            distances,
        ),
        [
            {
                "edge_id": edge["edge_id"],
                "origin": route_network.nodes[edge["origin"]].get(
                    "node_id",
                    edge["origin"],
                ),
                "destination": route_network.nodes[edge["destination"]].get(
                    "node_id",
                    edge["destination"],
                ),
                "start_distance": float(distances[edge["start_index"]]),
                "end_distance": float(distances[edge["end_index"]]),
            }
            for segment in route_segments
            for edge in segment["edges"]
        ],
    )


def _reuse_cached_route_data(
    cached_route_data,
    route_network,
    infrastructure_graph,
):
    cached_network, cached_results = cached_route_data
    if (
        tuple(cached_network.graph.get("route_node_ids", ()))
        == tuple(route_network.graph.get("route_node_ids", ()))
        and tuple(cached_network.graph.get("assigned_edges", ()))
        == tuple(route_network.graph.get("assigned_edges", ()))
    ):
        return cached_route_data

    if not isinstance(cached_results, (tuple, list)) or len(cached_results) < 15:
        return cached_route_data
    refreshed_results = list(cached_results)
    refreshed_results[12:15] = _route_event_results(
        route_network,
        infrastructure_graph,
    )
    return route_network, refreshed_results


def calculate_identical_route_data(
    route_graphs,
    station_stops_by_train,
    infrastructure_graph,
    train_types_by_train,
    rolling_stock_data,
    calculation_cache=None,
    alternate_arnhem_platforms=False,
    cache_stats=None,
):
    """Calculate one result per matching train/case or route signature.

    Matching train numbers in the same Arnhem case variant reuse cached
    results before route construction. Otherwise, ordered nodes, edges, and
    station stops determine whether an existing calculation can be reused.
    """
    calculated = (
        ROUTE_TRAVEL_TIME_CACHE
        if calculation_cache is None
        else calculation_cache
    )
    if cache_stats is not None:
        cache_stats.clear()
        cache_stats.update({
            "train_case_cache_hits": 0,
            "route_signature_cache_hits": 0,
            "calculations": 0,
        })
    route_data_by_train = {}
    group_examples = {}
    route_errors = {}
    total_routes = len(route_graphs)
    for route_number, (train_id, route_graph) in enumerate(
        route_graphs.items(),
        start=1,
    ):
        print(
            f"Running-time progress: route {route_number}/{total_routes} "
            f"({train_id}) starting...",
            flush=True,
        )
        train_number = _route_source_train_id(route_graph, train_id)
        vehicle_type = train_types_by_train.get(train_id)
        if vehicle_type is None:
            vehicle_type = train_types_by_train.get(str(train_id))
        if vehicle_type is None or not str(vehicle_type).strip():
            route_errors[train_id] = {
                "vehicle_type": "",
                "error_type": "MissingTrainTypeError",
                "error": (
                    f"No train type is recorded for route {train_id!r}"
                ),
            }
            print(
                f"Running-time progress: route {route_number}/{total_routes} "
                f"({train_id}) failed: missing train type.",
                flush=True,
            )
            continue
        route_number_key = (
            train_number.casefold(),
            bool(alternate_arnhem_platforms),
            str(vehicle_type).strip(),
        )
        if calculated is ROUTE_TRAVEL_TIME_CACHE:
            cached_route = ROUTE_NUMBER_CACHE.get(route_number_key)
            if cached_route is not None:
                cached_signature, cached_route_data = cached_route
                route_data_by_train[train_id] = cached_route_data
                group_examples.setdefault(cached_signature, train_id)
                if cache_stats is not None:
                    cache_stats["train_case_cache_hits"] += 1
                print(
                    f"Running-time progress: route "
                    f"{route_number}/{total_routes} ({train_id}) reused "
                    "the train-number/case calculation.",
                    flush=True,
                )
                continue

        try:
            route_network = build_used_routes_network(
                {train_id: route_graph}
            )
            station_stops = tuple(
                _route_input_for_train(
                    station_stops_by_train,
                    train_id,
                    route_graph,
                    (),
                )
            )
            signature = _route_calculation_signature(
                route_network,
                station_stops,
                vehicle_type,
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            ArithmeticError,
            nx.NetworkXException,
        ) as error:
            route_errors[train_id] = {
                "vehicle_type": vehicle_type,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            print(
                f"Running-time progress: route {route_number}/{total_routes} "
                f"({train_id}) failed while building its route: {error}",
                flush=True,
            )
            continue

        reused_signature = signature in calculated
        if not reused_signature:
            print(
                f"Running-time progress: route "
                f"{route_number}/{total_routes} ({train_id}) calculating "
                "running times...",
                flush=True,
            )
            try:
                results = calculate_route_data(
                    route_network,
                    station_stops,
                    infrastructure_graph,
                    vehicle_type,
                    rolling_stock_data,
                    route_id=train_id,
                )
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                ArithmeticError,
                nx.NetworkXException,
            ) as error:
                error_details = {
                    "vehicle_type": vehicle_type,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                route_errors[train_id] = error_details
                print(
                    f"Running-time progress: route "
                    f"{route_number}/{total_routes} ({train_id}) failed "
                    f"during running-time calculation: {error}",
                    flush=True,
                )
                continue
            calculated[signature] = (
                route_network,
                results,
            )
            group_examples[signature] = train_id
            if cache_stats is not None:
                cache_stats["calculations"] += 1
        elif cache_stats is not None:
            cache_stats["route_signature_cache_hits"] += 1
        cached_route_data = calculated[signature]
        route_data_by_train[train_id] = (
            _reuse_cached_route_data(
                cached_route_data,
                route_network,
                infrastructure_graph,
            )
            if reused_signature
            else cached_route_data
        )
        group_examples.setdefault(signature, train_id)
        if reused_signature:
            print(
                f"Running-time progress: route {route_number}/{total_routes} "
                f"({train_id}) reused a matching route profile.",
                flush=True,
            )
        else:
            print(
                f"Running-time progress: route {route_number}/{total_routes} "
                f"({train_id}) running-time calculation complete.",
                flush=True,
            )
        if calculated is ROUTE_TRAVEL_TIME_CACHE:
            ROUTE_NUMBER_CACHE[route_number_key] = (
                signature,
                calculated[signature],
            )
    return route_data_by_train, group_examples, route_errors


def write_route_calculation_errors(
    route_errors,
    output_file: str | Path = ROUTE_ERRORS_FILE,
):
    """Write failed route IDs and their calculation errors to CSV."""
    output_file = ensure_parent_directory(output_file)
    with output_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Train ID", "Vehicle Type", "Error Type", "Error"])
        for train_id, details in route_errors.items():
            writer.writerow([
                train_id,
                details["vehicle_type"],
                details["error_type"],
                details["error"],
            ])


def _schedule_node_events(route_node_events, station_stops):
    """Match scheduled stations to their ordered labelled route nodes."""
    normalized_events = [
        (
            " ".join(str(event["station"]).split()).casefold(),
            event,
        )
        for event in route_node_events
        if event.get("station") not in (None, "None")
    ]
    events_by_station = {}
    for key, event in normalized_events:
        events_by_station.setdefault(key, []).append(event)

    schedule_events = []
    used_occurrences = {}
    for station_index, station in enumerate(station_stops):
        key = " ".join(str(station).split()).casefold()
        occurrences = events_by_station.get(key, [])
        occurrence_index = used_occurrences.get(key, 0)
        if occurrence_index >= len(occurrences):
            raise ValueError(
                f"Station {station!r} has no route node for schedule position "
                f"{station_index + 1}"
            )
        schedule_events.append(occurrences[occurrence_index])
        used_occurrences[key] = occurrence_index + 1
    return schedule_events


def _maximum_speed_between_distances(start_distance, end_distance, positions, velocities,):
    """Return the highest simulated speed reached between two route nodes."""
    lower_distance, upper_distance = sorted(
        (float(start_distance), float(end_distance))
    )
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    in_edge = (
        (positions >= lower_distance)
        & (positions <= upper_distance)
    )
    edge_velocities = velocities[in_edge]
    edge_velocities = np.append(
        edge_velocities,
        np.interp(
            [lower_distance, upper_distance],
            positions,
            velocities,
        ),
    )
    return float(np.max(edge_velocities) * 3.6)


def write_route_node_parquets(route_data_by_train, station_stops_by_train, output_folder=ROUTE_DATA_FOLDER,):
    """Write station-stop and pass-through travel-time rows for each train."""
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    for train_id, (_route_network, results) in route_data_by_train.items():
        station_stops = _route_input_for_train(
            station_stops_by_train,
            train_id,
            _route_network,
            (),
        )
        schedule_events = _schedule_node_events(
            results[13],
            station_stops,
        )
        event_rows = [
            (event, "stop") for event in schedule_events
        ]
        route_events_by_node = {
            str(event["node_id"]): event for event in results[13]
        }
        for stop in _route_network.graph.get("pass_through_stops", ()):
            node_id = str(stop.get("node_id"))
            event = route_events_by_node.get(node_id)
            if event is None:
                raise ValueError(
                    f"Pass-through at {stop.get('station')!r} for train "
                    f"{train_id!r} is missing from route-node events"
                )
            event_rows.append((event, "pass_through"))
        event_rows.sort(key=lambda item: item[0]["distance"])

        times = np.asarray(results[0])
        positions = np.asarray(results[1])
        rows = []
        for index, (event, event_type) in enumerate(event_rows):
            if index + 1 < len(event_rows):
                next_event = event_rows[index + 1][0]
                travel_time = float(np.interp(
                    next_event["distance"],
                    positions,
                    times,
                ) - np.interp(
                    event["distance"],
                    positions,
                    times,
                ))
            else:
                travel_time = np.nan
            rows.append([event["station"], event_type, travel_time])
        pd.DataFrame(
            rows,
            columns=[
                "Node",
                "Event type",
                "Travel time to following node (s)",
            ],
        ).to_parquet(output_path / f"train_{train_id}.parquet", index=False)


def save_speed_profile_graphs(
    route_data_by_train,
    group_examples,
    output_folder=SPEED_PROFILE_IMAGE_DIR,
):
    """Save current route profiles and remove stale versions for those trains."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    example_train_ids = set(group_examples.values())
    written_profile_names = set()
    for group_number, (signature, example_train_id) in enumerate(
        group_examples.items(),
        start=1,
    ):
        output_file = output_folder / (
            f"route_group_{group_number}_train_{example_train_id}_"
            "speed_profile.png"
        )
        if signature in SAVED_ROUTE_VISUALIZATION_SIGNATURES:
            written_profile_names.update(
                existing_file.name
                for existing_file in output_folder.glob(
                    f"route_group_*_train_{example_train_id}_"
                    "speed_profile.png"
                )
            )
            continue

        _route_network, results = route_data_by_train[example_train_id]
        positions = np.asarray(results[1], dtype=float)
        velocities = np.asarray(results[2], dtype=float) * 3.6
        distances = np.asarray(results[7], dtype=float)
        speed_limits = np.asarray(results[10], dtype=float) * 3.6
        brake_limits = np.asarray(results[11], dtype=float) * 3.6
        group_train_ids = [
            train_id
            for train_id, data in route_data_by_train.items()
            if data is route_data_by_train[example_train_id]
        ]

        figure, axis = plt.subplots(figsize=(14, 7))
        axis.plot(
            positions / 1000,
            velocities,
            color="blue",
            linewidth=1.2,
            label="Actual speed",
        )
        axis.step(
            distances / 1000,
            speed_limits,
            where="post",
            color="red",
            linewidth=1.0,
            label="Speed limit",
        )
        finite_brake_limits = np.where(
            np.isfinite(brake_limits),
            brake_limits,
            np.nan,
        )
        axis.plot(
            distances / 1000,
            finite_brake_limits,
            color="green",
            linewidth=1.0,
            label="Braking curve",
        )
        station_events = [
            event
            for event in (results[12] or ())
            if isinstance(event.get("node"), str)
        ]
        for station_index, event in enumerate(station_events):
            station_distance = float(event["distance"]) / 1000
            axis.axvline(
                station_distance,
                color="grey",
                linewidth=0.7,
                linestyle=":",
                alpha=0.65,
                label=(
                    "Station / pass-through"
                    if station_index == 0
                    else None
                ),
            )
            axis.text(
                station_distance,
                0.99 - (station_index % 4) * 0.09,
                event["node"],
                transform=axis.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
                fontsize=6,
                clip_on=True,
            )
        axis.set_xlabel("Distance along route (km)")
        axis.set_ylabel("Speed (km/h)")
        axis.set_title(
            f"Train group {group_number} speed profile "
            f"(example train {example_train_id}; trains "
            f"{', '.join(map(str, group_train_ids))})"
        )
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        written_profile_names.add(output_file.name)
        try:
            figure.savefig(output_file, dpi=200, bbox_inches="tight")
        finally:
            plt.close(figure)
        SAVED_ROUTE_VISUALIZATION_SIGNATURES.add(signature)

    for existing_file in output_folder.glob(
        "route_group_*_train_*_speed_profile.png"
    ):
        if existing_file.name in written_profile_names:
            continue
        match = re.fullmatch(
            r"route_group_\d+_train_(.+)_speed_profile\.png",
            existing_file.name,
        )
        if match and match.group(1) in example_train_ids:
            existing_file.unlink()


def clear_route_speed_map_folder(output_folder):
    """Remove existing files before writing the current route speed maps."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    for existing_file in output_folder.iterdir():
        if existing_file.is_file() or existing_file.is_symlink():
            existing_file.unlink()


def _resolve_case_study_route_graph_files(route_graph_file=None):
    if route_graph_file is None:
        discovered_files = sorted(
            INTERNAL_ROUTES_DIR.glob(f"{ROUTE_GRAPH_FILE.stem}*.pkl")
        )
        route_graph_files = []
        for path in discovered_files:
            is_alternate = path.stem.endswith("_arnhem_alternate")
            for maglev_selection, freight_selection, alternate_arnhem in (
                ACTIVE_CASE_STUDY_SCENARIOS
            ):
                scenario_prefix = (
                    f"{ROUTE_GRAPH_FILE.stem}_maglev_{maglev_selection}_"
                    f"freight_{freight_selection}_"
                )
                if (
                    path.stem.startswith(scenario_prefix)
                    and is_alternate == alternate_arnhem
                ):
                    route_graph_files.append(path)
                    break

        if not route_graph_files:
            route_graph_files = [
                path for path in discovered_files
                if "_maglev_" not in path.stem
                and not path.stem.endswith("_arnhem_alternate")
            ]
    elif isinstance(route_graph_file, (str, Path)):
        route_graph_files = [Path(route_graph_file)]
    else:
        route_graph_files = [Path(path) for path in route_graph_file]

    if not route_graph_files:
        raise FileNotFoundError(
            "No case-study route graph files were found in "
            f"{INTERNAL_ROUTES_DIR}"
        )

    output_suffixes = [
        _case_study_output_suffix(path) for path in route_graph_files
    ]
    if len(set(output_suffixes)) != len(output_suffixes):
        raise ValueError(
            "Case-study route graph files must have unique output names"
        )
    return route_graph_files


def _case_study_output_suffix(route_graph_file):
    stem = Path(route_graph_file).stem
    base_stem = ROUTE_GRAPH_FILE.stem
    if stem == base_stem:
        return ""
    if stem.startswith(f"{base_stem}_"):
        return stem[len(base_stem) + 1:]
    return stem


def _case_study_output_path(output_path, case_study_suffix):
    output_path = Path(output_path)
    if not case_study_suffix:
        return output_path
    suffix = output_path.suffix
    stem = output_path.stem if suffix else output_path.name
    return output_path.with_name(
        f"{stem}_{case_study_suffix}{suffix}"
    )


def _cleanup_stale_case_outputs(
    case_suffixes,
    output_files,
    output_directories,
):
    case_suffixes = set(case_suffixes)
    for output_file in output_files:
        output_file = Path(output_file)
        if not output_file.parent.exists():
            continue
        pattern = f"{output_file.stem}*{output_file.suffix}"
        for existing_file in output_file.parent.glob(pattern):
            if not (
                existing_file.is_file()
                or existing_file.is_symlink()
            ):
                continue
            if existing_file.suffix != output_file.suffix:
                continue
            if existing_file.name == output_file.name:
                suffix = ""
            elif existing_file.stem.startswith(f"{output_file.stem}_"):
                suffix = existing_file.stem[len(output_file.stem) + 1:]
            else:
                continue
            if suffix not in case_suffixes:
                existing_file.unlink()

    for output_directory in output_directories:
        output_directory = Path(output_directory)
        if not output_directory.parent.exists():
            continue
        pattern = f"{output_directory.name}*"
        for existing_directory in output_directory.parent.glob(pattern):
            if not (
                existing_directory.is_dir()
                or existing_directory.is_symlink()
            ):
                continue
            if existing_directory.name == output_directory.name:
                suffix = ""
            elif existing_directory.name.startswith(
                f"{output_directory.name}_"
            ):
                suffix = existing_directory.name[
                    len(output_directory.name) + 1:
                ]
            else:
                continue
            if suffix not in case_suffixes:
                if existing_directory.is_symlink():
                    existing_directory.unlink()
                else:
                    shutil.rmtree(existing_directory)


def main(
    route_graph_file=None,
    existing_route_stops_file=EXISTING_ROUTE_STOPS_FILE,
    new_route_stops_file=NEW_ROUTE_STOPS_FILE,
    route_data_file=ROUTE_DATA_FILE,
    rolling_stock_data_file=ROLLING_STOCK_DATA_FILE,
    results_file=RESULTS_FILE,
    node_results_file=NODE_RESULTS_FILE,
    infrastructure_graph_file=INFRASTRUCTURE_GRAPH_FILE,
    route_csv_folder=ROUTE_DATA_FOLDER,
    route_map_folder=ROUTE_MAP_FOLDER,
    braking_time_file=BRAKING_TIME_FILE,
    route_errors_file=ROUTE_ERRORS_FILE,
    gtfs_schedule_file=GTFS_SCHEDULE_FILE,
    speed_profile_output_folder=SPEED_PROFILE_IMAGE_DIR,
    save_visualizations=True,
    maglev_route_stops_file=MAGLEV_ROUTE_STOPS_FILE,
):
    """Calculate shared route groups and write results per case study."""
    SAVED_ROUTE_VISUALIZATION_SIGNATURES.clear()
    route_graph_files = _resolve_case_study_route_graph_files(
        route_graph_file
    )
    station_stops_by_train = load_route_station_stops_files(
        existing_route_stops_file,
        new_route_stops_file,
        maglev_route_stops_file,
    )
    stop_durations_by_train = load_route_stop_durations(route_data_file)
    base_train_types_by_train = load_route_train_types(route_data_file)
    base_train_types_by_train.update(
        load_gtfs_route_train_types(gtfs_schedule_file)
    )
    route_endpoints_by_train = load_route_event_endpoints(
        new_route_stops_file
    )
    rolling_stock_data = load_rolling_stock_data(
        rolling_stock_data_file
    )
    with open(infrastructure_graph_file, "rb") as handle:
        infrastructure_graph = pickle.load(handle)
    calculation_cache = ROUTE_TRAVEL_TIME_CACHE
    case_suffixes = [
        _case_study_output_suffix(case_graph_file)
        for case_graph_file in route_graph_files
    ]
    all_route_speed_profiles = {}
    processed_speed_limit_profile_keys = set()
    if route_graph_file is None:
        _cleanup_stale_case_outputs(
            case_suffixes,
            (
                results_file,
                node_results_file,
                braking_time_file,
                route_errors_file,
            ),
            (
                route_csv_folder,
                route_map_folder,
                speed_profile_output_folder,
            ),
        )
        cleanup_stale_output_files(
            (
                (OUTPUT_RUNNING_TIME_DIR, "route_errors*.csv"),
                (
                    OUTPUT_RUNNING_TIME_DIR,
                    "running_time_between_nodes*.csv",
                ),
                (
                    OUTPUT_RUNNING_TIME_DIR,
                    "braking_times_by_node*.csv",
                ),
            )
        )

    for case_number, case_graph_file in enumerate(
        route_graph_files,
        start=1,
    ):
        case_suffix = _case_study_output_suffix(case_graph_file)
        case_label = case_suffix or "main"
        alternate_arnhem_platforms = (
            Path(case_graph_file).stem.casefold().endswith(
                "_arnhem_alternate"
            )
        )
        print(
            f"Processing case study {case_label} "
            f"({case_number}/{len(route_graph_files)}): {case_graph_file}"
        )
        with Path(case_graph_file).open("rb") as handle:
            route_graphs = pickle.load(handle)
        case_station_stops_by_train = {
            train_id: _route_input_for_train(
                station_stops_by_train,
                train_id,
                route_graph,
                (),
            )
            for train_id, route_graph in route_graphs.items()
        }
        case_stop_durations_by_train = {
            train_id: _route_input_for_train(
                stop_durations_by_train,
                train_id,
                route_graph,
                0,
            )
            for train_id, route_graph in route_graphs.items()
        }
        train_types_by_train = apply_train_number_rolling_stock_overrides(
            route_graphs,
            station_stops_by_train,
            base_train_types_by_train,
            route_endpoints_by_train,
        )
        case_results_file = _case_study_output_path(
            results_file,
            case_suffix,
        )
        case_node_results_file = _case_study_output_path(
            node_results_file,
            case_suffix,
        )
        case_braking_time_file = _case_study_output_path(
            braking_time_file,
            case_suffix,
        )
        case_route_errors_file = _case_study_output_path(
            route_errors_file,
            case_suffix,
        )
        case_route_csv_folder = _case_study_output_path(
            route_csv_folder,
            case_suffix,
        )
        case_route_map_folder = _case_study_output_path(
            route_map_folder,
            case_suffix,
        )
        case_speed_profile_output_folder = _case_study_output_path(
            speed_profile_output_folder,
            case_suffix,
        )
        cleanup_stale_output_files(
            (
                (output_file.parent, output_file.name)
                for output_file in (
                    case_results_file,
                    case_node_results_file,
                    case_braking_time_file,
                    case_route_errors_file,
                )
            )
        )
        for output_folder in (
            case_route_csv_folder,
            case_route_map_folder,
            case_speed_profile_output_folder,
        ):
            clear_generated_output_directory(output_folder)

        calculated_before = len(calculation_cache)
        cache_stats = {}
        route_data_by_train, group_examples, route_errors = (
            calculate_identical_route_data(
                route_graphs,
                case_station_stops_by_train,
                infrastructure_graph,
                train_types_by_train,
                rolling_stock_data,
                calculation_cache=calculation_cache,
                alternate_arnhem_platforms=alternate_arnhem_platforms,
                cache_stats=cache_stats,
            )
        )
        for train_id, (route_network, results) in route_data_by_train.items():
            train_type = str(
                train_types_by_train.get(train_id, "")
            ).strip().casefold()
            vehicle_category = (
                "maglev" if "maglev" in train_type else "conventional"
            )
            all_route_speed_profiles.setdefault(
                id(results),
                (
                    train_id,
                    vehicle_category,
                    route_network,
                    results,
                ),
            )
        new_visual_groups = {
            signature: example_train_id
            for signature, example_train_id in group_examples.items()
            if signature not in SAVED_ROUTE_VISUALIZATION_SIGNATURES
        }
        print(
            "Running-time cache: "
            f"{cache_stats['train_case_cache_hits']:,} reused by train "
            "number and Arnhem variant, "
            f"{cache_stats['route_signature_cache_hits']:,} reused by "
            "route signature, "
            f"{len(calculation_cache) - calculated_before:,} new calculation(s)."
        )

        write_route_calculation_errors(
            route_errors,
            case_route_errors_file,
        )
        if route_errors:
            print(
                f"Running-time calculation failed for {len(route_errors)} "
                f"route(s); details written to {case_route_errors_file}."
            )
        if not route_data_by_train:
            print(
                f"No running-time results generated for {case_label}; "
                "every route failed."
            )
            print(
                f"Applying infrastructure speed-limit changes for "
                f"{case_label}...",
                flush=True,
            )
            add_speed_limit_change_nodes(
                infrastructure_graph,
                {},
                route_graphs=route_graphs,
                train_types_by_train=train_types_by_train,
                processed_profile_keys=processed_speed_limit_profile_keys,
            )
            with Path(infrastructure_graph_file).open("wb") as handle:
                pickle.dump(
                    infrastructure_graph,
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            with Path(case_graph_file).open("wb") as handle:
                pickle.dump(
                    route_graphs,
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            print(
                f"Finished applying infrastructure speed-limit changes for "
                f"{case_label}.",
                flush=True,
            )
            continue

        print(
            f"Applying calculated speed-limit changes to the shared "
            f"infrastructure and {case_label} route graphs...",
            flush=True,
        )
        nodes_added = add_speed_limit_change_nodes(
            infrastructure_graph,
            route_data_by_train,
            route_graphs=route_graphs,
            train_types_by_train=train_types_by_train,
            processed_profile_keys=processed_speed_limit_profile_keys,
        )
        with Path(infrastructure_graph_file).open("wb") as handle:
            pickle.dump(
                infrastructure_graph,
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        with Path(case_graph_file).open("wb") as handle:
            pickle.dump(
                route_graphs,
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(
            f"Added or tagged {nodes_added:,} speed-limit-change node(s) "
            f"in the infrastructure and {case_label} route graphs.",
            flush=True,
        )

        result_rows = []
        node_result_rows = []
        for train_id in route_data_by_train:
            route_network, results = route_data_by_train[train_id]
            station_stops_for_route = case_station_stops_by_train[train_id]
            times, positions, velocities = results[:3]
            route_edge_events = results[14]
            stop_duration = case_stop_durations_by_train[train_id]
            total_dwell_time = max(
                stop_duration * (len(station_stops_for_route) - 2),
                0,
            )
            total_time = times[-1] + total_dwell_time
            total_distance = positions[-1]
            average_speed = total_distance / total_time * 3.6
            max_speed = max(velocities, default=0) * 3.6
            result_rows.append([
                train_id,
                total_time,
                total_distance,
                average_speed,
                max_speed,
            ])
            for edge in route_edge_events:
                start_distance = edge["start_distance"]
                end_distance = edge["end_distance"]
                node_result_rows.append([
                    train_id,
                    edge["edge_id"],
                    edge["origin"],
                    edge["destination"],
                    end_distance - start_distance,
                    float(np.interp(end_distance, positions, times))
                    - float(np.interp(start_distance, positions, times)),
                    _maximum_speed_between_distances(
                        start_distance,
                        end_distance,
                        positions,
                        velocities,
                    ),
                ])
            print(
                f"Train {train_id}: {total_time / 60:.2f} minutes, "
                f"{total_distance / 1000:.2f} km, "
                f"{average_speed:.2f} km/h, "
                f"max {max_speed:.2f} km/h"
            )

        print("Writing per-route node timing files...")
        write_route_node_parquets(
            route_data_by_train,
            case_station_stops_by_train,
            case_route_csv_folder,
        )
        print("Calculating and writing braking times...")
        write_braking_time_parquet(
            route_data_by_train,
            train_types_by_train,
            rolling_stock_data,
            case_braking_time_file,
        )
        if save_visualizations and new_visual_groups:
            print("Saving route speed-profile graphs...")
            save_speed_profile_graphs(
                route_data_by_train,
                new_visual_groups,
                case_speed_profile_output_folder,
            )
            map_folder = Path(case_route_map_folder)
            clear_route_speed_map_folder(map_folder)
            print("Writing route speed maps...")
            for group_number, example_train_id in enumerate(
                new_visual_groups.values(),
                start=1,
            ):
                route_network, results = route_data_by_train[example_train_id]
                write_first_train_speed_map(
                    route_network,
                    results[1],
                    results[2],
                    example_train_id,
                    map_folder
                    / f"route_group_{group_number}_train_{example_train_id}.html",
                )
            print("Writing maglev speed and curvature maps...")
            write_maglev_speed_limit_map(
                route_data_by_train,
                new_visual_groups,
                map_folder / "maglev_speed_limits.html",
                train_types_by_train,
            )
            write_curvature_radius_map(
                route_data_by_train,
                new_visual_groups,
                map_folder / CURVATURE_RADIUS_MAP_FILE.name,
                train_types_by_train,
            )

        print("Writing running-time tables...")
        case_results_file = ensure_parent_directory(case_results_file)
        with case_results_file.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "Train ID",
                "Travel Time (s)",
                "Distance (m)",
                "Average Speed (km/h)",
                "Max Speed (km/h)",
            ])
            writer.writerows(result_rows)

        ensure_parent_directory(case_node_results_file)
        pd.DataFrame(
            node_result_rows,
            columns=[
                "Train ID",
                "Edge ID",
                "Origin Node",
                "Destination Node",
                "Distance (m)",
                "Minimum Running Time (s)",
                "Maximum Speed (km/h)",
            ],
        ).to_parquet(case_node_results_file, index=False)

    print(
        "Assigning conventional and maglev speed limits to infrastructure "
        "edges...",
        flush=True,
    )
    _assign_graph_edge_speed_limits(
        infrastructure_graph,
        list(all_route_speed_profiles.values()),
    )
    print(
        "Finished assigning speed limits to infrastructure edges.",
        flush=True,
    )
    for case_number, case_graph_file in enumerate(
        route_graph_files,
        start=1,
    ):
        print(
            f"Propagating speed-limit graph updates to case "
            f"{case_number}/{len(route_graph_files)}: {case_graph_file}",
            flush=True,
        )
        with Path(case_graph_file).open("rb") as handle:
            route_graphs = pickle.load(handle)
        _propagate_speed_limit_change_nodes(
            infrastructure_graph,
            route_graphs,
        )
        _copy_edge_speed_limits_to_route_graphs(
            infrastructure_graph,
            route_graphs,
        )
        with Path(case_graph_file).open("wb") as handle:
            pickle.dump(
                route_graphs,
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(
            f"Finished saving speed-limit graph updates for "
            f"case {case_number}/{len(route_graph_files)}.",
            flush=True,
        )
    with Path(infrastructure_graph_file).open("wb") as handle:
        pickle.dump(
            infrastructure_graph,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(
        f"Finished saving speed-limit updates to {infrastructure_graph_file}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
