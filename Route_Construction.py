"""Construct shortest feasible train routes from timetable station stops."""

from __future__ import annotations

import csv
import copy
import heapq
import math
import pickle
import argparse
from datetime import time
from pathlib import Path

import folium
import networkx as nx
from shapely.geometry import Point

from project_paths import (
    INTERNAL_NETWORK_DIR,
    INTERNAL_ROUTES_DIR,
    MAPS_DIR,
    OUTPUT_SCHEDULE_EXPORT_DIR,
)

TIME_WINDOW_START = None
TIME_WINDOW_END = None
TIME_WINDOW_DWELL_OVERLAP = True
DEFAULT_TIMETABLE = OUTPUT_SCHEDULE_EXPORT_DIR / "ns_station_schedule_2026-11-27_routes.csv"
DEFAULT_PLATFORM_ASSIGNMENT_MAP = MAPS_DIR / "platform_assignment_map.html"


def load_timetable_routes(csv_file):
    """Load station and platform stops from the NS schedule route-block CSV."""
    with Path(csv_file).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route file {csv_file!r} is empty")

    routes = []
    train_ids = set()
    for time_column, header in enumerate(rows[0]):
        if (
            header.strip().casefold() == "time"
            and time_column >= 2
            and time_column + 1 < len(rows[0])
            and rows[0][time_column + 1].strip().casefold() == "platform"
        ):
            event_column = time_column - 2
            station_column = time_column - 1
            train_id = rows[0][station_column].strip()
            if not train_id:
                continue
            if train_id in train_ids:
                raise ValueError(
                    f"Train ID {train_id!r} appears more than once in "
                    f"{csv_file!r}"
                )
            train_ids.add(train_id)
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
                time = row[time_column].strip() if time_column < len(row) else ""
                platform = (
                    row[time_column + 1].strip()
                    if time_column + 1 < len(row)
                    else ""
                )
                if not any((event, station, time, platform)):
                    continue
                if not event or not station:
                    raise ValueError(
                        f"Incomplete event for train {train_id!r} in "
                        f"{csv_file!r}"
                    )
                event_type = event.casefold()
                if event_type.startswith("arriv"):
                    time_field = "arrival_time"
                elif event_type.startswith("depart"):
                    time_field = "departure_time"
                else:
                    raise ValueError(
                        f"Unknown event {event!r} for train {train_id!r} "
                        f"in {csv_file!r}"
                    )
                if stops and stops[-1]["station"] == station:
                    existing_platform = stops[-1]["platform"]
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
                        stops[-1]["platform"] = platform
                    if time:
                        stops[-1][time_field] = time
                    continue
                stop = {
                    "station": station,
                    "platform": platform or None,
                    "arrival_time": None,
                    "departure_time": None,
                }
                if time:
                    stop[time_field] = time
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


def _edge_length(first, second, attributes):
    geometry = attributes.get("geometry")
    if not geometry:
        geometry = [first, second]
    total = 0.0
    for start, end in zip(geometry, geometry[1:]):
        latitude = math.radians((start[1] + end[1]) / 2)
        total += math.hypot(
            (end[0] - start[0]) * 111320 * math.cos(latitude),
            (end[1] - start[1]) * 110540,
        )
    return total


def _edge_direction_from_node(attributes, node):
    """Return direction to the geometry point immediately beside ``node``."""
    coordinates = list(attributes.get("geometry", []))
    if len(coordinates) < 2:
        return None
    node_point = Point(node)
    if node_point.distance(Point(coordinates[0])) <= node_point.distance(
        Point(coordinates[-1])
    ):
        adjacent_point = coordinates[1]
    else:
        adjacent_point = coordinates[-2]
    vector = (
        adjacent_point[0] - node[0],
        adjacent_point[1] - node[1],
    )
    length = math.hypot(*vector)
    if length == 0:
        return None
    return vector[0] / length, vector[1] / length


def _angle_between_vectors(center, first, second):
    """Return the angle in radians between two links sharing center."""
    first_vector = (first[0] - center[0], first[1] - center[1])
    second_vector = (second[0] - center[0], second[1] - center[1])
    first_length = math.hypot(*first_vector)
    second_length = math.hypot(*second_vector)
    if first_length == 0 or second_length == 0:
        return math.pi
    cosine = (
        first_vector[0] * second_vector[0]
        + first_vector[1] * second_vector[1]
    ) / (first_length * second_length)
    return math.acos(max(-1.0, min(1.0, cosine)))


def _junction_angle(incoming_attributes, current, outgoing_attributes):
    """Return the angle between outward edge directions at a junction."""
    incoming = _edge_direction_from_node(incoming_attributes, current)
    outgoing = _edge_direction_from_node(outgoing_attributes, current)
    if incoming is None or outgoing is None:
        return 0.0
    return math.degrees(
        _angle_between_vectors((0, 0), incoming, outgoing)
    )


def _station_name(value):
    if value in (None, "", "None"):
        return None
    return str(value).strip().casefold()


def _time_seconds(value, description):
    if isinstance(value, time):
        parsed = value
    elif isinstance(value, str):
        value = value.strip()
        parts = value.split(":")
        if (
            len(parts) in {2, 3}
            and len(parts[0]) == 1
            and parts[0].isdigit()
        ):
            value = f"0{value}"
        try:
            parsed = time.fromisoformat(value)
        except ValueError as error:
            raise ValueError(
                f"Invalid {description} {value!r}; use HH:MM or HH:MM:SS"
            ) from error
    else:
        raise ValueError(
            f"Invalid {description} {value!r}; use HH:MM or HH:MM:SS"
        )
    if parsed.tzinfo is not None:
        raise ValueError(f"{description.capitalize()} must not include a timezone")
    return (
        parsed.hour * 3600
        + parsed.minute * 60
        + parsed.second
        + parsed.microsecond / 1_000_000
    )


def _time_is_in_window(value, window_start, window_end):
    if window_start <= window_end:
        return window_start <= value <= window_end
    return value >= window_start or value <= window_end


def _time_range_overlaps_window(
    start,
    end,
    window_start,
    window_end,
):
    day_seconds = 24 * 60 * 60
    if end < start:
        end += day_seconds
    if window_end < window_start:
        window_end += day_seconds
    return any(
        max(start + event_shift, window_start + window_shift)
        <= min(end + event_shift, window_end + window_shift)
        for event_shift in (-day_seconds, 0, day_seconds)
        for window_shift in (-day_seconds, 0, day_seconds)
    )


def _stop_overlaps_time_window(
    stop,
    window_start,
    window_end,
    dwell_overlap,
):
    pass_through_start = stop.get("pass_through_earliest_time")
    pass_through_end = stop.get("pass_through_latest_time")
    if pass_through_start is not None or pass_through_end is not None:
        start = (
            _time_seconds(pass_through_start, "pass-through earliest time")
            if pass_through_start is not None
            else _time_seconds(pass_through_end, "pass-through latest time")
        )
        end = (
            _time_seconds(pass_through_end, "pass-through latest time")
            if pass_through_end is not None
            else start
        )
        if _time_range_overlaps_window(
            start,
            end,
            window_start,
            window_end,
        ):
            return True

    arrival = stop.get("arrival_time")
    departure = stop.get("departure_time")
    arrival_seconds = (
        _time_seconds(arrival, "arrival time") if arrival else None
    )
    departure_seconds = (
        _time_seconds(departure, "departure time") if departure else None
    )
    has_time_window = False
    for event_type in ("arrival", "departure"):
        earliest = stop.get(f"{event_type}_earliest_time")
        latest = stop.get(f"{event_type}_latest_time")
        if earliest is None and latest is None:
            continue
        has_time_window = True
        earliest_seconds = (
            _time_seconds(earliest, f"earliest {event_type} time")
            if earliest is not None
            else _time_seconds(latest, f"latest {event_type} time")
        )
        latest_seconds = (
            _time_seconds(latest, f"latest {event_type} time")
            if latest is not None
            else earliest_seconds
        )
        if _time_range_overlaps_window(
            earliest_seconds,
            latest_seconds,
            window_start,
            window_end,
        ):
            return True
    if has_time_window:
        return False
    if arrival_seconds is None or departure_seconds is None or not dwell_overlap:
        return any(
            _time_is_in_window(event_time, window_start, window_end)
            for event_time in (arrival_seconds, departure_seconds)
            if event_time is not None
        )

    day_seconds = 24 * 60 * 60
    stop_end = departure_seconds
    if stop_end < arrival_seconds:
        stop_end += day_seconds
    window_end_unwrapped = window_end
    if window_end_unwrapped < window_start:
        window_end_unwrapped += day_seconds
    return any(
        max(arrival_seconds, window_start + offset)
        <= min(stop_end, window_end_unwrapped + offset)
        for offset in (-day_seconds, 0, day_seconds)
    )


def filter_routes_by_time_window(
    routes,
    network_graph,
    start_time,
    end_time,
    dwell_overlap=TIME_WINDOW_DWELL_OVERLAP,
    station_names=None,
):
    """Keep complete routes stopping at the selected stations in the window."""
    window_start = _time_seconds(start_time, "window start")
    window_end = _time_seconds(end_time, "window end")
    if station_names is None:
        case_study_stations = {
            station
            for _, attributes in network_graph.nodes(data=True)
            if (station := _station_name(attributes.get("station")))
        }
        case_study_stations.update(
            station
            for _, _, attributes in network_graph.edges(data=True)
            if (station := _station_name(attributes.get("station")))
        )
    else:
        case_study_stations = {
            station
            for name in station_names
            if (station := _station_name(name))
        }
    if not case_study_stations:
        raise ValueError(
            "No station names are available for time-window filtering"
        )

    filtered_routes = []
    for route in routes:
        matches_window = False
        for stop in route["station_stops"]:
            station = _station_name(stop.get("station"))
            if station not in case_study_stations:
                continue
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
                    f"Train {route['train_id']!r} has no scheduled time for "
                    f"case-study station {stop.get('station')!r}"
                )
            if _stop_overlaps_time_window(
                stop,
                window_start,
                window_end,
                dwell_overlap,
            ):
                matches_window = True
                break
        if matches_window:
            filtered_routes.append(route)
    return filtered_routes


def _apply_configured_time_window(
    routes,
    network_graph_file,
    start_time,
    end_time,
):
    if start_time is None and end_time is None:
        return routes
    if start_time is None or end_time is None:
        raise ValueError(
            "Both time-window start and end must be specified"
        )
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)
    filtered_routes = filter_routes_by_time_window(
        routes,
        network_graph,
        start_time,
        end_time,
    )
    print(
        f"Kept {len(filtered_routes):,} of {len(routes):,} trains with a "
        f"case-study stop between {start_time} and {end_time}."
    )
    return filtered_routes


def _edge_station(network_graph, first, second, attributes):
    station = _station_name(attributes.get("station"))
    if station:
        return station
    first_station = _station_name(network_graph.nodes[first].get("station"))
    second_station = _station_name(network_graph.nodes[second].get("station"))
    if first_station and first_station == second_station:
        return first_station
    return None


def _edge_platform_values(network_graph, first, second, attributes, station):
    values = {
        str(attributes[key]).strip().casefold()
        for key in ("platform", "platform_id", "platform_number")
        if attributes.get(key) not in (None, "")
    }
    for node in (first, second):
        if _station_name(network_graph.nodes[node].get("station")) != station:
            continue
        values.update(
            str(network_graph.nodes[node][key]).strip().casefold()
            for key in ("platform", "platform_id", "platform_number")
            if network_graph.nodes[node].get(key) not in (None, "")
        )
    return values


def _edge_chosen_platform(network_graph, first, second, attributes, station):
    for key in ("platform_number", "platform", "platform_id"):
        value = attributes.get(key)
        if value not in (None, ""):
            return str(value).strip()

    endpoint_values = {}
    for node in (first, second):
        if _station_name(network_graph.nodes[node].get("station")) != station:
            continue
        for key in ("platform_number", "platform", "platform_id"):
            value = network_graph.nodes[node].get(key)
            if value not in (None, ""):
                label = str(value).strip()
                endpoint_values.setdefault(label.casefold(), label)
    if len(endpoint_values) == 1:
        return next(iter(endpoint_values.values()))
    return None


def write_platform_assignment_map(
    network_graph,
    output_file=DEFAULT_PLATFORM_ASSIGNMENT_MAP,
):
    """Write a map of platform-tagged and untagged network edges."""
    features = []
    node_features = []
    coordinates = []
    for first, second, edge_key, attributes in network_graph.edges(
        keys=True, data=True
    ):
        geometry = attributes.get("geometry") or [first, second]
        if hasattr(geometry, "coords"):
            geometry = list(geometry.coords)
        try:
            edge_coordinates = [
                [float(coordinate[0]), float(coordinate[1])]
                for coordinate in geometry
            ]
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError(
                f"Edge {attributes.get('edge_id', edge_key)!r} has invalid "
                "geometry for the platform-assignment map"
            ) from error
        if len(edge_coordinates) < 2:
            raise ValueError(
                f"Edge {attributes.get('edge_id', edge_key)!r} has fewer "
                "than two geometry points"
            )

        station = _edge_station(network_graph, first, second, attributes)
        platform_values = sorted(
            _edge_platform_values(
                network_graph,
                first,
                second,
                attributes,
                station,
            )
        )
        chosen_platform = _edge_chosen_platform(
            network_graph,
            first,
            second,
            attributes,
            station,
        )
        properties = {
            "edge_id": str(attributes.get("edge_id", edge_key)),
            "station": attributes.get("station") or "None",
            "chosen_platform": chosen_platform or "None",
            "platform_assignment": ", ".join(platform_values) or "None",
            "platform_number": str(attributes.get("platform_number") or ""),
            "platform": str(attributes.get("platform") or ""),
            "platform_id": str(attributes.get("platform_id") or ""),
            "from_node_id": str(
                network_graph.nodes[first].get("node_id", "")
            ),
            "to_node_id": str(
                network_graph.nodes[second].get("node_id", "")
            ),
            "has_platform_assignment": bool(platform_values),
        }
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": edge_coordinates,
            },
            "properties": properties,
        })
        coordinates.extend(edge_coordinates)

    for node, attributes in network_graph.nodes(data=True):
        try:
            node_coordinates = [float(node[0]), float(node[1])]
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError(
                f"Node {attributes.get('node_id', node)!r} has invalid "
                "coordinates for the platform-assignment map"
            ) from error

        retained_for = attributes.get("retained_for")
        if isinstance(retained_for, str):
            retention_reasons = [
                reason.strip()
                for reason in retained_for.split(",")
                if reason.strip()
            ]
        elif isinstance(retained_for, (list, tuple, set)):
            retention_reasons = [
                str(reason).strip()
                for reason in retained_for
                if str(reason).strip()
            ]
            if isinstance(retained_for, set):
                retention_reasons.sort()
        else:
            retention_reasons = (
                [str(retained_for).strip()]
                if retained_for is not None and str(retained_for).strip()
                else []
            )

        node_features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": node_coordinates,
            },
            "properties": {
                "node_id": str(attributes.get("node_id", "")),
                "station": attributes.get("station") or "None",
                "retained_for": (
                    ", ".join(dict.fromkeys(retention_reasons))
                    or "No retention reason recorded"
                ),
            },
        })
        coordinates.append(node_coordinates)

    if not features:
        raise ValueError("Cannot create a platform map for an empty graph")

    longitudes = [coordinate[0] for coordinate in coordinates]
    latitudes = [coordinate[1] for coordinate in coordinates]
    network_map = folium.Map(
        location=[
            (min(latitudes) + max(latitudes)) / 2,
            (min(longitudes) + max(longitudes)) / 2,
        ],
        zoom_start=8,
        tiles="OpenStreetMap",
    )
    folium.GeoJson(
        {
            "type": "FeatureCollection",
            "features": features,
        },
        name="Platform assignments",
        style_function=lambda feature: {
            "color": (
                "#ff0000"
                if feature["properties"]["has_platform_assignment"]
                else "#000000"
            ),
            "weight": 4,
            "opacity": 0.9,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "edge_id",
                "station",
                "chosen_platform",
                "platform_assignment",
                "platform_number",
                "platform",
                "platform_id",
                "from_node_id",
                "to_node_id",
            ],
            aliases=[
                "Edge ID",
                "Station",
                "Chosen platform",
                "Assigned platform value(s)",
                "Platform number",
                "Platform",
                "Platform ID",
                "From node ID",
                "To node ID",
            ],
            sticky=True,
        ),
    ).add_to(network_map)
    if node_features:
        folium.GeoJson(
            {
                "type": "FeatureCollection",
                "features": node_features,
            },
            name="Nodes",
            marker=folium.CircleMarker(
                radius=5,
                color="#00897b",
                weight=1,
                fill=True,
                fill_color="#00897b",
                fill_opacity=0.95,
            ),
            tooltip=folium.GeoJsonTooltip(
                fields=["node_id", "station", "retained_for"],
                aliases=["Node ID", "Station", "Retention reason"],
                sticky=True,
            ),
        ).add_to(network_map)
    folium.LayerControl().add_to(network_map)
    network_map.get_root().html.add_child(folium.Element(
        """
        <div style="position:fixed;bottom:30px;left:30px;z-index:9999;
                    background:white;padding:8px;border:1px solid #777">
          <div><span style="color:#ff0000">&#9632;</span>
               Platform assigned</div>
          <div><span style="color:#000000">&#9632;</span>
               No platform assignment</div>
          <div><span style="color:#00897b">&#9679;</span>
               Network node</div>
        </div>
        """
    ))
    network_map.fit_bounds([
        [min(latitudes), min(longitudes)],
        [max(latitudes), max(longitudes)],
    ])
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    network_map.save(output_file)
    return output_file


def _edge_matches_platform(
    network_graph, first, second, attributes, station, platform
):
    if not platform:
        return True
    return str(platform).strip().casefold() in _edge_platform_values(
        network_graph, first, second, attributes, station
    )


def _shortest_route_for_stops(
    network_graph,
    station_stops,
    minimum_junction_angle=90.0,
    train_id="<unknown>",
):
    """Find the shortest path through the assigned platform at each stop."""
    stations = [_station_name(stop["station"]) for stop in station_stops]
    if len(stations) < 2:
        raise ValueError(f"Train {train_id!r} needs at least two stations")

    platform_edges = []
    for stop in station_stops:
        station = _station_name(stop["station"])
        candidates = []
        for first, second, key, attributes in network_graph.edges(
            keys=True, data=True
        ):
            if _edge_station(network_graph, first, second, attributes) != station:
                continue
            if _edge_matches_platform(
                network_graph,
                first,
                second,
                attributes,
                station,
                stop.get("platform"),
            ):
                candidates.append((first, second, key, attributes))
        if not candidates:
            platform = stop.get("platform")
            if platform:
                raise ValueError(
                    f"Train {train_id!r} requests platform {platform!r} at "
                    f"{stop['station']!r}, but the network graph has no "
                    "matching platform track"
                )
            raise ValueError(
                f"Train {train_id!r} stops at {stop['station']!r}, but the "
                "network graph has no station track"
            )
        platform_edges.append(candidates)

    if not 0.0 <= minimum_junction_angle < 180.0:
        raise ValueError("minimum_junction_angle must be between 0 and 180")

    queue = []
    best = {}
    previous_states = {}
    initial_edges = {}
    counter = 0

    def reconstruct_route(state, distance):
        state_path = [state]
        while state_path[-1] in previous_states:
            state_path.append(previous_states[state_path[-1]][0])
        state_path.reverse()
        route_nodes = [state_path[0][0], state_path[0][1]]
        edge_ids = [initial_edges[state_path[0]]]
        for route_state in state_path[1:]:
            route_nodes.append(route_state[1])
            edge_ids.append(previous_states[route_state][1])
        nodes = [
            {
                "node_id": network_graph.nodes[node].get("node_id"),
                "station": network_graph.nodes[node].get("station"),
            }
            for node in route_nodes
        ]
        return {
            "nodes": nodes,
            "node_ids": [item["node_id"] for item in nodes],
            "edge_ids": edge_ids,
            "length_meters": distance,
            "station_stops": copy.deepcopy(station_stops),
        }

    for first, second, key, attributes in platform_edges[0]:
        edge_id = attributes.get("edge_id")
        if edge_id is None:
            raise ValueError(
                f"Network edge {(first, second, key)!r} has no edge_id"
            )
        edge_length = _edge_length(first, second, attributes)
        for start, next_node in ((first, second), (second, first)):
            state = (start, next_node, key, 1)
            best[state] = edge_length
            initial_edges[state] = edge_id
            heapq.heappush(queue, (edge_length, counter, state))
            counter += 1

    while queue:
        distance, _, state = heapq.heappop(queue)
        if distance != best.get(state):
            continue
        previous, current, incoming_key, next_stop = state
        if next_stop == len(station_stops):
            return reconstruct_route(state, distance)

        for next_node in network_graph.neighbors(current):
            if next_node == previous:
                continue
            for key, attributes in network_graph[current][next_node].items():
                if network_graph.degree(current) > 2:
                    incoming_attributes = network_graph[previous][current][
                        incoming_key
                    ]
                    if _junction_angle(
                        incoming_attributes, current, attributes
                    ) <= minimum_junction_angle:
                        continue

                edge_station = _edge_station(
                    network_graph, current, next_node, attributes
                )
                new_stop_index = next_stop
                if edge_station == stations[next_stop]:
                    if _edge_matches_platform(
                        network_graph,
                        current,
                        next_node,
                        attributes,
                        edge_station,
                        station_stops[next_stop].get("platform"),
                    ):
                        new_stop_index += 1
                elif edge_station in stations[next_stop + 1:]:
                    if edge_station not in stations[:next_stop]:
                        future_stop = next(
                            stop
                            for stop in station_stops[next_stop + 1:]
                            if _station_name(stop["station"]) == edge_station
                        )
                        if _edge_matches_platform(
                            network_graph,
                            current,
                            next_node,
                            attributes,
                            edge_station,
                            future_stop.get("platform"),
                        ):
                            continue

                edge_id = attributes.get("edge_id")
                if edge_id is None:
                    raise ValueError(
                        f"Network edge {(current, next_node, key)!r} has "
                        "no edge_id"
                    )
                new_distance = distance + _edge_length(
                    current, next_node, attributes
                )
                new_state = (current, next_node, key, new_stop_index)
                if new_distance < best.get(new_state, math.inf):
                    best[new_state] = new_distance
                    previous_states[new_state] = (state, edge_id)
                    heapq.heappush(
                        queue, (new_distance, counter, new_state)
                    )
                    counter += 1

    raise ValueError(
        f"No feasible route for train {train_id!r} follows its station "
        f"and platform sequence: {station_stops!r}"
    )


def assign_routes(
    routes,
    network_graph_file=INTERNAL_NETWORK_DIR / "case_study_network.gpickle",
    minimum_junction_angle=90.0,
):
    """Assign the shortest feasible path for each timetable route."""
    if not 0.0 <= minimum_junction_angle < 180.0:
        raise ValueError("minimum_junction_angle must be between 0 and 180")
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)

    assignments = []
    for route in routes:
        assignment = _shortest_route_for_stops(
            network_graph,
            route["station_stops"],
            minimum_junction_angle,
            route["train_id"],
        )
        assignments.append({**route, **assignment})
    return assignments


def build_route_graphs(assignments, network_graph_file):
    """Build directed, attribute-preserving graph for each assigned route."""
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)

    route_graphs = {}
    for assignment in assignments:
        train_id = assignment["train_id"]
        route_graph = nx.MultiDiGraph()
        route_graph.graph.update(copy.deepcopy(network_graph.graph))
        route_graph.graph.update({
            "train_id": train_id,
            "station_stops": copy.deepcopy(
                assignment.get("station_stops", ())
            ),
            "pass_through_stops": copy.deepcopy(
                assignment.get("pass_through_stops", ())
            ),
            "assigned_edges": list(assignment["edge_ids"]),
            "route_node_ids": list(assignment["node_ids"]),
            "length_meters": assignment.get("length_meters"),
        })

        nodes_by_id = {
            attributes["node_id"]: node
            for node, attributes in network_graph.nodes(data=True)
            if attributes.get("node_id") is not None
        }
        route_node_ids = list(assignment["node_ids"])
        for node_id in route_node_ids:
            node = nodes_by_id.get(node_id)
            if node is None:
                raise ValueError(
                    f"Route for train {train_id!r} references unknown "
                    f"node ID {node_id!r}"
                )
            route_graph.add_node(
                node,
                **copy.deepcopy(network_graph.nodes[node]),
            )

        for start_id, end_id, edge_id in zip(
            route_node_ids,
            route_node_ids[1:],
            assignment["edge_ids"],
        ):
            start = nodes_by_id[start_id]
            end = nodes_by_id[end_id]
            candidates = [
                (first, second, key, attributes)
                for first, second, key, attributes in network_graph.edges(
                    keys=True, data=True
                )
                if str(attributes.get("edge_id")) == str(edge_id)
                and {first, second} == {start, end}
            ]
            if not candidates:
                raise ValueError(
                    f"Route for train {train_id!r} cannot orient edge "
                    f"{edge_id!r} between node IDs {start_id!r} and "
                    f"{end_id!r}"
                )
            _first, _second, key, attributes = candidates[0]
            route_graph.add_edge(
                start,
                end,
                key=key,
                **copy.deepcopy(attributes),
            )
        route_graphs[train_id] = route_graph
    return route_graphs


def build_station_graph(route_graphs, station_stops_by_train=None):
    """Build a directed multigraph of station connections and train stops."""
    station_graph = nx.MultiDiGraph()
    station_graph.graph.update({
        "source_route_count": len(route_graphs),
        "station_graph": True,
    })
    connection_edges = {}
    station_stops_by_train = station_stops_by_train or {}
    stopping_trains_by_station = {}
    for train_id, stops in station_stops_by_train.items():
        for station in stops:
            station_key = str(station).strip().casefold()
            stopping_trains_by_station.setdefault(station_key, set()).add(
                train_id
            )

    for train_id, route_graph in route_graphs.items():
        node_by_id = {
            attributes["node_id"]: node
            for node, attributes in route_graph.nodes(data=True)
            if attributes.get("node_id") is not None
        }
        route_node_ids = route_graph.graph.get("route_node_ids", ())
        route_nodes = [node_by_id[node_id] for node_id in route_node_ids]
        assigned_edges = route_graph.graph.get("assigned_edges", ())
        station_events = []
        for node_id, node in zip(route_node_ids, route_nodes):
            station = route_graph.nodes[node].get("station")
            if station in (None, "None"):
                continue
            if station_events and station_events[-1][0] == station:
                continue
            station_events.append((station, node_id))
            station_graph.add_node(
                station,
                stopping_train_ids=sorted(
                    stopping_trains_by_station.get(
                        str(station).strip().casefold(),
                        set(),
                    ),
                    key=str,
                ),
            )

        for (origin, origin_id), (destination, destination_id) in zip(
            station_events, station_events[1:]
        ):
            if origin == destination:
                continue
            origin_index = route_node_ids.index(origin_id)
            destination_index = route_node_ids.index(destination_id)
            edge_ids = list(assigned_edges[origin_index:destination_index])
            connection_key = (origin, destination, tuple(edge_ids))
            edge_key = connection_edges.get(connection_key)
            if edge_key is None:
                edge_key = station_graph.add_edge(
                    origin,
                    destination,
                    train_id=train_id,
                    train_ids=[train_id],
                    route_node_ids=(origin_id, destination_id),
                    edge_ids=edge_ids,
                )
                connection_edges[connection_key] = edge_key
            else:
                station_graph[origin][destination][edge_key]["train_ids"].append(
                    train_id
                )

    return station_graph


def _ordered_route_nodes_and_edges(route_graph):
    """Return the traversed infrastructure nodes and edge IDs in order."""
    node_by_id = {
        attributes["node_id"]: node
        for node, attributes in route_graph.nodes(data=True)
        if attributes.get("node_id") is not None
    }
    route_node_ids = route_graph.graph.get("route_node_ids", ())
    route_nodes = [node_by_id[node_id] for node_id in route_node_ids]
    assigned_edges = route_graph.graph.get("assigned_edges", ())
    ordered_nodes = []
    ordered_edge_ids = []

    for edge_index, edge_id in enumerate(assigned_edges):
        if edge_index + 1 >= len(route_nodes):
            break
        start = route_nodes[edge_index]
        end = route_nodes[edge_index + 1]
        matching_edges = [
            (first, second, key)
            for first, second, key, attributes in route_graph.edges(
                keys=True, data=True
            )
            if str(attributes.get("edge_id")) == str(edge_id)
        ]
        if not matching_edges:
            continue
        if not any(
            {first, second} == {start, end}
            for first, second, _key in matching_edges
        ):
            continue
        if not ordered_nodes:
            ordered_nodes.append(start)
        elif ordered_nodes[-1] != start:
            ordered_nodes.append(start)
        ordered_nodes.append(end)
        ordered_edge_ids.append(edge_id)

    return ordered_nodes, ordered_edge_ids


def build_station_junction_graph(route_graphs, infrastructure_graph, station_stops_by_train=None,):
    """Build a multigraph of stations and traversed infrastructure junctions."""
    junction_graph = nx.MultiDiGraph()
    junction_graph.graph.update({
        "source_route_count": len(route_graphs),
        "station_junction_graph": True,
    })
    station_stops_by_train = station_stops_by_train or {}
    stopping_trains_by_station = {}
    for train_id, stops in station_stops_by_train.items():
        for station in stops:
            station_key = str(station).strip().casefold()
            stopping_trains_by_station.setdefault(station_key, set()).add(
                train_id
            )
    connection_edges = {}

    for node, attributes in infrastructure_graph.nodes(data=True):
        station = attributes.get("station")
        if station not in (None, "None"):
            station_graph_node = station
            junction_graph.add_node(
                station_graph_node,
                stopping_train_ids=sorted(
                    stopping_trains_by_station.get(
                        str(station).strip().casefold(),
                        set(),
                    ),
                    key=str,
                ),
            )
        elif infrastructure_graph.degree(node) > 2:
            junction_graph.add_node(node, passing_train_ids=[])

    for train_id, route_graph in route_graphs.items():
        ordered_nodes, ordered_edge_ids = _ordered_route_nodes_and_edges(
            route_graph
        )
        significant_events = []
        for node in ordered_nodes:
            station = route_graph.nodes[node].get("station")
            if station not in (None, "None"):
                event = station
                node_attributes = {
                    "stopping_train_ids": sorted(
                        stopping_trains_by_station.get(
                            str(station).strip().casefold(),
                            set(),
                        ),
                        key=str,
                    )
                }
            elif infrastructure_graph.degree(node) > 2:
                event = node
                node_attributes = {"passing_train_ids": []}
            else:
                continue

            if significant_events and significant_events[-1][0] == event:
                continue
            significant_events.append((
                event,
                route_graph.nodes[node]["node_id"],
            ))
            if event not in junction_graph:
                junction_graph.add_node(event, **node_attributes)
            elif "passing_train_ids" in node_attributes:
                junction_graph.nodes[event].setdefault(
                    "passing_train_ids", []
                )
            if "passing_train_ids" in node_attributes:
                passing_train_ids = junction_graph.nodes[event][
                    "passing_train_ids"
                ]
                if train_id not in passing_train_ids:
                    passing_train_ids.append(train_id)

        for (origin, origin_id), (destination, destination_id) in zip(
            significant_events, significant_events[1:]
        ):
            if origin == destination:
                continue
            ordered_ids = [
                route_graph.nodes[node]["node_id"]
                for node in ordered_nodes
            ]
            origin_index = ordered_ids.index(origin_id)
            destination_index = ordered_ids.index(destination_id)
            edge_ids = ordered_edge_ids[origin_index:destination_index]
            connection_key = (origin, destination, tuple(edge_ids))
            edge_key = connection_edges.get(connection_key)
            if edge_key is None:
                edge_key = junction_graph.add_edge(
                    origin,
                    destination,
                    train_id=train_id,
                    train_ids=[train_id],
                    route_node_ids=(origin_id, destination_id),
                    edge_ids=list(edge_ids),
                )
                connection_edges[connection_key] = edge_key
            else:
                junction_graph[origin][destination][edge_key][
                    "train_ids"
                ].append(train_id)

    return junction_graph


def write_station_graph(station_graph, output_file):
    """Write the station-level directed multigraph to a pickle file."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("wb") as handle:
        pickle.dump(station_graph, handle, protocol=pickle.HIGHEST_PROTOCOL)


def write_route_graphs(
    route_graphs,
    output_file=INTERNAL_ROUTES_DIR / "case_study_route_graphs.pkl",
):
    """Write the per-train route graphs and their complete attributes."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("wb") as handle:
        pickle.dump(route_graphs, handle, protocol=pickle.HIGHEST_PROTOCOL)


def assign_routes_from_timetable(
    timetable_file=DEFAULT_TIMETABLE,
    network_graph_file=INTERNAL_NETWORK_DIR / "case_study_network.gpickle",
    minimum_junction_angle=90.0,
    route_graph_output=INTERNAL_ROUTES_DIR / "case_study_route_graphs.pkl",
    station_graph_output=INTERNAL_ROUTES_DIR / "case_study_station_graph.gpickle",
    station_junction_graph_output=(
        INTERNAL_ROUTES_DIR / "case_study_station_junction_graph.gpickle"
    ),
    time_window_start=TIME_WINDOW_START,
    time_window_end=TIME_WINDOW_END,
):
    """Load timetable routes and assign feasible paths through their platforms."""
    routes = load_timetable_routes(timetable_file)
    routes = _apply_configured_time_window(
        routes,
        network_graph_file,
        time_window_start,
        time_window_end,
    )
    assignments = assign_routes(
        routes,
        network_graph_file=network_graph_file,
        minimum_junction_angle=minimum_junction_angle,
    )
    route_graphs = build_route_graphs(assignments, network_graph_file)
    write_route_graphs(route_graphs, route_graph_output)
    station_stops_by_train = {
        route["train_id"]: [
            stop["station"] for stop in route["station_stops"]
        ]
        for route in routes
    }
    with Path(network_graph_file).open("rb") as handle:
        infrastructure_graph = pickle.load(handle)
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


def main():
    parser = argparse.ArgumentParser(
        description="Construct shortest feasible routes from timetable stops."
    )
    parser.add_argument(
        "--timetable",
        default=DEFAULT_TIMETABLE,
        help=(
            "Route-block CSV produced by NS_Station_Schedule_To_CSV.py "
            f"(default: {DEFAULT_TIMETABLE.name})."
        ),
    )
    parser.add_argument(
        "--network-graph",
        default=INTERNAL_NETWORK_DIR / "case_study_network.gpickle",
    )
    parser.add_argument(
        "--output",
        default=INTERNAL_ROUTES_DIR / "case_study_route_graphs.pkl",
        help="Output pickle containing one graph per train.",
    )
    parser.add_argument(
        "--station-output",
        default=INTERNAL_ROUTES_DIR / "case_study_station_graph.gpickle",
        help="Output pickle containing the station-level directed multigraph.",
    )
    parser.add_argument(
        "--station-junction-output",
        default=INTERNAL_ROUTES_DIR / "case_study_station_junction_graph.gpickle",
        help=(
            "Output pickle containing the station-and-junction directed "
            "multigraph."
        ),
    )
    parser.add_argument(
        "--minimum-junction-angle",
        type=float,
        default=90.0,
        help="Required angle at degree-greater-than-2 nodes.",
    )
    parser.add_argument(
        "--time-window-start",
        default=TIME_WINDOW_START,
        help=(
            "Optional inclusive local-time window start (HH:MM or HH:MM:SS); "
            "requires --time-window-end."
        ),
    )
    parser.add_argument(
        "--time-window-end",
        default=TIME_WINDOW_END,
        help=(
            "Optional inclusive local-time window end (HH:MM or HH:MM:SS); "
            "requires --time-window-start."
        ),
    )
    args = parser.parse_args()

    routes = load_timetable_routes(args.timetable)
    print(f"Loaded {len(routes):,} train routes from {args.timetable}.")
    routes = _apply_configured_time_window(
        routes,
        args.network_graph,
        args.time_window_start,
        args.time_window_end,
    )
    assignments = assign_routes(
        routes,
        network_graph_file=args.network_graph,
        minimum_junction_angle=args.minimum_junction_angle,
    )
    route_graphs = build_route_graphs(assignments, args.network_graph)
    write_route_graphs(route_graphs, args.output)
    station_stops_by_train = {
        route["train_id"]: [
            stop["station"] for stop in route["station_stops"]
        ]
        for route in routes
    }
    with Path(args.network_graph).open("rb") as handle:
        infrastructure_graph = pickle.load(handle)
    station_graph = build_station_graph(route_graphs, station_stops_by_train)
    write_station_graph(station_graph, args.station_output)
    station_junction_graph = build_station_junction_graph(
        route_graphs,
        infrastructure_graph,
        station_stops_by_train,
    )
    write_station_graph(
        station_junction_graph,
        args.station_junction_output,
    )
    print(
        f"Wrote {len(route_graphs):,} route graphs to {args.output}."
    )
    print(
        f"Wrote {station_graph.number_of_edges():,} station connections to "
        f"{args.station_output}."
    )
    print(
        f"Wrote {station_junction_graph.number_of_edges():,} station/junction "
        f"connections to {args.station_junction_output}."
    )


if __name__ == "__main__":
    main()
