"""Construct timetable routes using platform assignments and legacy constraints."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import pickle
from pathlib import Path

import networkx as nx

from Route_Construction import (
    _edge_length,
    _edge_matches_platform as _edge_matches_exact_platform,
    _edge_platform_values,
    _edge_station,
    _junction_angle,
    _station_name,
    build_route_graphs,
    build_station_graph,
    build_station_junction_graph,
    filter_routes_by_time_window,
    load_timetable_routes,
    write_route_graphs,
    write_station_graph,
)


DEFAULT_EXISTING_TIMETABLE = Path(__file__).with_name(
    "ns_station_schedule_2026-12-01_routes.csv"
)
DEFAULT_CORE_STATIONS_FILE = Path(__file__).with_name("stations_core.txt")
DEFAULT_NEW_ROUTES = Path(__file__).with_name("new_rail_routes.csv")
DEFAULT_REQUIRED_EDGES = Path(__file__).with_name("required_edges.csv")
DEFAULT_NETWORK_GRAPH = Path(__file__).with_name("case_study_network.gpickle")
DEFAULT_ROUTE_GRAPHS = Path(__file__).with_name("case_study_route_graphs.pkl")
DEFAULT_STATION_GRAPH = Path(__file__).with_name(
    "case_study_station_graph.gpickle"
)
DEFAULT_STATION_JUNCTION_GRAPH = Path(__file__).with_name(
    "case_study_station_junction_graph.gpickle"
)
DEFAULT_ROUTE_DIAGNOSTICS = Path(__file__).with_name(
    "route_construction_unroutable_diagnostics.csv"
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


def load_new_route_blocks(csv_file):
    """Load legacy event/station blocks used for proposed routes."""
    with Path(csv_file).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Route file {csv_file!r} is empty")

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


def _has_intervening_outside_study_area_stop(
    route,
    core_station_names,
):
    seen_core_stop = False
    seen_outside_stop_after_core = False
    for stop in route["station_stops"]:
        station = _station_name(stop.get("station"))
        if station in core_station_names:
            if seen_outside_stop_after_core:
                return True
            seen_core_stop = True
        elif seen_core_stop:
            seen_outside_stop_after_core = True
    return False


def _correct_known_platform_sequences(routes):
    for route in routes:
        stops = route["station_stops"]
        for index in range(len(stops) - 1):
            first_stop = stops[index]
            maarssen_stop = stops[index + 1]
            if (
                _station_name(first_stop.get("station")) != "utrecht zuilen"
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
                _station_name(breukelen_stop.get("station")) == "breukelen"
                and str(breukelen_stop.get("platform") or "").strip() == "3"
            ):
                breukelen_stop["platform"] = "2"


def load_route_inputs(
    existing_timetable,
    new_routes_file=None,
    stations_file=DEFAULT_CORE_STATIONS_FILE,
):
    """Load routes, resolving IDs and excluding split core-area trips."""
    existing_routes = load_timetable_routes(existing_timetable)
    new_routes = (
        load_new_route_blocks(new_routes_file)
        if new_routes_file is not None
        else []
    )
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
    core_station_names = load_core_station_names(stations_file)
    return [
        route for route in routes
        if not _has_intervening_outside_study_area_stop(
            route, core_station_names
        )
    ]


def load_core_station_names(stations_file=DEFAULT_CORE_STATIONS_FILE):
    """Load normalized core station names, ignoring comments and markers."""
    with Path(stations_file).open(encoding="utf-8-sig") as handle:
        stations = {
            _station_name(line.split("#", 1)[0].strip().rstrip("*").strip())
            for line in handle
        }
    stations.discard(None)
    if not stations:
        raise ValueError(f"No core stations found in {stations_file!r}")
    return stations


def filter_routes_by_core_time_window(
    routes,
    start_time,
    end_time,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    stations_file=DEFAULT_CORE_STATIONS_FILE,
):
    """Retain routes stopping at a core station during the requested window."""
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)
    return filter_routes_by_time_window(
        routes,
        network_graph,
        start_time,
        end_time,
        station_names=load_core_station_names(stations_file),
    )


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
        annotated_stops.append(annotated_stop)
    return stopping_node_ids, annotated_stops


def _shortest_route_for_stops(
    network_graph,
    station_stops,
    minimum_junction_angle=90.0,
    train_id="<unknown>",
    required_edge_ids=(),
    failure_diagnostic=None,
    allow_suffix_fallback=True,
):
    """Find a feasible route, preferring unplatformed paths and fewer nodes."""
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

    if station_stops[0].get("platform"):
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
        "required_edge_order": 0,
        "junction_angle": 0,
    }
    blocked_angle_node_ids = set()
    for first, second, key, attributes in oriented_starts:
        edge_id = attributes.get("edge_id")
        if edge_id is None:
            continue
        required_progress = _required_edge_progress(
            edge_id, required_edge_ids, 0
        )
        if required_progress is None:
            blocked_transitions["required_edge_order"] += 1
            continue
        state = (first, second, key, 1, required_progress)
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
            _edge_length(first, second, attributes),
        )
        if initial_cost < best.get(
            state, (math.inf, math.inf, math.inf)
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
        previous, current, incoming_key, next_stop, next_required = state
        if (
            next_stop == len(station_stops)
            and next_required == len(required_edge_ids)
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
                if edge_id is None:
                    continue
                edge_station = _edge_station(
                    network_graph, current, next_node, attributes
                )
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
                new_cost = (
                    cost[0] + platform_penalty,
                    cost[1] + switch_crossing_penalty,
                    cost[2] + _edge_length(
                        current, next_node, attributes
                    ),
                )
                new_state = (
                    current,
                    next_node,
                    key,
                    new_stop,
                    required_progress,
                )
                if new_cost < best.get(
                    new_state, (math.inf, math.inf, math.inf)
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
                    heapq.heappush(
                        queue, (new_cost, counter, new_state)
                    )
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
        raise _InfeasibleRouteError(
            f"No feasible route for train {train_id!r} follows its station "
            f"sequence and required edges: {station_stops!r}"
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
        "length_meters": best[final_state][2],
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
):
    """Prefer exact platforms and retry by base platform number if needed."""
    if not any(stop.get("platform") for stop in station_stops):
        return _shortest_route_for_stops(
            network_graph,
            station_stops,
            minimum_junction_angle,
            train_id,
            required_edge_ids,
            failure_diagnostic,
            allow_suffix_fallback=False,
        )

    exact_failure = {}
    try:
        return _shortest_route_for_stops(
            network_graph,
            station_stops,
            minimum_junction_angle,
            train_id,
            required_edge_ids,
            exact_failure,
            allow_suffix_fallback=False,
        )
    except _InfeasibleRouteError:
        suffix_failure = {}
        try:
            return _shortest_route_for_stops(
                network_graph,
                station_stops,
                minimum_junction_angle,
                train_id,
                required_edge_ids,
                suffix_failure,
                allow_suffix_fallback=True,
            )
        except _InfeasibleRouteError:
            if failure_diagnostic is not None:
                failure_diagnostic.update(
                    suffix_failure or exact_failure
                )
            raise


def assign_timetable_routes(
    routes,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    required_edge_sequences=None,
    minimum_junction_angle=90.0,
    failure_diagnostics=None,
):
    """Assign routes and collect diagnostics for routes that cannot be assigned."""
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
        if len(station_stops) < 2:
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
        has_platforms = any(stop.get("platform") for stop in station_stops)
        required_edge_ids = (
            ()
            if has_platforms
            else required_edge_sequences.get(
                route.get("required_edge_route_id", train_id),
                (),
            )
        )
        failure = {}
        try:
            assignment = shortest_route_for_stops(
                network_graph,
                station_stops,
                minimum_junction_angle=minimum_junction_angle,
                train_id=train_id,
                required_edge_ids=required_edge_ids,
                failure_diagnostic=failure,
            )
        except _InfeasibleRouteError as error:
            if failure_diagnostics is not None:
                failure_diagnostics.append(
                    _diagnose_failed_route(
                        network_graph,
                        train_id,
                        station_stops,
                        minimum_junction_angle,
                        error,
                        failure,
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
):
    """Report search frontiers and first infeasible stop segments."""
    with Path(network_graph_file).open("rb") as handle:
        network_graph = pickle.load(handle)
    required_edge_sequences = required_edge_sequences or {}
    diagnostics = []
    total_routes = len(routes)

    for processed, route in enumerate(routes, start=1):
        train_id = str(route["train_id"])
        station_stops = route["station_stops"]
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
        has_platforms = any(stop.get("platform") for stop in station_stops)
        required_edge_ids = (
            ()
            if has_platforms
            else required_edge_sequences.get(
                route.get("required_edge_route_id", train_id),
                (),
            )
        )
        failure = {}
        try:
            shortest_route_for_stops(
                network_graph,
                station_stops,
                minimum_junction_angle=minimum_junction_angle,
                train_id=train_id,
                required_edge_ids=required_edge_ids,
                failure_diagnostic=failure,
            )
        except _InfeasibleRouteError as error:
            if failure.get("failure_kind") != "no_feasible_route":
                diagnostics.append(
                    _basic_route_failure_diagnostic(
                        train_id, station_stops, error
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
                    station_stops,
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
    with Path(output_file).open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=ROUTE_DIAGNOSTIC_FIELDS,
        )
        writer.writeheader()
        writer.writerows(diagnostics)


def construct_timetable_routes(
    existing_timetable=DEFAULT_EXISTING_TIMETABLE,
    new_routes_file=None,
    required_edges_file=DEFAULT_REQUIRED_EDGES,
    network_graph_file=DEFAULT_NETWORK_GRAPH,
    minimum_junction_angle=90.0,
    time_window_start=None,
    time_window_end=None,
    route_graph_output=DEFAULT_ROUTE_GRAPHS,
    station_graph_output=DEFAULT_STATION_GRAPH,
    station_junction_graph_output=DEFAULT_STATION_JUNCTION_GRAPH,
    diagnostic_output=DEFAULT_ROUTE_DIAGNOSTICS,
):
    """Build route, station, and station-junction graphs from timetable data."""
    routes = load_route_inputs(existing_timetable, new_routes_file)
    if (time_window_start is None) != (time_window_end is None):
        raise ValueError("Both time-window start and end must be specified")
    if time_window_start is not None:
        routes = filter_routes_by_core_time_window(
            routes,
            time_window_start,
            time_window_end,
            network_graph_file=network_graph_file,
        )

    required_edge_sequences = (
        load_required_edge_sequences(required_edges_file)
        if new_routes_file is not None
        else {}
    )
    diagnostics = []
    assignments = assign_timetable_routes(
        routes,
        network_graph_file=network_graph_file,
        required_edge_sequences=required_edge_sequences,
        minimum_junction_angle=minimum_junction_angle,
        failure_diagnostics=diagnostics,
    )
    write_route_diagnostics(diagnostics, diagnostic_output)
    route_graphs = build_route_graphs(assignments, network_graph_file)
    for assignment in assignments:
        route_graphs[assignment["train_id"]].graph[
            "stopping_node_ids"
        ] = list(assignment["stopping_node_ids"])
        if assignment.get("source_train_id") is not None:
            route_graphs[assignment["train_id"]].graph[
                "source_train_id"
            ] = assignment["source_train_id"]
    write_route_graphs(route_graphs, route_graph_output)

    station_stops_by_train = {
        assignment["train_id"]: [
            stop["station"] for stop in assignment["station_stops"]
        ]
        for assignment in assignments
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--existing-timetable",
        default=DEFAULT_EXISTING_TIMETABLE,
    )
    parser.add_argument("--new-routes")
    parser.add_argument(
        "--required-edges",
        default=DEFAULT_REQUIRED_EDGES,
    )
    parser.add_argument("--network-graph", default=DEFAULT_NETWORK_GRAPH)
    parser.add_argument(
        "--minimum-junction-angle",
        type=float,
        default=90.0,
    )
    parser.add_argument("--time-window-start")
    parser.add_argument("--time-window-end")
    parser.add_argument("--route-graphs", default=DEFAULT_ROUTE_GRAPHS)
    parser.add_argument("--station-graph", default=DEFAULT_STATION_GRAPH)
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
    if args.diagnostic_output:
        routes = load_route_inputs(
            args.existing_timetable, args.new_routes
        )
        if (args.time_window_start is None) != (
            args.time_window_end is None
        ):
            raise ValueError(
                "Both time-window start and end must be specified"
            )
        if args.time_window_start is not None:
            route_count_before_filter = len(routes)
            routes = filter_routes_by_core_time_window(
                routes,
                args.time_window_start,
                args.time_window_end,
                network_graph_file=args.network_graph,
            )
            print(
                f"Core-area time window retained {len(routes):,} of "
                f"{route_count_before_filter:,} routes."
            )
        required_edge_sequences = (
            load_required_edge_sequences(args.required_edges)
            if args.new_routes is not None
            else {}
        )
        diagnostics = []
        assignments = assign_timetable_routes(
            routes,
            network_graph_file=args.network_graph,
            required_edge_sequences=required_edge_sequences,
            minimum_junction_angle=args.minimum_junction_angle,
            failure_diagnostics=diagnostics,
        )
        write_route_diagnostics(diagnostics, args.diagnostic_output)
        print(
            f"Assigned {len(assignments):,} of {len(routes):,} filtered "
            "routes."
        )
        print(
            f"Wrote {len(diagnostics):,} route diagnostics to "
            f"{args.diagnostic_output}."
        )
        return

    assignments = construct_timetable_routes(
        existing_timetable=args.existing_timetable,
        new_routes_file=args.new_routes,
        required_edges_file=args.required_edges,
        network_graph_file=args.network_graph,
        minimum_junction_angle=args.minimum_junction_angle,
        time_window_start=args.time_window_start,
        time_window_end=args.time_window_end,
        route_graph_output=args.route_graphs,
        station_graph_output=args.station_graph,
        station_junction_graph_output=args.station_junction_graph,
    )
    print(
        f"Assigned {len(assignments):,} timetable routes; refreshed "
        f"{DEFAULT_ROUTE_DIAGNOSTICS}."
    )


if __name__ == "__main__":
    main()