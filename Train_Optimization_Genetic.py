import argparse
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
import pickle
import csv
import heapq
import re
from collections import OrderedDict, defaultdict, deque
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import TypeAlias

from route_schedule_inputs import parse_full_route_blocks
from case_study_routes import case_study_route_graph_path
from project_paths import (
    INPUT_ROLLING_STOCK_DIR,
    INPUT_SCHEDULES_DIR,
    INTERNAL_NETWORK_DIR,
    INTERNAL_OPTIMIZATION_DIR,
    INTERNAL_ROUTES_DIR,
    INTERNAL_RUNNING_TIME_DIR,
    INTERNAL_SCHEDULES_DIR,
    OUTPUT_OPTIMIZATION_DIR,
    ensure_parent_directory,
)

EventKey: TypeAlias = tuple[int, int, str, bool, str, int, str]
LEGACY_ROUTE_IDS = frozenset(range(1, 23))
DEFAULT_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR / "case_study_route_graphs.pkl"
)
DEFAULT_ALTERNATE_ARNHEM_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR / "case_study_route_graphs_arnhem_alternate.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR
	/ "case_study_route_graphs_core_two_stops_17_18.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR
	/ "case_study_route_graphs_core_two_stops_17_18_arnhem_alternate.pkl"
)
DEFAULT_NO_ADDITIONAL_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR / "case_study_route_graphs_without_additional_routes.pkl"
)
DEFAULT_NO_ADDITIONAL_ALTERNATE_ARNHEM_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR
	/ "case_study_route_graphs_without_additional_routes_arnhem_alternate.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_NO_ADDITIONAL_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR
	/ "case_study_route_graphs_core_two_stops_17_18_without_additional_routes.pkl"
)
DEFAULT_CORE_TWO_STOPS_17_18_NO_ADDITIONAL_ALTERNATE_ARNHEM_ROUTE_GRAPH_FILE = (
	INTERNAL_ROUTES_DIR
	/ "case_study_route_graphs_core_two_stops_17_18_without_additional_routes_arnhem_alternate.pkl"
)
DEFAULT_ALTERNATE_ARNHEM_RUNNING_TIME_FILE = (
	INTERNAL_RUNNING_TIME_DIR
	/ "running_time_between_nodes_arnhem_alternate.parquet"
)
DEFAULT_ALTERNATE_ARNHEM_BRAKING_TIME_FILE = (
	INTERNAL_RUNNING_TIME_DIR
	/ "braking_times_by_node_arnhem_alternate.parquet"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_RUNNING_TIME_FILE = (
	INTERNAL_RUNNING_TIME_DIR
	/ "running_time_between_nodes_core_two_stops_17_18_arnhem_alternate.parquet"
)
DEFAULT_CORE_TWO_STOPS_17_18_ALTERNATE_ARNHEM_BRAKING_TIME_FILE = (
	INTERNAL_RUNNING_TIME_DIR
	/ "braking_times_by_node_core_two_stops_17_18_arnhem_alternate.parquet"
)
DEFAULT_TRAIN_EVENT_TIMES_FILE = (
	INTERNAL_SCHEDULES_DIR / "train_event_times.parquet"
)
MAGLEV_SCHEDULE_FILE = INPUT_SCHEDULES_DIR / "new_rail_routes_maglev.csv"


def _is_legacy_route_id(route_id):
	base_route_id = str(route_id).strip().split("__", 1)[0]
	try:
		return int(base_route_id) in LEGACY_ROUTE_IDS
	except ValueError:
		return False


def _exclude_legacy_schedule_routes(schedule):
	"""Drop obsolete route IDs 1-22 from optimizer schedule data."""
	keep = ~schedule["train_id"].map(_is_legacy_route_id)
	return schedule.loc[keep].reset_index(drop=True)


def time_to_seconds(value):
	"""Convert a time-of-day value to integer seconds from midnight."""
	if value is None or (isinstance(value, str) and not value.strip()):
		raise ValueError("A time value is required")
	if isinstance(value, pd.Timedelta):
		seconds = value.total_seconds()
	elif isinstance(value, np.timedelta64):
		seconds = float(value / np.timedelta64(1, "s"))
	elif isinstance(value, (int, float, np.integer, np.floating)):
		seconds = float(value)
	else:
		text = str(value).strip()
		parts = text.split(":")
		if len(parts) not in {2, 3}:
			raise ValueError(
				f"Invalid time {value!r}; expected HH:MM or HH:MM:SS"
			)
		try:
			hours = int(parts[0])
			minutes = int(parts[1])
			seconds_part = float(parts[2]) if len(parts) == 3 else 0.0
		except ValueError as error:
			raise ValueError(f"Invalid time {value!r}") from error
		if (
			hours < 0
			or not 0 <= minutes < 60
			or not 0 <= seconds_part < 60
		):
			raise ValueError(f"Invalid time {value!r}")
		seconds = hours * 3600 + minutes * 60 + seconds_part
	if not np.isfinite(seconds) or seconds < 0 or seconds >= 24 * 3600:
		raise ValueError(
			f"Time {value!r} must be between 00:00:00 and 23:59:59"
		)
	if not float(seconds).is_integer():
		raise ValueError(f"Time {value!r} must resolve to whole seconds")
	return int(seconds)


def schedule_seconds(value):
	"""Convert numeric seconds, preserving elapsed hours after midnight."""
	if isinstance(value, (int, float, np.integer, np.floating)):
		seconds = float(value)
		if (
			not np.isfinite(seconds)
			or seconds < 0
			or not seconds.is_integer()
		):
			raise ValueError(f"Invalid schedule seconds {value!r}")
		return int(seconds)
	return time_to_seconds(value)


def load_train_schedule(csv_file):
	"""Load route blocks into a tidy schedule DataFrame.

	Route blocks may contain event, station, time, and platform columns. Older
	three- and four-column schedule formats remain supported. Numeric endpoint
	values are node IDs; other values remain station names.
	"""
	schedule = pd.read_csv(
		csv_file,
		header=None,
		dtype=str,
		keep_default_na=False,
	)
	with Path(csv_file).open(encoding="utf-8-sig", newline="") as handle:
		full_route_blocks = parse_full_route_blocks(
			list(csv.reader(handle)),
			csv_file,
		)
	if full_route_blocks is not None:
		rows = []
		for train_id, events in full_route_blocks.items():
			if _is_legacy_route_id(train_id):
				continue
			for route_event in events:
				if route_event["required_edge_id"] is not None:
					continue
				event_type = " ".join(
					route_event["event"].casefold()
					.replace("-", " ")
					.split()
				)
				earliest_time = route_event["earliest_time"]
				latest_time = route_event["latest_time"]
				rows.append({
					"train_id": train_id,
					"event": "pass_through" if event_type == "pass through" else event_type,
					"station": route_event["station"],
					"endpoint_type": "station",
					"node_id": pd.NA,
					"time": (
						time_to_seconds(earliest_time)
						if earliest_time is not None
						else np.nan
					),
					"earliest_time": (
						time_to_seconds(earliest_time)
						if earliest_time is not None
						else np.nan
					),
					"latest_time": (
						time_to_seconds(latest_time)
						if latest_time is not None
						else np.nan
					),
					"platform_or_edge": (
						route_event["platform_or_edge"]
					),
				})
		result = pd.DataFrame(rows, columns=[
			"train_id",
			"event",
			"station",
			"endpoint_type",
			"node_id",
			"time",
			"earliest_time",
			"latest_time",
			"platform_or_edge",
		])
		result["node_id"] = pd.array(result["node_id"], dtype="Int64")
		return _exclude_legacy_schedule_routes(result)

	schedule_values = schedule.to_numpy(dtype=str)

	route_blocks = []
	for time_column, header in enumerate(schedule_values[0]):
		if (
			header.strip().casefold() == "time"
			and time_column >= 2
			and time_column + 1 < schedule.shape[1]
			and schedule_values[0, time_column + 1].strip().casefold()
			== "platform"
		):
			station_column = time_column - 1
			train_id = schedule_values[0, station_column].strip()
			if train_id:
				route_blocks.append(
					(train_id, time_column - 2, station_column, time_column, time_column)
				)

	if not route_blocks:
		non_empty_columns = (
			schedule.iloc[1:].astype(str).to_numpy() != ""
		).any(axis=0)
		schedule = schedule.iloc[:, non_empty_columns]
		schedule_values = schedule.to_numpy(dtype=str)
		group_width = 3
		if schedule.shape[1] % 4 == 0:
			group_width = 4
		elif schedule.shape[1] % 3 != 0:
			raise ValueError(
				"The schedule CSV must contain groups of three or four columns"
			)
		for event_column in range(0, schedule.shape[1], group_width):
			station_column = event_column + 1
			time_column = event_column + 2
			latest_time_column = (
				event_column + 3 if group_width == 4 else time_column
			)
			train_id = schedule_values[0, station_column].strip()
			if not train_id:
				raise ValueError(
					f"Missing train ID in row 1, column {station_column + 1}"
				)
			route_blocks.append(
				(
					train_id,
					event_column,
					station_column,
					time_column,
					latest_time_column,
				)
			)

	stops = []
	for (
		train_id,
		event_column,
		station_column,
		time_column,
		latest_time_column,
	) in route_blocks:
		for row in range(1, schedule.shape[0]):
			event = schedule_values[row, event_column].strip()
			station = schedule_values[row, station_column].strip()
			earliest_time = schedule_values[row, time_column].strip()
			latest_time = schedule_values[row, latest_time_column].strip()
			if not event and not station and not earliest_time and not latest_time:
				continue
			if (
				not event
				or not station
				or not earliest_time
				or not latest_time
			):
				raise ValueError(
					f"Event, station, and time must all be present at row "
					f"{row + 1}, columns {event_column + 1}-{time_column + 1}"
				)
			endpoint_type = "node" if re.fullmatch(
				r"[+-]?\d+",
				station,
			) else "station"
			stops.append(
				{
					"train_id": train_id,
					"event": event,
					"station": station,
					"endpoint_type": endpoint_type,
					"node_id": (
						int(station)
						if endpoint_type == "node"
						else None
					),
					"time": time_to_seconds(earliest_time),
					"earliest_time": time_to_seconds(earliest_time),
					"latest_time": time_to_seconds(latest_time),
				}
			)

	result = pd.DataFrame(
		stops,
		columns=[
			"train_id",
			"event",
			"station",
			"endpoint_type",
			"node_id",
			"time",
			"earliest_time",
			"latest_time",
		],
	)
	result["node_id"] = pd.array(result["node_id"], dtype="Int64")
	return _exclude_legacy_schedule_routes(result)


def _pass_through_node_for_row(graph, row):
	"""Resolve a scheduled pass-through row to its assigned waypoint node."""
	row_value = getattr(row, "platform_or_edge", None)
	if row_value is not None and pd.isna(row_value):
		row_value = None
	row_value = str(row_value).strip() if row_value else None
	requested_platform = (
		row_value[1:-1].strip()
		if row_value and row_value.startswith("[") and row_value.endswith("]")
		else None
	)
	requested_edge = (
		row_value if row_value and requested_platform is None else None
	)
	station_key = " ".join(str(row.station).split()).casefold()
	candidates = [
		stop
		for stop in graph.graph.get("pass_through_stops", ())
		if " ".join(str(stop.get("station", "")).split()).casefold()
		== station_key
		and (
			requested_platform is None
			or str(stop.get("platform") or "").strip().casefold()
			== requested_platform.casefold()
		)
		and (
			requested_edge is None
			or str(stop.get("edge_id") or "").strip() == requested_edge
		)
	]
	if len(candidates) != 1:
		raise ValueError(
			f"Train {graph.graph.get('train_id')!r} has "
			f"{len(candidates)} matching routed pass-throughs at "
			f"{row.station!r} for {row_value!r}"
		)
	node_id = candidates[0].get("node_id")
	if node_id is None:
		raise ValueError(
			f"Routed pass-through at {row.station!r} has no node ID"
		)
	return node_id


def load_rolling_stock_data(
	csv_file=INPUT_ROLLING_STOCK_DIR / "rolling_stock_data.csv",
):
	"""Load rolling-stock data into the global ``U`` DataFrame.

	The CSV stores rolling-stock types in columns and their properties in
	rows, so the first column is used as the DataFrame index.
	"""
	global U

	U = pd.read_csv(csv_file, index_col=0, encoding="utf-8-sig")
	return U


def load_braking_times(
	parquet_file=INTERNAL_RUNNING_TIME_DIR / "braking_times_by_node.parquet",
):
	"""Load braking times indexed by route-node ID and route ID."""
	braking_times = {}
	frame = pd.read_parquet(parquet_file)
	if len(frame.columns) < 2:
		raise ValueError(
			f"Braking-time file {parquet_file!r} has no route columns"
		)
	for column in frame.columns[1:]:
		if not str(column).strip().casefold().startswith("route "):
			raise ValueError(f"Invalid braking-time route column {column!r}")
	for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
		node_label = str(row.iloc[0]).strip()
		if not node_label.casefold().startswith("node "):
			raise ValueError(
				f"Invalid braking-time node label {node_label!r} "
				f"on row {row_number}"
			)
		try:
			node_id = int(node_label[5:].strip())
		except ValueError as error:
			raise ValueError(
				f"Invalid braking-time node ID {node_label!r} "
				f"on row {row_number}"
			) from error
		if node_id in braking_times:
			raise ValueError(f"Duplicate braking-time node ID {node_id}")
		values = {}
		for column in frame.columns[1:]:
			if pd.isna(row[column]):
				continue
			try:
				values[str(column)[6:].strip()] = float(row[column])
			except (TypeError, ValueError) as error:
				raise ValueError(
					f"Invalid braking time for node {node_id}, "
					f"route {column!r}"
				) from error
		braking_times[node_id] = values
	return braking_times


def load_calculated_edge_speeds(running_time_frame):
	"""Index calculated maximum edge speeds by route and edge ID."""
	required_columns = {
		"Train ID",
		"Edge ID",
		"Origin Node",
		"Destination Node",
		"Maximum Speed (km/h)",
	}
	missing_columns = required_columns - set(running_time_frame.columns)
	if missing_columns:
		raise ValueError(
			"Running-time data is missing required column(s): "
			+ ", ".join(sorted(missing_columns))
		)
	route_speeds = {}
	shared_speeds = {}
	for row_number, row in enumerate(
		running_time_frame.to_dict("records"),
		start=2,
	):
		try:
			route_id = str(row["Train ID"]).strip()
			edge_id = str(row["Edge ID"]).strip()
			origin = str(row["Origin Node"]).strip()
			destination = str(row["Destination Node"]).strip()
			speed = float(row["Maximum Speed (km/h)"])
		except (TypeError, ValueError) as error:
			raise ValueError(
				f"Invalid calculated edge speed on row {row_number}"
			) from error
		if (
			not route_id
			or not edge_id
			or not origin
			or not destination
			or not np.isfinite(speed)
			or speed <= 0
		):
			raise ValueError(
				f"Invalid calculated edge speed on row {row_number}"
			)
		key = (route_id, edge_id, origin, destination)
		route_speeds[key] = min(
			speed,
			route_speeds.get(key, speed),
		)
		shared_key = (edge_id, origin, destination)
		shared_speeds[shared_key] = min(
			speed,
			shared_speeds.get(shared_key, speed),
		)
	return route_speeds, shared_speeds


def load_gtfs_route_classifications(parquet_file):
	"""Map exported GTFS service classes to optimizer stock and route types."""
	frame = pd.read_parquet(parquet_file)
	required_columns = {"route_id", "service_type"}
	missing_columns = required_columns - set(frame.columns)
	if missing_columns:
		raise ValueError(
			f"GTFS schedule {parquet_file!r} is missing columns "
			+ ", ".join(sorted(missing_columns))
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
		service_type = " ".join(
			str(service_type).strip().casefold().split()
		)
		if not route_id or not service_type:
			raise ValueError(
				f"GTFS schedule {parquet_file!r} contains an empty route ID "
				"or service type"
			)
		service_types_by_route.setdefault(route_id, set()).add(service_type)

	train_types = {}
	route_types = {}
	skipped_routes = set()
	for route_id, service_types in service_types_by_route.items():
		if len(service_types) != 1:
			raise ValueError(
				f"GTFS schedule {parquet_file!r} has conflicting service "
				f"types for route {route_id!r}: "
				f"{', '.join(sorted(service_types))}"
			)
		service_type = next(iter(service_types))
		if service_type.startswith(("ice", "nightjet")):
			skipped_routes.add(route_id)
		elif (
			service_type.startswith("sprinter")
			or service_type.startswith(("re", "rs"))
			or route_id.casefold().startswith(("re", "rs"))
		):
			train_types[route_id] = "SLT-6"
			route_types[route_id] = "sprinter"
		elif service_type.startswith("intercity") or (
			service_type.startswith("ic")
			and not service_type.startswith("ice")
		):
			train_types[route_id] = "VIRM-6"
			route_types[route_id] = "intercity"
	return train_types, route_types, skipped_routes


def route_graph_schedule_events(route_graphs, scheduled_route_ids):
	"""Read attached stop times for routes without separate schedule rows."""
	scheduled_route_ids = {
		str(route_id).strip() for route_id in scheduled_route_ids
	}
	records = []
	for raw_route_id, graph in route_graphs.items():
		route_id = str(raw_route_id).strip()
		if route_id in scheduled_route_ids:
			continue
		if "station_stops" not in graph.graph:
			raise ValueError(
				f"Route graph {route_id!r} has no schedule rows or attached "
				"station-stop data"
			)
		stops = graph.graph["station_stops"]
		if not stops:
			raise ValueError(
				f"Route graph {route_id!r} has no attached station stops"
			)
		for stop in stops:
			station = str(stop.get("station") or "").strip()
			if not station:
				raise ValueError(
					f"Route graph {route_id!r} has a station stop with no name"
				)
			stop_records = []
			for event_type in ("arrival", "departure"):
				value = stop.get(f"{event_type}_time")
				if value is None or pd.isna(value) or not str(value).strip():
					continue
				try:
					seconds = time_to_seconds(value)
				except ValueError as error:
					raise ValueError(
						f"Invalid {event_type} time {value!r} for route "
						f"{route_id!r} at {station!r}"
					) from error
				stop_records.append({
					"train_id": route_id,
					"event": event_type,
					"station": station,
					"endpoint_type": "station",
					"node_id": pd.NA,
					"time": seconds,
					"earliest_time": np.nan,
					"latest_time": np.nan,
					"platform_or_edge": stop.get("platform"),
				})
			if not stop_records:
				raise ValueError(
					f"Route graph {route_id!r} has no stop time at "
					f"{station!r}"
				)
			records.extend(stop_records)

	return pd.DataFrame(records, columns=[
		"train_id",
		"event",
		"station",
		"endpoint_type",
		"node_id",
		"time",
		"earliest_time",
		"latest_time",
		"platform_or_edge",
	])


def split_route_graph_schedule_events(route_graphs, schedule_events):
	"""Separate attached schedules for new routes from existing routes."""
	additional_route_ids = {
		str(route_id).strip()
		for route_id, graph in route_graphs.items()
		if graph.graph.get("is_additional_route", False)
	}
	is_additional = schedule_events["train_id"].map(
		lambda route_id: str(route_id).strip() in additional_route_ids
	)
	return (
		schedule_events.loc[~is_additional].reset_index(drop=True),
		schedule_events.loc[is_additional].reset_index(drop=True),
	)


def connection_constraints_from_route_graphs(
	route_graphs,
	station_activity_events,
	events,
):
	"""Resolve labelled route connections to scheduled arrival/departure events."""
	route_ids_by_label = {
		str(route_id).strip(): route_id for route_id in route_graphs
	}
	event_ids_by_key = {}
	for activity in station_activity_events:
		event_id = activity["event_id"]
		item = events[event_id]
		if item.initial_time is None or pd.isna(item.initial_time):
			continue
		event_type = str(activity["event_type"]).strip().casefold()
		if event_type in {"arrive", "arrival"}:
			event_type = "arrival"
		elif event_type in {"depart", "departure"}:
			event_type = "departure"
		else:
			continue
		key = (
			str(activity["route"]).strip(),
			" ".join(str(activity["station"]).strip().casefold().split()),
			event_type,
			int(item.initial_time),
		)
		event_ids_by_key.setdefault(key, []).append(event_id)

	connection_constraints = []
	for raw_from_train_id, route_graph in route_graphs.items():
		from_train_id = str(raw_from_train_id).strip()
		if route_graph.graph.get("is_additional_route", False):
			continue
		for connection in route_graph.graph.get("connection_labels", ()):
			to_train_id = str(connection["to_train_id"]).strip()
			if to_train_id not in route_ids_by_label:
				continue
			to_graph = route_graphs[route_ids_by_label[to_train_id]]
			if to_graph.graph.get("is_additional_route", False):
				continue
			station = " ".join(
				str(connection["station"]).strip().casefold().split()
			)
			arrival_time = schedule_seconds(
				connection["scheduled_arrival_time"]
			)
			departure_time = schedule_seconds(
				connection["scheduled_departure_time"]
			)
			arrival_key = (
				from_train_id,
				station,
				"arrival",
				arrival_time,
			)
			departure_key = (
				to_train_id,
				station,
				"departure",
				departure_time,
			)
			arrival_event_ids = event_ids_by_key.get(arrival_key, ())
			departure_event_ids = event_ids_by_key.get(departure_key, ())
			if len(arrival_event_ids) != 1 or len(departure_event_ids) != 1:
				raise ValueError(
					"Could not uniquely resolve labelled connection "
					f"{from_train_id!r} to {to_train_id!r} at "
					f"{connection['station']!r} to optimizer events"
				)
			arrival_event_id = arrival_event_ids[0]
			departure_event_id = departure_event_ids[0]
			arrival_event = events[arrival_event_id]
			departure_event = events[departure_event_id]
			if not arrival_event.is_initial or not departure_event.is_initial:
				raise ValueError(
					"Connection labels must only refer to existing scheduled "
					f"trains: {from_train_id!r} to {to_train_id!r}"
				)
			minimum_transfer_seconds = int(
				connection["minimum_transfer_seconds"]
			)
			if (
				departure_event.initial_time - arrival_event.initial_time
				< minimum_transfer_seconds
			):
				raise ValueError(
					"Optimizer schedule no longer satisfies labelled "
					f"connection {from_train_id!r} to {to_train_id!r} at "
					f"{connection['station']!r}"
				)
			connection_constraints.append((
				arrival_event_id,
				departure_event_id,
				minimum_transfer_seconds,
			))
	return connection_constraints


def _route_type_category(route_type):
	normalized = " ".join(str(route_type).strip().casefold().split())
	if normalized.startswith(("sprinter", "re", "rs")):
		return "sprinter"
	if normalized.startswith(("intercity", "ic")):
		return "intercity"
	if normalized.startswith("maglev"):
		return "maglev"
	if normalized.startswith("freight"):
		return "freight"
	return None


def apply_train_number_rolling_stock_overrides(
	route_graphs,
	train_types_by_route,
	route_types_by_route,
	schedule_rows,
):
	"""Apply the calculator's Maglev and Amsterdam freight train rules."""
	train_types = dict(train_types_by_route)
	route_types = dict(route_types_by_route)
	schedule_endpoints = {}
	route_ids = schedule_rows["train_id"].map(
		lambda value: str(value).strip()
	)
	for route_id, rows in schedule_rows.groupby(route_ids, sort=False):
		station_rows = rows[rows["endpoint_type"] == "station"]
		if not station_rows.empty:
			schedule_endpoints[route_id] = (
				str(station_rows.iloc[0]["station"]),
				str(station_rows.iloc[-1]["station"]),
			)

	for raw_route_id in route_graphs:
		route_id = str(raw_route_id).strip()
		route_graph = route_graphs[raw_route_id]
		source_route_id = (
			route_graph.graph.get("source_train_id")
			if route_graph is not None
			else None
		)
		train_number = str(source_route_id or route_id).strip()
		prefix = train_number[:1].casefold()
		if prefix == "m":
			train_types[route_id] = "Maglev"
			route_types[route_id] = "maglev"
		elif prefix == "f":
			route_types[route_id] = "freight"
			endpoints = (
				schedule_endpoints.get(route_id)
				or schedule_endpoints.get(train_number)
			)
			if endpoints is None:
				continue
			first_station, last_station = (
				" ".join(station.casefold().split())
				for station in endpoints
			)
			if first_station == "amsterdam centraal":
				train_types[route_id] = "Freight Train Full"
			elif last_station == "amsterdam centraal":
				train_types[route_id] = "Freight Train Empty"
	return train_types, route_types


def calculate_braking_times(train_type, rolling_stock_data=None):
	"""Return full-stop braking times sampled at 0.1 m/s.

	The returned value at index ``i`` is the time in seconds required to stop
	from ``i * 0.1`` m/s. Maximum speed is read in km/h and converted
	to m/s. 	The braking acceleration from ``rolling_stock_data`` is assumed to be a
	positive constant deceleration.
	"""
	if rolling_stock_data is None:
		rolling_stock_data = U
	if not isinstance(rolling_stock_data, pd.DataFrame):
		raise TypeError("rolling_stock_data must be a pandas DataFrame")
	if train_type not in rolling_stock_data.columns:
		raise KeyError(
			f"Train type {train_type!r} is not present in rolling-stock data"
		)

	property_rows = {
		str(index).strip().casefold().replace("_", " "): index
		for index in rolling_stock_data.index
	}
	required_properties = {
		"max speed (km/h)": "maximum speed",
		"brake acceleration (m/s^2)": "brake acceleration",
	}
	missing_properties = [
		label for key, label in required_properties.items()
		if key not in property_rows
	]
	if missing_properties:
		raise KeyError(
			"Rolling-stock data is missing required properties: "
			+ ", ".join(sorted(missing_properties))
		)

	try:
		max_speed_kmh = float(str(
			rolling_stock_data.at[property_rows["max speed (km/h)"], train_type]
		))
		brake_acceleration = float(str(
			rolling_stock_data.at[
				property_rows["brake acceleration (m/s^2)"], train_type
			]
		))
	except (TypeError, ValueError) as error:
		raise ValueError(
			f"Train type {train_type!r} has invalid speed or braking data"
		) from error
	if not np.isfinite(max_speed_kmh) or max_speed_kmh < 0:
		raise ValueError("Maximum speed must be finite and non-negative")
	if not np.isfinite(brake_acceleration) or brake_acceleration <= 0:
		raise ValueError("Brake acceleration must be finite and positive")

	max_speed = max_speed_kmh / 3.6
	speeds = np.arange(
		0,
		np.ceil(max_speed / 0.1) * 0.1 + 0.05,
		0.1,
	)
	return speeds / brake_acceleration


def calculate_startup_travel_time(train_type, rolling_stock_data=None, time_step=0.01,):
	"""Return the time for a train to travel one train length from rest.

	Conventional trains use the Davis Equation
	``A + Bv + Cv²`` for resistance. Maglev trains use the traditional
	aerodynamic and magnetic resistance equations, with constant tractive
	force. Combined types such as ``"VIRM-6+VIRM-6"`` are resolved by
	combining their component columns.
	"""
	if rolling_stock_data is None:
		rolling_stock_data = U
	if not isinstance(rolling_stock_data, pd.DataFrame):
		raise TypeError("rolling_stock_data must be a pandas DataFrame")
	if not np.isfinite(time_step) or time_step <= 0:
		raise ValueError("time_step must be finite and positive")

	normalized_rows = {
		str(index).strip().casefold().replace("_", " "): index
		for index in rolling_stock_data.index
	}
	components = [
		component.strip()
		for component in str(train_type).split("+")
		if component.strip()
	]
	if not components:
		raise ValueError("train_type cannot be empty")
	columns = {}
	for component in components:
		matches = [
			column for column in rolling_stock_data.columns
			if str(column).strip().casefold() == component.casefold()
		]
		if not matches:
			raise KeyError(
				f"Train type {component!r} is not present in rolling-stock data"
			)
		columns[component] = matches[0]

	def values(row_name):
		row = normalized_rows.get(row_name)
		if row is None:
			return []
		result = []
		for component in components:
			value = rolling_stock_data.at[row, columns[component]]
			if pd.isna(value) or not str(value).strip():
				continue
			result.append(float(str(value)))
		return result

	mass_values = values("mass (kg)")
	length_values = values("length (m)")
	power_values = values("power (w)")
	tractive_force_values = values("max tractive force (n)")
	max_speed_values = values("max speed (km/h)")
	is_maglev = all(
		component.casefold() == "maglev"
		for component in components
	)
	if (
		not mass_values
		or not length_values
		or (not power_values and not is_maglev)
	):
		raise ValueError(
			f"Train type {train_type!r} lacks mass, length, or power data"
		)
	if not tractive_force_values or not max_speed_values:
		raise ValueError(
			f"Train type {train_type!r} lacks force or maximum-speed data"
		)

	mass = sum(mass_values)
	length = sum(length_values)
	power = sum(power_values) if power_values else 0.0
	max_tractive_force = sum(tractive_force_values)
	max_speed = min(max_speed_values) / 3.6
	if is_maglev:
		drag_values = values("drag coefficient")
		width_values = values("width (m)")
		height_values = values("height (m)")
		number_of_cars_values = values("number of cars")
		if (
			not drag_values
			or not width_values
			or not height_values
			or not number_of_cars_values
		):
			raise ValueError(
				f"Maglev type {train_type!r} lacks aerodynamic or "
				"magnetic-resistance data"
			)
		air_density = 1.204
		drag_coefficient = max(drag_values)
		frontal_area = max(width_values) * max(height_values)
		number_of_cars = sum(number_of_cars_values)

		def resistance_at(speed):
			aerodynamic_resistance = (
				0.5
				* air_density
				* drag_coefficient
				* frontal_area
				* speed**2
			)
			magnetic_resistance = (
				1000
				* number_of_cars
				* (0.1 * np.sqrt(speed) + 0.02 * speed**0.7)
			)
			if speed > 100 / 3.6:
				magnetic_resistance += (
					1000 * number_of_cars * (max_tractive_force - 0.2)
				)
			return aerodynamic_resistance + magnetic_resistance
	else:
		quadratic_values = values("quadratic resistance (ns^2/m^2)")
		linear_values = values("linear resistance (ns/m)")
		constant_values = values("constant resistance (n)")
		if not (
			quadratic_values
			and linear_values
			and constant_values
		):
			raise ValueError(
				f"Conventional type {train_type!r} lacks Davis Equation data"
			)
		quadratic_resistance = sum(quadratic_values)
		linear_resistance = sum(linear_values)
		constant_resistance = sum(constant_values)

		def resistance_at(speed):
			return (
				constant_resistance
				+ linear_resistance * speed
				+ quadratic_resistance * speed**2
			)

	distance = 0.0
	speed = 0.0
	elapsed = 0.0
	while distance < length:
		resistance = resistance_at(speed)
		available_force = (
			max_tractive_force
			if is_maglev
			else min(max_tractive_force, power / max(speed, 1e-6))
		)
		acceleration = max((available_force - resistance) / mass, 0.0)
		if speed >= max_speed and acceleration <= 0:
			acceleration = 0.0
		new_speed = min(speed + acceleration * time_step, max_speed)
		distance += (speed + new_speed) * 0.5 * time_step
		speed = new_speed
		elapsed += time_step
		if elapsed > 3600:
			raise RuntimeError(
				f"Startup travel-time calculation did not converge for "
				f"{train_type!r}"
			)
	return elapsed


def assign_train_events(schedule):
	"""Assign schedule rows to the departure and arrival event sets.

	Each entry in the returned and module-level event lists is a
	``(train_id, station, time, event_number)`` tuple. Train and event numbers
	start at one for each train route. The event number is encoded as a four-digit
	string: two digits for the train number followed by two digits for the
	event number within that route. The input must contain the columns created by
	:func:`load_train_schedule`.
	"""
	if not {"train_id", "event", "station", "time"}.issubset(schedule.columns):
		raise ValueError(
			"The schedule must contain train_id, event, station, and time columns"
		)

	departure_events = []
	arrival_events = []
	route_event_numbers = {}
	for row in schedule.itertuples(index=False):
		event = str(row.event).strip().lower()
		try:
			train_number = int(str(row.train_id).strip())
		except ValueError as error:
			raise ValueError(
				f"Train ID {row.train_id!r} must be a number from 1 to 99"
			) from error
		if not 1 <= train_number <= 99:
			raise ValueError(
				f"Train ID {row.train_id!r} must be a number from 1 to 99"
			)

		event_number = route_event_numbers.get(train_number, 1)
		if event_number > 99:
			raise ValueError(
				f"Train {train_number} has more than 100 events; "
				"the event number only supports two digits"
			)
		event_id = f"{train_number:02d}{event_number:02d}"
		if event in {"departure", "depart"}:
			entry = (row.train_id, row.station, row.time, event_id)
			departure_events.append(entry)
		elif event in {"arrival", "arrive"}:
			entry = (row.train_id, row.station, row.time, event_id)
			arrival_events.append(entry)
		else:
			raise ValueError(
				f"Unknown event {row.event!r}; expected 'Arrive' or 'Depart'"
			)
		route_event_numbers[train_number] = event_number + 1

	global V_departure, V_arrival
	V_departure = departure_events
	V_arrival = arrival_events
	return V_departure, V_arrival

def assign_event_edges(schedule):
	"""Create dwell, travel, and headway edge sets from a train schedule.

	Each edge is a tuple containing two event tuples. Dwell and travel edges
	connect consecutive events on the same train route. Headway edges connect a
	departure with every later arrival at the same station. Restricted headway
	edges retain the smallest time difference for each departure, including ties.
	"""
	departure_events, arrival_events = assign_train_events(schedule)
	all_events = departure_events + arrival_events

	def event_time(event):
		return event[2]

	events_by_train = {}
	for event in all_events:
		events_by_train.setdefault(event[0], []).append(event)

	dwell_edges = []
	travel_edges = []
	for train_events in events_by_train.values():
		train_events.sort(key=lambda event: int(event[3]) % 100)
		for first, second in zip(train_events, train_events[1:]):
			if first in arrival_events and second in departure_events:
				dwell_edges.append((first, second))
			elif first in departure_events and second in arrival_events:
				travel_edges.append((first, second))

	headway_edges = []
	for departure in departure_events:
		for arrival in arrival_events:
			if (
				departure[1] == arrival[1]
				and event_time(arrival) >= event_time(departure)
			):
				headway_edges.append((departure, arrival))

	restricted_headway_edges = []
	for departure in departure_events:
		candidates = [
			edge for edge in headway_edges if edge[0] == departure
		]
		if candidates:
			minimum_difference = min(
				event_time(arrival) - event_time(departure)
				for _, arrival in candidates
			)
			restricted_headway_edges.extend(
				edge
				for edge in candidates
				if event_time(edge[1]) - event_time(edge[0])
				== minimum_difference
			)

	global E_dwell, E_travel, E_headway, E_headway_restricted
	E_dwell = dwell_edges
	E_travel = travel_edges
	E_headway = headway_edges
	E_headway_restricted = restricted_headway_edges
	return E_dwell, E_travel, E_headway, E_headway_restricted

def load_track_segments(pickle_file):
	"""Load track-segment attributes and connectivity from a pickled DiGraph.

	Node attributes must contain a positive integer ``id``. Track IDs are
	one-based, while NumPy indices in ``L`` are zero-based.
	"""
	with open(pickle_file, "rb") as graph_file:
		graph = pickle.load(graph_file)

	track_segments = {}
	for node, attributes in graph.nodes(data=True):
		if "id" not in attributes:
			raise ValueError(f"Node {node!r} has no 'id' attribute")

		track_id = attributes["id"]
		if not isinstance(track_id, (int, np.integer)) or track_id < 1:
			raise ValueError(
				f"Node {node!r} has invalid track id {track_id!r}; "
				"IDs must be positive integers"
			)
		if track_id in track_segments:
			raise ValueError(f"Duplicate track id {track_id}")
		track_segments[track_id] = attributes

	if not track_segments:
		return track_segments, np.zeros((0, 0), dtype=int)

	highest_track_id = max(track_segments)
	L = np.zeros((highest_track_id, highest_track_id), dtype=int)
	node_ids = {node: attributes["id"] for node, attributes in graph.nodes(data=True)}

	for source, target in graph.edges:
		source_id = node_ids[source]
		target_id = node_ids[target]
		L[source_id - 1, target_id - 1] = 1

	diagonal = np.diag(L)
	if np.any(diagonal == 1):
		self_connected_ids = np.flatnonzero(diagonal == 1) + 1
		raise ValueError(
			"L contains self-connectivity for track ID(s): "
			f"{self_connected_ids.tolist()}"
		)

	return track_segments, L


def load_and_populate_route_events(
	route_graph_file=DEFAULT_ROUTE_GRAPH_FILE,
	existing_schedule_file=INPUT_SCHEDULES_DIR / "existing_rail_routes.csv",
	additional_schedule_file=INPUT_SCHEDULES_DIR / "new_rail_routes_full.csv",
	route_data_file=INPUT_ROLLING_STOCK_DIR / "route_data.csv",
	braking_time_file=INTERNAL_RUNNING_TIME_DIR / "braking_times_by_node.parquet",
	running_time_file=(
		INTERNAL_RUNNING_TIME_DIR / "running_time_between_nodes.parquet"
	),
	gtfs_schedule_file=INTERNAL_SCHEDULES_DIR / "ns_station_schedule.parquet",
	filter_schedules_to_route_graphs=False,
	maglev_schedule_file=MAGLEV_SCHEDULE_FILE,
):
	"""Load route graphs and schedules and populate all route event sets.

	The returned ``V_*`` values contain event IDs, while ``Events`` contains
	the corresponding :class:`event` objects. Route-graph station-stop times
	supplement schedule files for routes without separate schedule rows.
	Graph nodes are expected to expose ``node_id``, ``retained_for``, and
	``platform_stations`` attributes where applicable.
	"""
	global Events, V, V_initial, V_additional, N_initial, N_additional
	global I, pi, tw_min, tw_max
	global running_time_max, running_time_min, dwell_time_max, dwell_time_min
	global headway_time_min, rho
	global E_dwell, E_running, E_travel, E_headway
	global train_priorities, startup_travel_times, braking_times
	global T_initial, T_additional, T
	global V_split, V_merge, V_crossing, V_run_through
	global V_departure, V_arrival, V_rt

	with Path(route_graph_file).open("rb") as graph_file:
		route_graphs = pickle.load(graph_file)
	if not isinstance(route_graphs, dict) or not route_graphs:
		raise ValueError("The route graph pickle must contain route graphs")
	route_graphs = {
		route_id: graph
		for route_id, graph in route_graphs.items()
		if not _is_legacy_route_id(route_id)
	}
	if not route_graphs:
		raise ValueError(
			"No routes remain after excluding legacy route IDs 1-22"
		)

	def schedule_path(filename, fallback=None):
		path = Path(filename)
		if not path.exists() and fallback is not None:
			path = Path(fallback)
		if not path.exists():
			raise FileNotFoundError(path)
		return path

	existing_path = schedule_path(existing_schedule_file)
	additional_path = schedule_path(
		additional_schedule_file,
		INPUT_SCHEDULES_DIR / "new_rail_routes.csv",
	)
	schedules = {
		"existing": load_train_schedule(existing_path),
		"additional": load_train_schedule(additional_path),
	}
	if maglev_schedule_file is not None:
		schedules["additional"] = pd.concat(
			[
				schedules["additional"],
				load_train_schedule(maglev_schedule_file),
			],
			ignore_index=True,
		)
	schedule_rows = pd.concat(schedules.values(), ignore_index=True)
	with Path(route_data_file).open(
		encoding="utf-8-sig",
		newline="",
	) as route_data_handle:
		route_data_rows = list(csv.reader(route_data_handle))
	priority_row = next(
		(
			row for row in route_data_rows
			if row and row[0].strip().casefold() == "priority"
		),
		None,
	)
	if priority_row is None:
		raise ValueError(
			f"Route data file {route_data_file!r} has no Priority row"
		)
	route_type_row = next(
		(
			row for row in route_data_rows
			if row and row[0].strip().casefold() == "route type"
		),
		None,
	)
	if route_type_row is None:
		raise ValueError(
			f"Route data file {route_data_file!r} has no Route Type row"
		)
	route_types = {}
	for column, train_id in enumerate(route_data_rows[0][1:], start=1):
		if not train_id.strip():
			continue
		if column >= len(route_type_row) or not route_type_row[column].strip():
			raise ValueError(
				f"Route data file {route_data_file!r} has no route type for "
				f"train {train_id!r}"
			)
		route_types[str(train_id).strip()] = route_type_row[column].strip()
	train_priorities = {}
	for column, train_id in enumerate(route_data_rows[0][1:], start=1):
		if not train_id.strip():
			continue
		if column >= len(priority_row):
			raise ValueError(
				f"Route data file {route_data_file!r} has no priority for "
				f"train {train_id!r}"
			)
		try:
			train_priorities[str(train_id).strip()] = float(
				priority_row[column]
			)
		except ValueError as error:
			raise ValueError(
				f"Invalid priority for train {train_id!r}"
			) from error
	train_type_row = next(
		(
			row for row in route_data_rows
			if row and row[0].strip().casefold() == "train type"
		),
		None,
	)
	if train_type_row is None:
		raise ValueError(
			f"Route data file {route_data_file!r} has no Train Type row"
		)
	route_train_types = {}
	for column, train_id in enumerate(route_data_rows[0][1:], start=1):
		if not train_id.strip():
			continue
		if column >= len(train_type_row):
			raise ValueError(
				f"Route data file {route_data_file!r} has no train type for "
				f"train {train_id!r}"
			)
		route_train_types[str(train_id).strip()] = train_type_row[column].strip()

	gtfs_train_types, gtfs_route_types, skipped_gtfs_routes = (
		load_gtfs_route_classifications(gtfs_schedule_file)
	)
	route_train_types.update(gtfs_train_types)
	route_types.update(gtfs_route_types)
	route_train_types, route_types = (
		apply_train_number_rolling_stock_overrides(
			route_graphs,
			route_train_types,
			route_types,
			schedule_rows,
		)
	)
	route_graphs = {
		route_id: graph
		for route_id, graph in route_graphs.items()
		if str(route_id).strip().split("__", 1)[0]
		not in skipped_gtfs_routes
	}
	if not route_graphs:
		raise ValueError("No supported routes remain after skipping ICE and Nightjet")
	if filter_schedules_to_route_graphs:
		scheduled_route_ids = {
			str(route_id).strip() for route_id in route_graphs
		}
		original_schedule_rows = sum(
			len(schedule) for schedule in schedules.values()
		)
		for schedule_type, schedule in schedules.items():
			route_ids = schedule["train_id"].map(
				lambda value: str(value).strip()
			)
			schedules[schedule_type] = schedule.loc[
				route_ids.isin(scheduled_route_ids)
			].reset_index(drop=True)
		schedule_rows = pd.concat(schedules.values(), ignore_index=True)
		print(
			"Schedule filtering retained "
			f"{len(schedule_rows):,} of {original_schedule_rows:,} rows "
			"matching selected route graphs."
		)
	scheduled_route_ids = {
		str(value).strip()
		for schedule in schedules.values()
		for value in schedule["train_id"]
	}
	graph_schedule_rows = route_graph_schedule_events(
		route_graphs,
		scheduled_route_ids,
	)
	if not graph_schedule_rows.empty:
		existing_graph_schedule_rows, additional_graph_schedule_rows = (
			split_route_graph_schedule_events(
				route_graphs,
				graph_schedule_rows,
			)
		)
		schedules["existing"] = pd.concat(
			[
				schedules["existing"],
				existing_graph_schedule_rows,
			],
			ignore_index=True,
		)
		schedules["additional"] = pd.concat(
			[
				schedules["additional"],
				additional_graph_schedule_rows,
			],
			ignore_index=True,
		)
		schedule_rows = pd.concat(
			schedules.values(),
			ignore_index=True,
		)
		print(
			"Loaded attached stop times for "
			f"{graph_schedule_rows['train_id'].nunique():,} route graphs."
		)
	if filter_schedules_to_route_graphs and schedule_rows.empty:
		raise ValueError(
			"No schedule events or attached stop times match the selected "
			"route graphs"
		)
	for route_id in route_graphs:
		key = str(route_id).strip()
		base_key = key.split("__", 1)[0]
		if key not in route_train_types and base_key in route_train_types:
			route_train_types[key] = route_train_types[base_key]
		if key not in route_types and base_key in route_types:
			route_types[key] = route_types[base_key]
		if key not in route_train_types or not route_train_types[key]:
			raise ValueError(
				f"No rolling-stock type found for route {key!r}"
			)
		if key not in route_types or not route_types[key]:
			route_types[key] = _route_type_category(
				route_train_types[key]
			)
		if route_types[key] is None:
			raise ValueError(f"No optimizer route type found for route {key!r}")

	rolling_stock_data = load_rolling_stock_data()
	braking_times = load_braking_times(braking_time_file)
	running_time_frame = pd.read_parquet(running_time_file)
	calculated_edge_speeds, shared_edge_speeds = load_calculated_edge_speeds(
		running_time_frame
	)
	startup_travel_times = {
		train_type: calculate_startup_travel_time(
			train_type,
			rolling_stock_data,
		)
		for train_type in {
			route_train_types[str(route_id).strip()]
			for route_id in route_graphs
		}
	}
	initial_routes = {
		str(value).strip() for value in schedules["existing"]["train_id"]
	}
	route_ids = {
		str(route_id).strip(): route_id for route_id in route_graphs
	}

	def route_graph(train_id):
		key = str(train_id).strip()
		if key not in route_ids:
			raise KeyError(f"No route graph found for train {train_id!r}")
		return route_graphs[route_ids[key]]

	def key(value):
		return " ".join(str(value).split()).casefold()

	def node_id(graph, node):
		return graph.nodes[node].get("node_id", node)

	def graph_node(graph, node_id_value):
		for node, attributes in graph.nodes(data=True):
			if attributes.get("node_id") == node_id_value:
				return node
		raise KeyError(f"No graph node found for node ID {node_id_value!r}")

	def markers(graph, node):
		attributes = graph.nodes[graph_node(graph, node)]
		retained_value = attributes.get("retained_for", ())
		retained = {
			marker.strip()
			for marker in retained_value.split(",")
			if marker.strip()
		} if isinstance(retained_value, str) else set(retained_value)
		return retained & {"station_boundary", "platform_edge", "platform_end"}

	def station_names(graph, node):
		attributes = graph.nodes[graph_node(graph, node)]
		names = set(attributes.get("platform_stations", ()))
		station = attributes.get("station")
		if station not in (None, "None", ""):
			names.add(station)
		return {key(name) for name in names}

	def ordered_edges(graph, train_id):
		def speed_limit(data, fallback_edge_id, origin, destination):
			for attribute in ("speed_limit_kmh", "speed_limit", "maxspeed"):
				value = data.get(attribute)
				if value is not None:
					return value
			edge_id = data.get("edge_id", fallback_edge_id)
			route_key = (
				str(train_id).strip(),
				str(edge_id).strip(),
				str(origin).strip(),
				str(destination).strip(),
			)
			shared_key = route_key[1:]
			return calculated_edge_speeds.get(
				route_key,
				shared_edge_speeds.get(shared_key),
			)

		assigned = list(graph.graph.get("assigned_edges", ()))
		route_node_ids = list(graph.graph.get("route_node_ids", ()))
		records = []
		used = set()
		previous = route_node_ids[0] if route_node_ids else None
		for edge_id in assigned:
			candidates = [
				(first, second, data)
				for first, second, data in graph.edges(data=True)
				if str(data.get("edge_id")) == str(edge_id)
				and id(data) not in used
			]
			if not candidates:
				continue
			oriented_candidates = []
			for first, second, data in candidates:
				first_id = node_id(graph, first)
				second_id = node_id(graph, second)
				if first_id == previous:
					oriented_candidates.append((first, second, data))
				elif second_id == previous:
					oriented_candidates.append((second, first, data))
			first, second, data = (
				oriented_candidates[0]
				if oriented_candidates
				else candidates[0]
			)
			used.add(id(data))
			records.append({
				"edge_id": data.get("edge_id", edge_id),
				"origin": node_id(graph, first),
				"destination": node_id(graph, second),
				"speed_limit": speed_limit(
					data,
					edge_id,
					node_id(graph, first),
					node_id(graph, second),
				),
			})
			previous = node_id(graph, second)
		if records:
			return records
		for first, second, data in graph.edges(data=True):
			records.append({
				"edge_id": data.get("edge_id"),
				"origin": node_id(graph, first),
				"destination": node_id(graph, second),
				"speed_limit": speed_limit(
					data,
					data.get("edge_id"),
					node_id(graph, first),
					node_id(graph, second),
				),
			})
		return records

	route_data = {}
	for train_id in route_graphs:
		graph = route_graph(train_id)
		edges = ordered_edges(graph, train_id)
		nodes = []
		for edge in edges:
			if not nodes:
				nodes.append(edge["origin"])
			nodes.append(edge["destination"])
		if not nodes:
			nodes = list(graph.graph.get("route_node_ids", ()))
		node_visit_indices = {}
		for visit_index, node_id_value in enumerate(nodes):
			node_visit_indices.setdefault(node_id_value, []).append(
				visit_index
			)
		route_rows = schedule_rows[
			schedule_rows["train_id"].map(lambda value: str(value).strip())
			== str(train_id).strip()
		]
		known_times = [
			schedule_seconds(row.time)
			for row in route_rows.itertuples()
		]
		route_data[str(train_id).strip()] = {
			"graph": graph,
			"nodes": nodes,
			"node_visit_indices": node_visit_indices,
			"edges": edges,
			"rows": route_rows,
			"start_time": min(known_times) if known_times else None,
			"end_time": max(known_times) if known_times else None,
		}
	service_ids = {
		route_id: index
		for index, route_id in enumerate(route_data)
	}

	def speed_limit_mps(value, route_id, node):
		if value is None:
			raise ValueError(
				f"No speed limit found for route {route_id!r}, node {node!r}"
			)
		text = str(value).strip().lower().replace(",", ".")
		match = re.search(r"-?\d+(?:\.\d+)?", text)
		if match is None:
			raise ValueError(
				f"Invalid speed limit {value!r} for route {route_id!r}, "
				f"node {node!r}"
			)
		speed = float(match.group())
		if "mph" in text:
			speed *= 1.609344
		return speed / 3.6

	def node_metadata(route_id, route):
		graph = route["graph"]
		metadata = {}
		for visit_index, node in enumerate(route["nodes"]):
			incoming = (
				route["edges"][visit_index - 1]
				if visit_index > 0
				and visit_index - 1 < len(route["edges"])
				else None
			)
			outgoing = (
				route["edges"][visit_index]
				if visit_index < len(route["edges"])
				else None
			)
			attributes = graph.nodes[graph_node(graph, node)]
			if incoming is None:
				incoming_speed_limit = None
			else:
				incoming_speed_limit = speed_limit_mps(
					incoming["speed_limit"],
					route_id,
					node,
				)
			metadata[visit_index] = {
				"node_id": node,
				"ordinal": visit_index + 1,
				"incoming_speed_limit": incoming_speed_limit,
				"speed_limit": incoming_speed_limit,
				"station": bool(station_names(graph, node)),
				"switch": "switch" in set(
					attributes.get("retained_for", ())
				),
				"crossing": "rail_rail_crossing" in set(
					attributes.get("retained_for", ())
				),
				"incoming_edge": (
					incoming["edge_id"] if incoming else None
				),
				"outgoing_edge": (
					outgoing["edge_id"] if outgoing else None
				),
			}
			metadata[visit_index]["speed_change"] = (
				visit_index > 0
				and metadata[visit_index]["speed_limit"] is not None
				and metadata[visit_index - 1]["speed_limit"] is not None
				and not np.isclose(
					metadata[visit_index]["speed_limit"],
					metadata[visit_index - 1]["speed_limit"],
				)
			)
		return metadata

	for route_id, route in route_data.items():
		route["node_metadata"] = node_metadata(route_id, route)

	def vehicle_length(train_type):
		components = [
			component.strip()
			for component in str(train_type).split("+")
			if component.strip()
		]
		row = next(
			(
				index for index in rolling_stock_data.index
				if str(index).strip().casefold() == "length (m)"
			),
			None,
		)
		if row is None:
			raise ValueError("Rolling-stock data has no Length (m) row")
		length = 0.0
		for component in components:
			matches = [
				column for column in rolling_stock_data.columns
				if str(column).strip().casefold() == component.casefold()
			]
			if not matches:
				raise KeyError(
					f"Train type {component!r} is not in rolling-stock data"
				)
			length += float(str(rolling_stock_data.at[row, matches[0]]))
		return length

	vehicle_lengths = {
		route_id: vehicle_length(route_train_types[route_id])
		for route_id in route_data
	}

	def vehicle_category(train_type):
		return "maglev" if str(train_type).strip().casefold() == "maglev" else "rail"

	def headway_value(first_event, second_event):
		first_route = route_data[str(first_event.route_id).strip()]
		second_route_id = str(second_event.route_id).strip()
		first_visit_index = first_event.visit_index
		if first_visit_index is None:
			first_visit_index = first_route["node_visit_indices"][
				first_event.location_id
			][0]
		first_node = first_route["node_metadata"][first_visit_index]
		second_vehicle = second_route_id
		if first_node["incoming_edge"] is None:
			braking_time = 0.0
		else:
			braking_time = braking_times.get(
				first_event.location_id,
				{},
			).get(second_vehicle)
			if braking_time is None:
				raise KeyError(
					f"No braking time for node {first_event.location_id} and "
					f"route {second_vehicle!r}"
				)
			braking_time *= HEADWAY_TIME_SAFETY_FACTOR
		incoming_speed_limit = first_node["incoming_speed_limit"] or 0.0
		clearance_time = (
			vehicle_lengths[str(first_event.route_id).strip()]
			/ incoming_speed_limit
			if incoming_speed_limit > 0
			else 0.0
		)
		base = braking_time + sight_time + clearance_time
		if first_node["station"]:
			return base + startup_travel_times[
				route_train_types[str(first_event.route_id).strip()]
			]
		if first_node["speed_change"] or first_node["crossing"]:
			return base
		if first_node["switch"]:
			second_route = route_data[second_route_id]
			second_visit_index = second_event.visit_index
			if second_visit_index is None:
				second_visit_index = second_route["node_visit_indices"][
					second_event.location_id
				][0]
			second_node = second_route["node_metadata"][second_visit_index]
			different_edges = (
				first_node["incoming_edge"] != second_node["incoming_edge"]
				or first_node["outgoing_edge"] != second_node["outgoing_edge"]
			)
			if different_edges:
				first_type = vehicle_category(
					route_train_types[str(first_event.route_id).strip()]
				)
				second_type = vehicle_category(
					route_train_types[second_route_id]
				)
				return base + switching_time[
					f"{first_type}_{second_type}"
				]
		return base

	def time_at(route, node):
		if route["start_time"] is None or route["end_time"] is None:
			return None
		visit_indices = route["node_visit_indices"].get(node, ())
		visit_index = visit_indices[0] if visit_indices else 0
		return time_at_visit(route, visit_index)

	def time_at_visit(route, visit_index):
		if route["start_time"] is None or route["end_time"] is None:
			return None
		total = max(len(route["nodes"]) - 1, 1)
		fraction = visit_index / total
		elapsed = route["end_time"] - route["start_time"]
		return int(round(route["start_time"] + elapsed * fraction))

	def first_visit_index(route, node, minimum=0):
		return next(
			(
				visit_index
				for visit_index in route["node_visit_indices"].get(node, ())
				if visit_index >= minimum
			),
			None,
		)

	def add_event(
		event_type,
		route_id,
		node,
		initial_time,
		related_route_id=None,
		earliest_time=None,
		latest_time=None,
		endpoint_type="station",
		visit_index=None,
	):
		def optional_seconds(value):
			if value is None or pd.isna(value):
				return None
			if isinstance(value, str) and not value.strip():
				return None
			return schedule_seconds(value)

		event_id = len(Events)
		is_initial = (
			str(route_id).strip() in initial_routes
			or (
				related_route_id is not None
				and str(related_route_id).strip() in initial_routes
			)
		)
		initial_seconds = optional_seconds(initial_time) if is_initial else None
		earliest_seconds = optional_seconds(earliest_time)
		latest_seconds = optional_seconds(latest_time)
		item = event(
			event_id,
			is_initial,
			service_ids[str(route_id).strip()],
			route_id,
			node,
			event_type,
			train_type=route_train_types[str(route_id).strip()],
			initial_time=initial_seconds,
			route_id=route_id,
			related_route_id=related_route_id,
			node=node,
			endpoint_type=endpoint_type,
			visit_index=visit_index,
		)
		item.window_min = earliest_seconds
		item.window_max = latest_seconds
		Events.append(item)
		return event_id

	Events = []
	interaction_sets = {
		"split": [],
		"merge": [],
		"crossing": [],
	}
	route_keys = list(route_data)
	for index, first_key in enumerate(route_keys):
		first = route_data[first_key]
		first_edges = first["edges"]
		for second_key in route_keys[index + 1:]:
			second = route_data[second_key]
			second_edges = second["edges"]
			first_by_node = {
				edge["destination"]: edge for edge in first_edges
			}
			second_by_node = {
				edge["destination"]: edge for edge in second_edges
			}
			for shared_node in set(first_by_node) & set(second_by_node):
				first_graph_node = graph_node(first["graph"], shared_node)
				if first_graph_node not in first["graph"]:
					continue
				retained = set(
					first["graph"].nodes[first_graph_node].get(
						"retained_for",
						(),
					)
				)
				if not retained & {"switch", "rail_rail_crossing"}:
					continue
				first_in = first_by_node[shared_node]
				second_in = second_by_node[shared_node]
				first_out = next(
					(edge for edge in first_edges
					 if edge["origin"] == shared_node),
					None,
				)
				second_out = next(
					(edge for edge in second_edges
					 if edge["origin"] == shared_node),
					None,
				)
				if first_out is None or second_out is None:
					continue
				same_in = str(first_in["edge_id"]) == str(second_in["edge_id"])
				same_out = str(first_out["edge_id"]) == str(second_out["edge_id"])
				if same_in and not same_out:
					event_type = "split"
				elif not same_in and same_out:
					event_type = "merge"
				elif not same_in and not same_out:
					event_type = "crossing"
				else:
					continue
				first_time = time_at(first, shared_node)
				second_time = time_at(second, shared_node)
				if first_time is not None and second_time is not None:
					if abs(first_time - second_time) > 1800:
						continue
				interaction_sets[event_type].append(add_event(
					event_type,
					first_key,
					shared_node,
					first_time,
					second_key,
				))

	V_split = interaction_sets["split"]
	V_merge = interaction_sets["merge"]
	V_crossing = interaction_sets["crossing"]
	V_run_through = []
	V_departure = []
	V_arrival = []
	station_activity_events = []
	missing_terminal_platform_nodes = []
	for route_key, route in route_data.items():
		graph = route["graph"]
		platform_station_nodes = {}
		for node in dict.fromkeys(route["nodes"]):
			attributes = graph.nodes[graph_node(graph, node)]
			retained_value = attributes.get("retained_for", ())
			retained = {
				marker.strip()
				for marker in retained_value.split(",")
			} if isinstance(retained_value, str) else set(retained_value)
			if retained & {"platform_edge", "platform_end"}:
				for station in station_names(graph, node):
					platform_station_nodes.setdefault(station, []).append(node)
		for station, candidates in platform_station_nodes.items():
			platform_station_nodes[station] = sorted(
				dict.fromkeys(candidates),
				key=lambda node: route["node_visit_indices"][node][0],
			)
		final_station = (
			key(route["rows"].iloc[-1]["station"])
			if (
				not route["rows"].empty
				and route["rows"].iloc[-1]["endpoint_type"] == "station"
			)
			else None
		)
		if final_station is not None and len(
			platform_station_nodes.get(final_station, [])
		) < 2:
			missing_terminal_platform_nodes.append(route_key)
		station_nodes = {}
		for node in route["nodes"]:
			for station in station_names(graph, node):
				if markers(graph, node):
					station_nodes.setdefault(station, []).append(node)
		rows_by_station = {}
		for row in route["rows"].itertuples():
			if row.endpoint_type != "station":
				continue
			rows_by_station.setdefault(key(row.station), []).append(row)

		row_visit_indices = {}
		schedule_cursor = 0
		last_group_key = None
		last_group_visit_index = None
		for row in route["rows"].itertuples():
			if row.endpoint_type == "node":
				node = row.node_id
				group_key = ("node", row.Index)
			elif row.endpoint_type == "station":
				event_type = str(row.event).strip().casefold()
				if event_type in {
					"pass through",
					"pass_through",
					"run_through",
				}:
					node = _pass_through_node_for_row(graph, row)
					group_key = ("pass_through", row.Index)
				else:
					station = key(row.station)
					candidates = list(dict.fromkeys(
						station_nodes.get(station, ())
					))
					if not candidates:
						raise ValueError(
							f"Train {route_key!r} has no routed station "
							f"node for scheduled event at {row.station!r}"
						)
					node = (
						candidates[1]
						if station == final_station and len(candidates) >= 2
						else candidates[0]
					)
					group_key = ("station_call", station)
			else:
				continue

			if group_key == last_group_key:
				visit_index = last_group_visit_index
			else:
				visit_index = first_visit_index(
					route,
					node,
					schedule_cursor,
				)
				if visit_index is None:
					raise ValueError(
						f"Schedule endpoint node {node!r} has no remaining "
						f"visit on route {route_key!r}"
					)
				schedule_cursor = visit_index + 1
				last_group_key = group_key
				last_group_visit_index = visit_index
			row_visit_indices[row.Index] = visit_index

		route["row_visit_indices"] = row_visit_indices
		route_stations = list(station_nodes)
		route_stations.extend(
			station for station in rows_by_station
			if station not in station_nodes
		)
		for station in route_stations:
			candidates = station_nodes.get(station, [])
			rows = rows_by_station.get(station, [])
			for row in rows:
				event_type = str(row.event).strip().casefold()
				if event_type in {"pass through", "pass_through", "run_through"}:
					event_type = "pass_through"
					target = V_run_through
				else:
					if not candidates:
						raise ValueError(
							f"Train {route_key!r} has no routed station "
							f"node for scheduled event at {row.station!r}"
						)
					target = (
						V_departure
						if event_type in {"depart", "departure"}
						else V_arrival
					)
				visit_index = row_visit_indices[row.Index]
				node = route["nodes"][visit_index]
				event_id = add_event(
					event_type,
					route_key,
					node,
					row.time,
					earliest_time=row.earliest_time,
					latest_time=row.latest_time,
					visit_index=visit_index,
				)
				target.append(event_id)
				station_activity_events.append({
					"route": route_key,
					"station": station,
					"event_type": (
						"run_through"
						if event_type == "pass_through"
						else event_type
					),
					"event_id": event_id,
					"visit_index": visit_index,
				})
			if not rows and candidates:
				node = candidates[0]
				for visit_index in route["node_visit_indices"].get(node, ()):
					event_id = add_event(
						"run_through",
						route_key,
						node,
						time_at_visit(route, visit_index),
						visit_index=visit_index,
					)
					V_run_through.append(event_id)
					station_activity_events.append({
						"route": route_key,
						"station": station,
						"event_type": "run_through",
						"event_id": event_id,
						"visit_index": visit_index,
					})
		for row in route["rows"].itertuples():
			if row.endpoint_type != "node":
				continue
			node = row.node_id
			visit_index = row_visit_indices[row.Index]
			if node not in route["node_visit_indices"]:
				raise ValueError(
					f"Schedule endpoint node {node!r} is not on route "
					f"{route_key!r}"
				)
			event_type = str(row.event).strip().casefold()
			target = (
				V_departure
				if event_type in {"depart", "departure"}
				else V_arrival
			)
			event_id = add_event(
				event_type,
				route_key,
				node,
				row.time,
				earliest_time=row.earliest_time,
				latest_time=row.latest_time,
				endpoint_type="node",
				visit_index=visit_index,
			)
			target.append(event_id)
			station_activity_events.append({
				"route": route_key,
				"station": str(row.station),
				"event_type": event_type,
				"event_id": event_id,
				"visit_index": visit_index,
			})

	activities_by_visit = defaultdict(list)
	for activity in station_activity_events:
		activities_by_visit[
			(activity["route"], activity["visit_index"])
		].append(activity)

	route_node_events = {}
	for route_key, route in route_data.items():
		route_node_events[route_key] = {}
		route_nodes = list(route["nodes"])
		for visit_index, node in enumerate(route_nodes):
			visit_activities = activities_by_visit.get(
				(route_key, visit_index),
				[],
			)
			if visit_activities:
				route_activity = next(
					(
						activity
						for activity in visit_activities
						if activity["event_type"]
						in {"depart", "departure"}
					),
					visit_activities[0],
				)
				route_node_events[route_key][visit_index] = (
					route_activity["event_id"]
				)
				continue
			event_id = add_event(
				"route_node",
				route_key,
				node,
				time_at_visit(route, visit_index),
				visit_index=visit_index,
			)
			route_node_events[route_key][visit_index] = event_id

	for route_key, route in route_data.items():
		if route_key in initial_routes:
			continue
		bounded_events = []
		for activity in station_activity_events:
			if activity["route"] != route_key:
				continue
			item = Events[activity["event_id"]]
			if item.window_min is None or item.window_max is None:
				continue
			bounded_events.append((
				item.visit_index
				if item.visit_index is not None
				else first_visit_index(route, item.location_id, 0) or 0,
				item.window_min,
				item.window_max,
			))
		if not bounded_events:
			station_nodes = {}
			for node in route["nodes"]:
				for station in station_names(route["graph"], node):
					station_nodes.setdefault(station, []).append(node)
			for row in route["rows"].itertuples():
				if pd.isna(row.earliest_time) or pd.isna(row.latest_time):
					continue
				visit_index = route["row_visit_indices"].get(row.Index)
				if visit_index is None:
					continue
				bounded_events.append((
					visit_index,
					time_to_seconds(row.earliest_time),
					time_to_seconds(row.latest_time),
				))
		bounded_events.sort(key=lambda value: value[0])
		if not bounded_events:
			continue

		def interpolated_window(distance, column):
			if distance <= bounded_events[0][0]:
				return bounded_events[0][column]
			if distance >= bounded_events[-1][0]:
				return bounded_events[-1][column]
			for previous, following in zip(
				bounded_events,
				bounded_events[1:],
			):
				if previous[0] <= distance <= following[0]:
					span = following[0] - previous[0]
					if span == 0:
						return previous[column]
					fraction = (distance - previous[0]) / span
					return round(
						previous[column]
						+ fraction * (following[column] - previous[column])
					)
			return None

		for item in Events:
			if (
				not item.is_initial
				and str(item.route_id).strip() == route_key
				and (
					item.window_min is None
					or item.window_max is None
				)
			):
				visit_index = item.visit_index
				if visit_index is None:
					visit_index = first_visit_index(
						route,
						item.location_id,
						0,
					) or 0
				item.window_min = interpolated_window(visit_index, 1)
				item.window_max = interpolated_window(visit_index, 2)

	unbounded_events = [
		item for item in Events
		if item.initial_time is None
		and (item.window_min is None or item.window_max is None)
	]
	if unbounded_events:
		details = ", ".join(
			f"route {item.route_id!r} event {item.event_id}"
			for item in unbounded_events[:10]
		)
		raise ValueError(
			"Optimizer events have neither baseline times nor complete time "
			f"windows: {details}"
		)

	services = []
	for route_id, route in route_data.items():
		route_events = [
			item for item in station_activity_events
			if item["route"] == route_id
		]
		route_events.sort(
			key=lambda item: item["visit_index"]
		)
		departures = [
			item["event_id"] for item in route_events
			if item["event_type"] in {"depart", "departure"}
		]
		arrivals = [
			item["event_id"] for item in route_events
			if item["event_type"] in {"arrive", "arrival"}
		]
		route_nodes = list(route["nodes"])
		services.append({
			"internal_id": service_ids[route_id],
			"external_id": route_id,
			"route_type": route_types[route_id],
			"priority": train_priorities.get(route_id, 0.0),
			"departure_event": (
				departures[0]
				if departures
				else route_node_events[route_id][0]
			),
			"arrival_event": (
				arrivals[-1]
				if arrivals
				else route_node_events[route_id][len(route_nodes) - 1]
			),
		})
	T_initial = [
		service for service in services
		if service["external_id"] in initial_routes
	]
	T_additional = [
		service for service in services
		if service["external_id"] not in initial_routes
	]
	T = T_initial + T_additional

	E_running = []
	for route_key, route in route_data.items():
		graph = route["graph"]
		activity_events_by_visit = {}
		for activity in station_activity_events:
			if activity["route"] != route_key:
				continue
			item = Events[activity["event_id"]]
			activity_events_by_visit.setdefault(
				activity["visit_index"],
				{},
			)[activity["event_type"]] = item.event_id
		for edge_index, edge in enumerate(route["edges"]):
			origin_visit_index = edge_index
			destination_visit_index = edge_index + 1
			if (
				route["nodes"][origin_visit_index] != edge["origin"]
				or route["nodes"][destination_visit_index]
				!= edge["destination"]
			):
				raise ValueError(
					f"Route {route_key!r} edge {edge_index} does not match "
					"its ordered node visits"
				)
			origin_route_event = route_node_events[route_key][
				origin_visit_index
			]
			origin_activity = activity_events_by_visit.get(
				origin_visit_index,
				{},
			)
			origin_id = origin_activity.get(
				"depart",
				origin_activity.get(
					"departure",
					origin_activity.get("run_through", origin_route_event),
				),
			)
			destination_route_event = route_node_events[route_key][
				destination_visit_index
			]
			destination_activity = activity_events_by_visit.get(
				destination_visit_index,
				{},
			)
			destination_id = destination_activity.get(
				"arrive",
				destination_activity.get(
					"arrival",
					destination_activity.get(
						"run_through",
						destination_route_event,
					),
				),
			)
			E_running.append((
				origin_id,
				destination_id,
			))
	E_dwell = []
	for route_key in route_data:
		route_events = [
			item for item in station_activity_events
			if item["route"] == route_key
		]
		route_events.sort(
			key=lambda item: item["visit_index"]
		)
		for arrival in route_events:
			if arrival["event_type"] not in {"arrive", "arrival"}:
				continue
			departures = [
				item for item in route_events
				if item["station"] == arrival["station"]
				and item["event_type"] in {"depart", "departure"}
				and item["visit_index"] == arrival["visit_index"]
			]
			if departures:
				E_dwell.append((
					arrival["event_id"],
					departures[0]["event_id"],
				))

	headway_event_ids = list(V_departure) + list(V_arrival)
	excluded_first_station_events = set()
	for route_key, route in route_data.items():
		first_station_visits = {}
		for visit_index, node in enumerate(route["nodes"]):
			for station in station_names(route["graph"], node):
				if markers(route["graph"], node):
					first_station_visits.setdefault(station, visit_index)
		excluded_first_station_events.update(
			route_node_events[route_key][visit_index]
			for visit_index in first_station_visits.values()
		)
		headway_event_ids.extend(
			event_id for event_id in route_node_events[route_key].values()
			if event_id not in excluded_first_station_events
		)
	headway_event_ids = sorted(set(headway_event_ids))
	E_headway = [
		(first_id, second_id)
		for position, first_id in enumerate(headway_event_ids)
		for second_id in headway_event_ids[position + 1:]
		if Events[first_id].location_id == Events[second_id].location_id
		and (
			Events[first_id].service_id_internal
			!= Events[second_id].service_id_internal
		)
	]
	event_count = len(Events)
	headway_time_min = {}
	for first_event_id, second_event_id in E_headway:
		first_event = Events[first_event_id]
		second_event = Events[second_event_id]
		value = headway_value(first_event, second_event)
		reverse_value = headway_value(second_event, first_event)
		headway_time_min[(first_event_id, second_event_id)] = value
		headway_time_min[(second_event_id, first_event_id)] = reverse_value
	connection_constraints = connection_constraints_from_route_graphs(
		route_graphs,
		station_activity_events,
		Events,
	)
	E_travel = E_running
	V_initial = [
		item.event_id for item in Events if item.is_initial
	]
	V_additional = [
		item.event_id for item in Events if not item.is_initial
	]
	V = V_initial + V_additional

	V_rt = V_run_through
	V_initial = [
		item.event_id for item in Events if item.is_initial
	]
	V_additional = [
		item.event_id for item in Events if not item.is_initial
	]
	V = V_initial + V_additional
	build_event_key_mappings()
	N_initial = len(V_initial)
	N_additional = len(V_additional)
	event_count = len(Events)
	I = tuple(range(event_count))
	pi = np.zeros(event_count)
	tw_min = np.full(event_count, -M)
	tw_max = np.full(event_count, M)
	for item in Events:
		if item.initial_time is not None:
			pi[item.event_id] = item.initial_time
		if item.window_min is not None:
			tw_min[item.event_id] = item.window_min
		if item.window_max is not None:
			tw_max[item.event_id] = item.window_max
	running_time_max = {}
	running_time_min = {}
	dwell_time_max = {}
	dwell_time_min = {}
	rho = np.zeros((event_count, len(T)))
	populate_running_times(
		running_time_file=running_time_file,
		events=Events,
		edges=E_running,
		services=T,
		running_time_frame=running_time_frame,
	)
	populate_dwell_times(
		route_data_file=route_data_file,
		events=Events,
		edges=E_dwell,
		services=T,
	)
	populate_rho(
		existing_schedule_file=existing_schedule_file,
		additional_schedule_file=additional_path,
		events=Events,
		services=T,
		route_graphs=route_graphs,
		filter_schedules_to_services=filter_schedules_to_route_graphs,
	)
	return {
		"route_graphs": route_graphs,
		"Events": Events,
		"V_split": V_split,
		"V_merge": V_merge,
		"V_crossing": V_crossing,
		"V_run_through": V_run_through,
		"V_rt": V_rt,
		"V_departure": V_departure,
		"V_arrival": V_arrival,
		"V_initial": V_initial,
		"V_additional": V_additional,
		"E_dwell": E_dwell,
		"E_running": E_running,
		"E_travel": E_travel,
		"E_headway": E_headway,
		"missing_terminal_platform_nodes": missing_terminal_platform_nodes,
		"train_priorities": train_priorities,
		"route_train_types": route_train_types,
		"startup_travel_times": startup_travel_times,
		"braking_times": braking_times,
		"headway_time_min": headway_time_min,
		"connection_constraints": connection_constraints,
		"I": I,
		"event_times_are_variables": True,
	}




def populate_events(event_definitions):
	"""Create events and split their IDs into initial and additional events.

	``event_definitions`` must contain dictionaries with the fields accepted by
	the :class:`event` constructor: ``event_id``, ``is_initial``,
	``service_id_internal``, ``service_id_external``, ``location_id``, and
	``event_type``.
	"""
	global Events, V_initial, V_additional, N_initial, N_additional

	Events = [
		event(
			event_id=definition["event_id"],
			is_initial=definition["is_initial"],
			service_id_internal=definition["service_id_internal"],
			service_id_external=definition["service_id_external"],
			location_id=definition["location_id"],
			event_type=definition["event_type"],
		)
		for definition in event_definitions
	]
	V_initial = [current_event.event_id for current_event in Events if current_event.is_initial]
	V_additional = [
		current_event.event_id
		for current_event in Events
		if not current_event.is_initial
	]
	N_initial = len(V_initial)
	N_additional = len(V_additional)

	return Events, V_initial, V_additional

def populate_running_times(
	running_time_file=(
		INTERNAL_RUNNING_TIME_DIR / "running_time_between_nodes.parquet"
	),
	events=None,
	edges=None,
	services=None,
	running_time_frame=None,
):
	"""Populate minimum and maximum running times for route edges."""
	global running_time_min, running_time_max
	events = Events if events is None else events
	edges = E_running if edges is None else edges
	services = T if services is None else services
	event_by_id = {item.event_id: item for item in events}
	service_by_route = {
		str(service["external_id"]).strip(): service["internal_id"]
		for service in services
	}
	route_type_by_service = {
		service["internal_id"]: {
			"ic": "intercity",
		}.get(
			str(service["route_type"]).strip().casefold(),
			str(service["route_type"]).strip().casefold(),
		)
		for service in services
	}
	times = {}
	if running_time_frame is None:
		running_time_frame = pd.read_parquet(running_time_file)
	for row in running_time_frame.to_dict("records"):
		try:
			train_id = str(row["Train ID"]).strip()
			origin = int(row["Origin Node"])
			destination = int(row["Destination Node"])
			minimum = float(row["Minimum Running Time (s)"])
		except (KeyError, TypeError, ValueError) as error:
			raise ValueError(
				f"Invalid running-time row: {row!r}"
			) from error
		if not np.isfinite(minimum) or minimum < 0:
			raise ValueError(
				f"Invalid minimum running time {minimum!r}"
			)
		times[(train_id, origin, destination)] = minimum

	running_time_min.clear()
	running_time_max.clear()
	for first_id, second_id in edges:
		first = event_by_id[first_id]
		second = event_by_id[second_id]
		route_id = str(first.route_id).strip()
		service_id = service_by_route.get(route_id)
		if service_id is None:
			continue
		key = (route_id, int(first.location_id), int(second.location_id))
		if key not in times:
			raise KeyError(
				f"No running time for route {route_id!r}, "
				f"nodes {key[1]}->{key[2]}"
			)
		route_type = route_type_by_service[service_id]
		try:
			supplement = RUNNING_TIME_SUPPLEMENT[route_type]
		except KeyError as error:
			raise KeyError(
				f"No running-time supplement for route type {route_type!r}"
			) from error
		running_time_min[(first_id, second_id, service_id)] = (
			times[key] * supplement
		)
		running_time_max[(first_id, second_id, service_id)] = (
			times[key] * RUNNING_TIME_MAX_FACTOR
		)
	return running_time_min, running_time_max


def populate_dwell_times(
	route_data_file=INPUT_ROLLING_STOCK_DIR / "route_data.csv",
	events=None,
	edges=None,
	services=None,
):
	"""Populate minimum and maximum dwell times for station dwell edges."""
	global dwell_time_min, dwell_time_max
	events = Events if events is None else events
	edges = E_dwell if edges is None else edges
	services = T if services is None else services
	route_ids = {
		str(service["external_id"]).strip(): service["internal_id"]
		for service in services
	}
	route_types = {
		str(service["external_id"]).strip(): service.get("route_type")
		for service in services
	}
	with Path(route_data_file).open(
		encoding="utf-8-sig",
		newline="",
	) as handle:
		rows = list(csv.reader(handle))
	if not rows:
		raise ValueError(f"Route data file {route_data_file!r} is empty")
	header = rows[0]
	duration_row = next(
		(
			row for row in rows
			if row and row[0].strip().casefold() == "stop duration (s)"
		),
		None,
	)
	if duration_row is None:
		raise ValueError(
			f"Route data file {route_data_file!r} has no stop-duration row"
		)
	dwell_by_route = {}
	for column, route_id in enumerate(header[1:], start=1):
		if not route_id.strip():
			continue
		try:
			dwell_by_route[str(route_id).strip()] = float(
				duration_row[column]
			)
		except (IndexError, ValueError) as error:
			raise ValueError(
				f"Invalid stop duration for route {route_id!r}"
			) from error

	dwell_time_min.clear()
	dwell_time_max.clear()
	event_by_id = {item.event_id: item for item in events}
	for first_id, second_id in edges:
		route_id = str(event_by_id[first_id].route_id).strip()
		service_id = route_ids.get(route_id)
		if service_id is None:
			continue
		route_type = _route_type_category(
			route_types.get(route_id, "")
		)
		minimum = MINIMUM_DWELL_TIME_BY_ROUTE_TYPE.get(route_type)
		if minimum is None:
			minimum = dwell_by_route.get(route_id)
		if minimum is not None and (
			not np.isfinite(minimum) or minimum < 0
		):
			raise ValueError(
				f"Invalid dwell time {minimum!r} for route {route_id!r}"
			)
		if minimum is not None:
			dwell_time_min[(first_id, second_id, service_id)] = minimum
		dwell_time_max[(first_id, second_id, service_id)] = (
			MAXIMUM_DWELL_TIME_SECONDS
		)
	return dwell_time_min, dwell_time_max


def populate_rho(
	existing_schedule_file=INPUT_SCHEDULES_DIR / "existing_rail_routes.csv",
	additional_schedule_file: str | Path = (
		INPUT_SCHEDULES_DIR / "new_rail_routes.csv"
	),
	events=None,
	services=None,
	route_graphs=None,
	filter_schedules_to_services=False,
):
	"""Populate rho from the station stops in both schedule files."""
	global rho
	events = Events if events is None else events
	services = T if services is None else services
	service_by_route = {
		str(service["external_id"]).strip(): service["internal_id"]
		for service in services
	}
	service_route_ids = set(service_by_route)
	schedule_ids = set()
	for filename in (existing_schedule_file, additional_schedule_file):
		schedule = load_train_schedule(filename)
		if filter_schedules_to_services:
			route_ids = schedule["train_id"].map(
				lambda value: str(value).strip()
			)
			schedule = schedule.loc[
				route_ids.isin(service_route_ids)
			]
		schedule_ids.update(
			str(train_id).strip()
			for train_id in schedule["train_id"]
		)
	missing_routes = schedule_ids - set(service_by_route)
	if missing_routes:
		raise KeyError(
			f"Schedule routes have no train service: {sorted(missing_routes)}"
		)
	stop_locations = {
		service_id: set() for service_id in service_by_route.values()
	}
	if route_graphs is not None:
		def station_key(value):
			return " ".join(str(value).split()).casefold()

		for route_id, service_id in service_by_route.items():
			graph = route_graphs.get(route_id)
			if graph is None:
				try:
					graph = route_graphs.get(int(route_id))
				except (TypeError, ValueError):
					graph = None
			if graph is None:
				continue
			stations = set()
			for schedule_file in (
				existing_schedule_file,
				additional_schedule_file,
			):
				schedule = load_train_schedule(schedule_file)
				if filter_schedules_to_services:
					route_ids = schedule["train_id"].map(
						lambda value: str(value).strip()
					)
					schedule = schedule.loc[
						route_ids.isin(service_route_ids)
					]
				rows = schedule[
					schedule["train_id"].map(lambda value: str(value).strip()) == route_id
				]
				stations.update(station_key(value) for value in rows["station"])
			for graph_node, attributes in graph.nodes(data=True):
				names = set(attributes.get("platform_stations", ()))
				names.add(attributes.get("station"))
				if any(
					name not in (None, "", "None")
					and station_key(name) in stations
					for name in names
				):
					location_id = attributes.get("node_id", graph_node)
					stop_locations[service_id].add(location_id)
	for item in events:
		if item.event_type in {"arrival", "arrive", "departure", "depart"}:
			stop_locations.setdefault(item.service_id_internal, set()).add(
				item.location_id
			)
	rho.fill(0)
	for item in events:
		for service_id, locations in stop_locations.items():
			if item.location_id in locations:
				rho[item.event_id, service_id] = 1
	return rho


def build_event_key_mappings(events=None):
	"""Build the bidirectional semantic-key/index mapping for events."""
	global event_keys, event_key_to_index, index_to_event_key

	if events is None:
		events = Events
	keys = tuple(item.event_key for item in events)
	if len(set(keys)) != len(keys):
		raise ValueError("Event keys must be unique")
	event_keys = keys
	event_key_to_index = {
		key: index for index, key in enumerate(event_keys)
	}
	index_to_event_key = {
		index: key for index, key in enumerate(event_keys)
	}
	return event_key_to_index, index_to_event_key


def event_index(key: EventKey) -> int:
	"""Return the dense NumPy index for an event key."""
	try:
		return event_key_to_index[key]
	except KeyError as error:
		raise KeyError(f"Unknown event key {key!r}") from error


def event_key(index: int) -> EventKey:
	"""Return the semantic event key for a dense NumPy index."""
	try:
		return index_to_event_key[index]
	except KeyError as error:
		raise KeyError(f"Unknown event index {index!r}") from error


def validate_solution_event_order(
	model,
	x,
	events=None,
	route_graphs=None,
):
	"""Check that solved event times follow each route's directed node order."""
	if model.SolCount <= 0:
		raise ValueError("Cannot validate event order because no solution exists")
	events = Events if events is None else events
	route_graphs = {} if route_graphs is None else route_graphs
	events_by_route_and_visit = {}
	events_by_route_and_node = {}
	for item in events:
		route_id = str(item.route_id).strip()
		if item.visit_index is not None:
			events_by_route_and_visit.setdefault(
				(route_id, int(item.visit_index)),
				[],
			).append(item)
		else:
			events_by_route_and_node.setdefault(
				(route_id, int(item.location_id)),
				[],
			).append(item)

	def movement_events(node_events, event_type_groups):
		for event_types in event_type_groups:
			matching_events = [
				item for item in node_events
				if item.event_type in event_types
			]
			if matching_events:
				return matching_events
		return []

	incoming_event_types = (
		{"arrive", "arrival"},
		{"run_through", "pass_through"},
		{"route_node"},
	)
	outgoing_event_types = (
		{"depart", "departure"},
		{"run_through", "pass_through"},
		{"route_node"},
	)

	violations = []
	for route_id, graph in route_graphs.items():
		route_key = str(route_id).strip()
		route_nodes = [
			int(node_id)
			for node_id in graph.graph.get("route_node_ids", ())
		]
		if not route_nodes:
			continue
		incoming_times = {}
		outgoing_times = {}
		for visit_index, node_id in enumerate(route_nodes):
			visit_events = events_by_route_and_visit.get(
				(route_key, visit_index),
				[],
			)
			if not visit_events:
				visit_events = events_by_route_and_node.get(
					(route_key, node_id),
					[],
				)
			incoming_visit_events = movement_events(
				visit_events,
				incoming_event_types,
			)
			outgoing_visit_events = movement_events(
				visit_events,
				outgoing_event_types,
			)
			if not incoming_visit_events or not outgoing_visit_events:
				violations.append({
					"route_id": route_key,
					"reason": "missing route event",
					"node": node_id,
					"visit_index": visit_index,
				})
				continue
			incoming_times[visit_index] = [
				(float(x[item.event_key].X), item.event_id, item.event_type)
				for item in incoming_visit_events
			]
			outgoing_times[visit_index] = [
				(float(x[item.event_key].X), item.event_id, item.event_type)
				for item in outgoing_visit_events
			]

		for first_visit_index, second_visit_index in zip(
			range(len(route_nodes) - 1),
			range(1, len(route_nodes)),
		):
			first_times = outgoing_times.get(first_visit_index)
			second_times = incoming_times.get(second_visit_index)
			if not first_times or not second_times:
				continue
			first_time = max(first_times)
			second_time = min(second_times)
			if first_time[0] > second_time[0]:
				violations.append({
					"route_id": route_key,
					"reason": "event order violation",
					"first_node": route_nodes[first_visit_index],
					"first_visit_index": first_visit_index,
					"first_event": first_time,
					"second_node": route_nodes[second_visit_index],
					"second_visit_index": second_visit_index,
					"second_event": second_time,
				})

	if violations:
		details = []
		for violation in violations[:20]:
			if violation["reason"] == "missing route event":
				details.append(
					f"route {violation['route_id']}: missing node "
					f"{violation['node']} visit "
					f"{violation['visit_index']}"
				)
			else:
				details.append(
					f"route {violation['route_id']}: node "
					f"{violation['first_node']} visit "
					f"{violation['first_visit_index']} event "
					f"{violation['first_event'][1]} at "
					f"{violation['first_event'][0]:.3f} occurs after node "
					f"{violation['second_node']} visit "
					f"{violation['second_visit_index']} event "
					f"{violation['second_event'][1]} at "
					f"{violation['second_event'][0]:.3f}"
				)
		raise RuntimeError(
			f"Solution event-order check found {len(violations)} violation(s): "
			+ "; ".join(details)
		)
	return True


def build_train_schedule_output(
	model,
	x,
	events=None,
	route_graphs=None,
	event_ids=None,
):
	"""Build a station-only schedule report from the solved event-time variables."""
	if model.SolCount <= 0:
		raise ValueError("Cannot build a schedule report because no solution exists")
	if events is None:
		events = Events
	if route_graphs is None:
		route_graphs = {}
	event_id_filter = None if event_ids is None else set(event_ids)

	def route_graph(route_id):
		graph = route_graphs.get(route_id)
		if graph is None:
			graph = route_graphs.get(str(route_id).strip())
		if graph is None:
			try:
				graph = route_graphs.get(int(route_id))
			except (TypeError, ValueError):
				graph = None
		return graph

	def station_label(route_id, location_id, endpoint_type="station"):
		if endpoint_type == "node":
			return str(location_id)
		graph = route_graph(route_id)
		if graph is not None:
			for node, attributes in graph.nodes(data=True):
				if attributes.get("node_id", node) != location_id:
					continue
				names = set(attributes.get("platform_stations", ()))
				station = attributes.get("station")
				if station not in (None, "", "None"):
					names.add(station)
				names = sorted(str(name) for name in names if name not in (None, ""))
				if names:
					return " / ".join(names)
		return str(location_id)

	def route_position(route_id, location_id, visit_index=None):
		if visit_index is not None:
			return (0, int(visit_index))
		graph = route_graph(route_id)
		if graph is None:
			return (1, 0)
		route_node_ids = graph.graph.get("route_node_ids", ())
		try:
			return (0, route_node_ids.index(location_id))
		except ValueError:
			return (1, 0)

	def format_time(seconds):
		whole_seconds = int(round(seconds))
		hours, remainder = divmod(whole_seconds, 3600)
		minutes, seconds_part = divmod(remainder, 60)
		return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"

	def format_duration(seconds):
		if pd.isna(seconds):
			return ""
		sign = "-" if seconds < 0 else ""
		return f"{sign}{format_time(abs(seconds))}"

	def event_window(array, event_id, service_id):
		values = np.asarray(array)
		if values.ndim == 1:
			return values[event_id]
		return values[event_id, service_id]

	station_events = [
		item for item in events
		if (
			event_id_filter is None
			or item.event_id in event_id_filter
		)
		and item.event_type in {
			"arrival",
			"arrive",
			"departure",
			"depart",
			"pass_through",
		}
	]
	if not station_events and event_id_filter is None:
		route_node_events = {
			(str(item.route_id), item.location_id): item
			for item in events
			if item.event_type == "route_node"
		}
		schedule_files = (
			INPUT_SCHEDULES_DIR / "existing_rail_routes.csv",
			INPUT_SCHEDULES_DIR / "additional_rail_routes.csv",
			INPUT_SCHEDULES_DIR / "new_rail_routes_full.csv",
			INPUT_SCHEDULES_DIR / "new_rail_routes.csv",
		)
		scheduled_rows = []
		for schedule_file in schedule_files:
			if Path(schedule_file).exists():
				scheduled_rows.append(load_train_schedule(schedule_file))
				if schedule_file != (
					INPUT_SCHEDULES_DIR / "existing_rail_routes.csv"
				):
					break
		for schedule_index, schedule in enumerate(scheduled_rows):
			for row in schedule.itertuples():
				graph = route_graph(row.train_id)
				if row.event.casefold() in {
					"pass through",
					"pass_through",
					"run_through",
				}:
					node_id_value = _pass_through_node_for_row(graph, row)
					item = next(
						(
							item for item in events
							if str(item.route_id).strip()
							== str(row.train_id).strip()
							and item.location_id == node_id_value
							and item.event_type == "pass_through"
						),
						None,
					)
					if item is None:
						raise ValueError(
							f"No pass-through event exists for train "
							f"{row.train_id!r} at {row.station!r}"
						)
					station_events.append({
						"event": "pass_through",
						"event_id": item.event_id,
						"location_id": item.location_id,
						"route_id": item.route_id,
						"service_id_external": item.service_id_external,
						"event_key": item.event_key,
						"is_initial": schedule_index == 0,
						"service_id_internal": item.service_id_internal,
						"endpoint_type": "station",
						"original_time": (
							row.time
							if schedule_index == 0 and not pd.isna(row.time)
							else None
						),
						"window_min": (
							row.earliest_time
							if schedule_index == 0
							and not pd.isna(row.earliest_time)
							else None
						),
						"window_max": (
							row.latest_time
							if schedule_index == 0
							and not pd.isna(row.latest_time)
							else None
						),
					})
					continue
				if row.endpoint_type == "node":
					node_id_value = row.node_id
					if node_id_value not in graph.graph.get(
						"route_node_ids",
						(),
					):
						continue
					item = route_node_events.get(
						(str(row.train_id), node_id_value)
					)
					if item is None:
						continue
					station_events.append({
						"event": (
							"arrival"
							if row.event.casefold() in {"arrive", "arrival"}
							else "departure"
						),
						"event_id": item.event_id,
						"location_id": item.location_id,
						"route_id": item.route_id,
						"service_id_external": item.service_id_external,
						"event_key": item.event_key,
						"is_initial": schedule_index == 0,
						"service_id_internal": item.service_id_internal,
						"endpoint_type": "node",
						"original_time": (
							row.time if schedule_index == 0 else None
						),
						"window_min": (
							row.earliest_time if schedule_index == 0 else None
						),
						"window_max": (
							row.latest_time if schedule_index == 0 else None
						),
					})
					continue
				station_key = " ".join(str(row.station).split()).casefold()
				candidates = []
				for node_id in graph.graph.get("route_node_ids", ()):
						node = next(
							(
								node
								for node, attributes in graph.nodes(data=True)
								if attributes.get("node_id", node) == node_id
							),
							None,
						)
						if node is None:
							continue
						attributes = graph.nodes[node]
						names = set(attributes.get("platform_stations", ()))
						names.add(attributes.get("station"))
						retained_value = attributes.get("retained_for", ())
						retained = {
							marker.strip()
							for marker in retained_value.split(",")
						} if isinstance(retained_value, str) else set(retained_value)
						if (
							not retained & {"platform_edge", "platform_end"}
							or not any(
								name not in (None, "", "None")
								and " ".join(str(name).split()).casefold()
								== station_key
								for name in names
							)
						):
							continue
						candidates.append(node_id)
				if len(candidates) < 2:
						continue
				item = route_node_events.get(
						(str(row.train_id), candidates[1])
				)
				if item is not None:
						station_events.append(
							{
								"event": (
									"arrival"
									if row.event.casefold() in {"arrive", "arrival"}
									else "departure"
								),
								"event_id": item.event_id,
								"location_id": item.location_id,
								"route_id": item.route_id,
								"service_id_external": item.service_id_external,
								"event_key": item.event_key,
								"is_initial": schedule_index == 0,
								"service_id_internal": item.service_id_internal,
								"original_time": (
									row.time if schedule_index == 0 else None
								),
								"window_min": (
									row.earliest_time
									if schedule_index == 0
									else None
								),
								"window_max": (
									row.latest_time
									if schedule_index == 0
									else None
								),
							}
						)
	rows = []
	for item in station_events:
		event_type = item.event_type if hasattr(item, "event_type") else item["event"]
		event_id = item.event_id if hasattr(item, "event_id") else item["event_id"]
		event_key_value = (
			item.event_key if hasattr(item, "event_key") else event_key(event_id)
		)
		time_value = float(x[event_key_value].X)
		original_time = (
			item.initial_time
			if hasattr(item, "initial_time")
			else item.get("original_time")
		)
		is_initial = (
			item.is_initial
			if hasattr(item, "is_initial")
			else item.get("is_initial", False)
		)
		service_id = (
			item.service_id_internal
			if hasattr(item, "service_id_internal")
			else item.get("service_id_internal")
		)
		visit_index = (
			item.visit_index
			if hasattr(item, "visit_index")
			else item.get("visit_index")
		)
		if is_initial and original_time is not None:
			window_min = original_time - MAX_DEVIATION
			window_max = original_time + MAX_DEVIATION
		elif not is_initial and service_id is not None:
			window_min = event_window(tw_min, event_id, service_id)
			window_max = event_window(tw_max, event_id, service_id)
		else:
			window_min = None
			window_max = None
		rows.append({
			"train": str(
				item.service_id_external
				if hasattr(item, "service_id_external")
				else item["service_id_external"]
			),
			"route_id": item.route_id if hasattr(item, "route_id") else item["route_id"],
			"event": (
				"arrival"
				if event_type in {"arrival", "arrive"}
				else "pass_through"
				if event_type in {"run_through", "pass_through"}
				else "departure"
			),
			"station": station_label(
				item.route_id if hasattr(item, "route_id") else item["route_id"],
				item.location_id if hasattr(item, "location_id") else item["location_id"],
				item.endpoint_type
				if hasattr(item, "endpoint_type")
				else item.get("endpoint_type", "station"),
			),
			"location_id": (
				item.location_id if hasattr(item, "location_id")
				else item["location_id"]
			),
			"time_seconds": time_value,
			"original_time_seconds": original_time,
			"window_min_seconds": window_min,
			"window_max_seconds": window_max,
			"event_id": event_id,
			"service_id_internal": service_id,
			"visit_index": visit_index,
		})

	def route_sort_key(route_id):
		try:
			return (0, int(route_id))
		except (TypeError, ValueError):
			return (1, str(route_id))

	rows.sort(key=lambda row: (
		route_sort_key(row["route_id"]),
		route_position(
			row["route_id"],
			row["location_id"],
			row["visit_index"],
		),
		row["event_id"],
	))
	minimum_edges_by_route = {}
	for first_id, second_id in E_running:
		first = events[first_id]
		second = events[second_id]
		if first.route_id != second.route_id:
			continue
		minimum = running_time_min.get(
			(first_id, second_id, first.service_id_internal),
			-M,
		)
		minimum_edges_by_route.setdefault(
			(str(first.route_id), first.service_id_internal),
			[],
		).append((
			first.visit_index,
			second.visit_index,
			minimum,
		))

	def minimum_travel_time(
		route_id,
		service_id,
		origin_visit_index,
		destination_visit_index,
	):
		edges = minimum_edges_by_route.get(
			(str(route_id), service_id),
			(),
		)
		total = 0.0
		started = False
		for edge_origin, edge_destination, minimum in edges:
			if not started:
				if edge_origin != origin_visit_index:
					continue
				started = True
			if not np.isfinite(minimum) or minimum < 0:
				return np.nan
			total += minimum
			if edge_destination == destination_visit_index:
				return total
		return np.nan

	last_departure = {}
	last_arrival = {}
	last_scheduled_departure = {}
	cumulative_scheduled_travel_time = {}
	for row in rows:
		route_id = row["route_id"]
		if row["event"] == "departure":
			arrival = last_arrival.get(route_id)
			last_departure[route_id] = row
			last_scheduled_departure[route_id] = row
			if (
				arrival is not None
				and arrival["visit_index"] == row["visit_index"]
			):
				row["travel_time_seconds"] = (
					row["time_seconds"] - arrival["time_seconds"]
				)
			else:
				row["travel_time_seconds"] = np.nan
			row["minimum_travel_time_seconds"] = np.nan
			cumulative_scheduled_travel_time.setdefault(route_id, 0.0)
			row["cumulative_scheduled_travel_time_seconds"] = (
				cumulative_scheduled_travel_time[route_id]
			)
			continue
		departure = last_departure.get(route_id)
		if departure is None or (
			departure["visit_index"] == row["visit_index"]
		):
			row["travel_time_seconds"] = np.nan
			row["minimum_travel_time_seconds"] = np.nan
		else:
			row["travel_time_seconds"] = (
				row["time_seconds"] - departure["time_seconds"]
			)
			row["minimum_travel_time_seconds"] = minimum_travel_time(
				route_id,
				row["service_id_internal"],
				departure["visit_index"],
				row["visit_index"],
			)
		if row["event"] == "pass_through":
			row["cumulative_scheduled_travel_time_seconds"] = (
				cumulative_scheduled_travel_time.get(route_id, np.nan)
			)
			continue
		last_arrival[route_id] = row
		scheduled_departure = last_scheduled_departure.get(route_id)
		if (
			scheduled_departure is not None
			and row["original_time_seconds"] is not None
			and scheduled_departure["original_time_seconds"] is not None
		):
			cumulative_scheduled_travel_time[route_id] = (
				cumulative_scheduled_travel_time.get(route_id, 0.0)
				+ row["original_time_seconds"]
				- scheduled_departure["original_time_seconds"]
			)
		row["cumulative_scheduled_travel_time_seconds"] = (
			cumulative_scheduled_travel_time.get(route_id, np.nan)
		)

	cumulative_travel_time = {}
	for row in rows:
		route_id = row["route_id"]
		previous = cumulative_travel_time.get(route_id, 0.0)
		if not pd.isna(
			row["travel_time_seconds"]
		):
			previous += row["travel_time_seconds"]
		cumulative_travel_time[route_id] = previous
		row["cumulative_travel_time_seconds"] = previous

	schedule = pd.DataFrame(rows)
	if schedule.empty:
		return pd.DataFrame(columns=[
			"train", "event", "station", "time", "change_from_original",
			"travel_time", "minimum_travel_time", "cumulative_travel_time",
			"cumulative_scheduled_travel_time",
			"minimum_time_window", "maximum_time_window",
		])
	schedule["time"] = schedule["time_seconds"].map(format_time)
	schedule["change_from_original"] = schedule.apply(
		lambda row: format_duration(
			row["time_seconds"] - row["original_time_seconds"]
		)
		if not pd.isna(row["original_time_seconds"])
		else "",
		axis=1,
	)
	schedule["travel_time"] = schedule["travel_time_seconds"].map(
		format_duration
	)
	schedule["minimum_travel_time"] = schedule[
		"minimum_travel_time_seconds"
	].map(format_duration)
	schedule["cumulative_travel_time"] = schedule[
		"cumulative_travel_time_seconds"
	].map(
		format_duration
	)
	schedule["cumulative_scheduled_travel_time"] = schedule[
		"cumulative_scheduled_travel_time_seconds"
	].map(
		format_duration
	)
	schedule["minimum_time_window"] = schedule["window_min_seconds"].map(
		lambda value: "" if pd.isna(value) else format_time(value)
	)
	schedule["maximum_time_window"] = schedule["window_max_seconds"].map(
		lambda value: "" if pd.isna(value) else format_time(value)
	)
	return schedule[[
		"train",
		"event",
		"station",
		"time",
		"change_from_original",
		"travel_time",
		"minimum_travel_time",
		"cumulative_travel_time",
		"cumulative_scheduled_travel_time",
		"minimum_time_window",
		"maximum_time_window",
	]]


def _horizontal_train_schedule(schedule):
	"""Build the horizontally separated train-block schedule representation."""
	block_columns = [
		"event",
		"station",
		"time",
		"change_from_original",
		"travel_time",
		"minimum_travel_time",
		"cumulative_travel_time",
		"cumulative_scheduled_travel_time",
		"minimum_time_window",
		"maximum_time_window",
	]
	blocks = []
	for train, train_schedule in schedule.groupby("train", sort=False):
		block = train_schedule[block_columns].copy()
		block.columns = [
			"Event",
			"Station",
			"Time",
			"Change from original",
			"Travel time",
			"Minimum travel time",
			"Cumulative travel time",
			"Cumulative scheduled travel time",
			"Minimum time window",
			"Maximum time window",
		]
		block.loc[-1] = [
			f"Train {train}",
			"",
			"",
			"",
			"",
			"",
			"",
			"",
			"",
			"",
		]
		block.index = block.index + 1
		block = block.sort_index()
		blocks.append(block.reset_index(drop=True))

	if not blocks:
		output = pd.DataFrame(columns=[
			"Event",
			"Station",
			"Time",
			"Change from original",
			"Travel time",
			"Minimum travel time",
			"Cumulative travel time",
			"Cumulative scheduled travel time",
			"Minimum time window",
			"Maximum time window",
		])
	else:
		output_blocks = []
		for index, block in enumerate(blocks):
			output_blocks.append(block)
			if index < len(blocks) - 1:
				output_blocks.append(pd.DataFrame({"": [""] * len(block)}))
		output = pd.concat(output_blocks, axis=1)

	return output


def export_train_schedule_csv(
	schedule,
	output_file=None,
):
	"""Export the schedule in the human-readable, horizontally separated format."""
	if output_file is None:
		raise ValueError(
			"An explicit output path is required for the schedule CSV"
		)
	output = _horizontal_train_schedule(schedule)
	ensure_parent_directory(output_file)
	output.to_csv(output_file, index=False)
	return Path(output_file)


def export_train_schedule_parquet(
	schedule,
	output_file=None,
):
	"""Export the schedule in a normalized format suitable for Parquet."""
	if output_file is None:
		raise ValueError(
			"An explicit output path is required for the schedule Parquet"
		)
	columns = [
		"train",
		"event",
		"station",
		"time",
		"change_from_original",
		"travel_time",
		"minimum_travel_time",
		"cumulative_travel_time",
		"cumulative_scheduled_travel_time",
		"minimum_time_window",
		"maximum_time_window",
	]
	output = schedule.reindex(columns=columns).copy()
	ensure_parent_directory(output_file)
	output.to_parquet(output_file, index=False)
	return Path(output_file)


def export_train_event_times_parquet(
	events=None,
	x=None,
	route_graphs=None,
	output_file=None,
):
	"""Export every solved event time for every train in long format."""
	if output_file is None:
		raise ValueError(
			"An explicit output path is required for train event times"
		)
	events = Events if events is None else events
	if x is None:
		raise ValueError("Solved event-time variables are required")
	route_graphs = {} if route_graphs is None else route_graphs

	def station_label(route_id, location_id):
		graph = route_graphs.get(route_id)
		if graph is None:
			graph = route_graphs.get(str(route_id).strip())
		if graph is None:
			try:
				graph = route_graphs.get(int(route_id))
			except (TypeError, ValueError):
				graph = None
		if graph is not None:
			for node, attributes in graph.nodes(data=True):
				if attributes.get("node_id", node) != location_id:
					continue
				names = set(attributes.get("platform_stations", ()))
				station = attributes.get("station")
				if station not in (None, "", "None"):
					names.add(station)
				names = sorted(str(name) for name in names if name)
				if names:
					return " / ".join(names)
		return str(location_id)

	def format_time(seconds):
		whole_seconds = int(round(seconds))
		hours, remainder = divmod(whole_seconds, 3600)
		minutes, seconds_part = divmod(remainder, 60)
		return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"

	rows = []
	for item in events:
		event_key_value = item.event_key
		rows.append({
			"train": str(item.service_id_external),
			"route_id": item.route_id,
			"event_id": item.event_id,
			"event_type": item.event_type,
			"location_id": item.location_id,
			"station": station_label(item.route_id, item.location_id),
			"time": format_time(x[event_key_value].X),
			"time_seconds": float(x[event_key_value].X),
			"original_time": (
				"" if item.initial_time is None
				else format_time(item.initial_time)
			),
		})

	output = pd.DataFrame(rows, columns=[
		"train",
		"route_id",
		"event_id",
		"event_type",
		"location_id",
		"station",
		"time",
		"time_seconds",
		"original_time",
	])
	ensure_parent_directory(output_file)
	output.to_parquet(output_file, index=False)
	return Path(output_file)


def export_minimum_headways_parquet(
	events=None,
	headway_edges=None,
	headway_time_minimums=None,
	output_file=None,
):
	"""Export every calculated minimum headway between train event pairs."""
	if output_file is None:
		raise ValueError(
			"An explicit output path is required for minimum headways"
		)
	events = Events if events is None else events
	headway_edges = E_headway if headway_edges is None else headway_edges
	headway_time_minimums = (
		headway_time_min
		if headway_time_minimums is None
		else headway_time_minimums
	)

	def format_time(value):
		if value is None or pd.isna(value):
			return ""
		whole_seconds = int(round(value))
		hours, remainder = divmod(whole_seconds, 3600)
		minutes, seconds = divmod(remainder, 60)
		return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

	rows = []
	for departure_id, arrival_id in headway_edges:
		minimum = headway_time_minimums.get(
			(departure_id, arrival_id),
			-M,
		)
		if not np.isfinite(minimum) or minimum < 0:
			continue
		departure = events[departure_id]
		arrival = events[arrival_id]
		rows.append({
			"departure_train": str(departure.service_id_external),
			"arrival_train": str(arrival.service_id_external),
			"location_id": departure.location_id,
			"departure_event_id": departure_id,
			"arrival_event_id": arrival_id,
			"departure_event": departure.event_type,
			"arrival_event": arrival.event_type,
			"departure_time": format_time(departure.initial_time),
			"arrival_time": format_time(arrival.initial_time),
			"minimum_headway_seconds": minimum,
			"minimum_headway": format_time(minimum),
		})
		reverse_minimum = headway_time_minimums.get(
			(arrival_id, departure_id),
			-M,
		)
		if np.isfinite(reverse_minimum) and reverse_minimum >= 0:
			rows.append({
				"departure_train": str(arrival.service_id_external),
				"arrival_train": str(departure.service_id_external),
				"location_id": arrival.location_id,
				"departure_event_id": arrival_id,
				"arrival_event_id": departure_id,
				"departure_event": arrival.event_type,
				"arrival_event": departure.event_type,
				"departure_time": format_time(arrival.initial_time),
				"arrival_time": format_time(departure.initial_time),
				"minimum_headway_seconds": reverse_minimum,
				"minimum_headway": format_time(reverse_minimum),
			})

	output = pd.DataFrame(rows, columns=[
		"departure_train",
		"arrival_train",
		"location_id",
		"departure_event_id",
		"arrival_event_id",
		"departure_event",
		"arrival_event",
		"departure_time",
		"arrival_time",
		"minimum_headway_seconds",
		"minimum_headway",
	])
	ensure_parent_directory(output_file)
	output.to_parquet(output_file, index=False)
	return Path(output_file)


def optimization_output_files(route_graph_file, run_timestamp=None):
	"""Return unique genetic optimizer paths labelled by case study and run."""
	route_graph_stem = Path(route_graph_file).stem
	case_study_prefix = DEFAULT_ROUTE_GRAPH_FILE.stem
	if route_graph_stem == case_study_prefix:
		case_study_name = "standard"
	elif route_graph_stem.startswith(f"{case_study_prefix}_"):
		case_study_name = route_graph_stem[len(case_study_prefix) + 1:]
	else:
		case_study_name = route_graph_stem
	case_study_name = re.sub(
		r"[^A-Za-z0-9_-]+",
		"_",
		case_study_name,
	).strip("_")
	if not case_study_name:
		raise ValueError(
			f"Could not derive a case-study name from {route_graph_file!r}"
		)
	run_timestamp = (
		datetime.now() if run_timestamp is None else run_timestamp
	)
	timestamp_label = run_timestamp.strftime("%Y%m%d_%H%M%S_%f")
	base_label = f"{case_study_name}_genetic_{timestamp_label}"
	output_directories = {
		"schedule_csv": OUTPUT_OPTIMIZATION_DIR,
		"schedule_parquet": INTERNAL_OPTIMIZATION_DIR,
		"event_times": INTERNAL_SCHEDULES_DIR,
		"minimum_headways": INTERNAL_OPTIMIZATION_DIR,
		"infeasible_model": OUTPUT_OPTIMIZATION_DIR,
	}
	output_names = {
		"schedule_csv": "train_schedule",
		"schedule_parquet": "train_schedule",
		"event_times": "train_event_times",
		"minimum_headways": "minimum_headways",
		"infeasible_model": "Train_Optimization_infeasible",
	}
	output_extensions = {
		"schedule_csv": ".csv",
		"schedule_parquet": ".parquet",
		"event_times": ".parquet",
		"minimum_headways": ".parquet",
		"infeasible_model": ".ilp",
	}
	run_index = 1
	while True:
		run_label = base_label
		if run_index > 1:
			run_label = f"{base_label}_{run_index}"
		output_files = {
			key: output_directories[key] / (
				f"{output_names[key]}_{run_label}"
				f"{output_extensions[key]}"
			)
			for key in output_directories
		}
		if not any(path.exists() for path in output_files.values()):
			return output_files
		run_index += 1


def load_initial_event_times(event_times_file, events):
	"""Load a prior event-time export after validating its event identities."""
	frame = pd.read_parquet(event_times_file)
	required_columns = {
		"event_id",
		"route_id",
		"event_type",
		"location_id",
	}
	missing_columns = required_columns - set(frame.columns)
	if missing_columns:
		raise ValueError(
			"Initial event-time file is missing columns: "
			+ ", ".join(sorted(missing_columns))
		)
	time_column = (
		"time_seconds" if "time_seconds" in frame.columns else "time"
	)
	if time_column not in frame.columns:
		raise ValueError(
			"Initial event-time file must include 'time' or 'time_seconds'"
		)
	frame = frame.copy()
	frame["event_id"] = pd.to_numeric(
		frame["event_id"],
		errors="raise",
	).astype(int)
	if frame["event_id"].duplicated().any():
		raise ValueError("Initial event-time file contains duplicate event IDs")
	rows_by_id = frame.set_index("event_id")
	events_by_id = {int(item.event_id): item for item in events}
	if set(rows_by_id.index) != set(events_by_id):
		raise ValueError(
			"Initial event-time file must contain exactly the current event IDs"
		)

	initial_event_times = {}
	for event_id, item in events_by_id.items():
		row = rows_by_id.loc[event_id]
		if (
			str(row["route_id"]) != str(item.route_id)
			or str(row["event_type"]) != str(item.event_type)
			or int(row["location_id"]) != int(item.location_id)
		):
			raise ValueError(
				f"Initial event-time identity does not match event {event_id}"
			)
		time_value = row[time_column]
		if time_column == "time_seconds":
			time_value = float(time_value)
			if not np.isfinite(time_value) or time_value < 0:
				raise ValueError(
					f"Invalid initial time for event {event_id}: {time_value!r}"
				)
			initial_event_times[event_id] = time_value
		else:
			initial_event_times[event_id] = schedule_seconds(time_value)
	return initial_event_times


class _GeneticVariable:
	def __init__(self, value):
		self.X = float(value)


class _GeneticSolution:
	def __init__(
		self,
		values,
		feasible,
		objective,
		violation,
		lower_bound=None,
	):
		self.SolCount = int(feasible)
		self.values = values
		self.ObjVal = float(objective)
		self.ConstraintViolation = float(violation)
		self.LowerBound = lower_bound
		self.AbsoluteGap = None
		self.OptimalityGap = None
		self.Sequence = ()
		self.EvaluatedCandidates = 0
		self.FeasibleCandidates = 0
		if self.SolCount > 0 and lower_bound is not None:
			self.AbsoluteGap = max(0.0, self.ObjVal - lower_bound)
			if abs(self.ObjVal) > 1e-12:
				self.OptimalityGap = self.AbsoluteGap / abs(self.ObjVal)
			elif self.AbsoluteGap <= 1e-12:
				self.OptimalityGap = 0.0


def _roulette_selection_weights(results, infeasible_weight_fraction=0.1):
	"""Return minimization weights while keeping infeasible chromosomes selectable."""
	feasible_costs = [result[0] for result in results if result is not None]
	if not feasible_costs:
		return np.ones(len(results), dtype=float)
	best_cost = min(feasible_costs)
	cost_scale = max(
		max(feasible_costs) - best_cost,
		abs(best_cost) * 0.01,
		1.0,
	)
	feasible_weights = [
		1.0 / (1.0 + (result[0] - best_cost) / cost_scale)
		for result in results
		if result is not None
	]
	# Infeasible candidates have no LP objective, but retain a small chance of
	# reproduction so the population can continue exploring new permutations.
	infeasible_weight = (
		min(feasible_weights) * infeasible_weight_fraction
	)
	return np.asarray([
		infeasible_weight if result is None
		else 1.0 / (1.0 + (result[0] - best_cost) / cost_scale)
		for result in results
	])


def genetic_optimize_sequence_model(
	model,
	variables,
	event_key_values,
	events,
	train_services,
	reference_event_times,
	population_size=100,
	generations=1000,
	crossover_rate=0.65,
	mutation_rate=0.05,
	seed=None,
	progress_interval=10,
	initial_sequence=None,
	priority_biased_initialization=False,
	time_limit=3600.0,
):
	"""Optimize independent event-order permutations for each conflict platform.

	A chromosome maps each platform location to an ordered list of event IDs;
	each event represents one train service's visit to that platform. This keeps
	arrival/departure events and repeated visits distinct. Headway variables are
	set directly from positions in their platform's order, allowing different
orders at different platforms and therefore allowing trains to pass one
	another. Order-preserving crossover and swap mutation operate per platform;
	a repair step restores each train's own event chronology after variation.

	Each chromosome is scored by solving the original timetable LP with its
	headway orders fixed. The LP objective is the fitness for feasible schedules;
	infeasible candidates have no objective value and receive a small roulette
	weight to preserve exploration.
	"""
	if population_size < 2:
		raise ValueError("population_size must be at least 2")
	if generations < 1:
		raise ValueError("generations must be at least 1")
	if not 0 <= crossover_rate <= 1:
		raise ValueError("crossover_rate must be between 0 and 1")
	if not 0 <= mutation_rate <= 1:
		raise ValueError("mutation_rate must be between 0 and 1")
	if progress_interval < 1:
		raise ValueError("progress_interval must be at least 1")
	if time_limit is not None and time_limit <= 0:
		raise ValueError("time_limit must be positive or None")

	model.update()
	event_key_values = tuple(event_key_values)
	train_services = tuple(train_services)
	service_ids = tuple(
		service["internal_id"]
		for service in train_services
	)
	if len(set(service_ids)) != len(service_ids):
		raise ValueError("Train service IDs must be unique")
	if not service_ids:
		raise ValueError("At least one train service is required")
	if set(reference_event_times) != {key[0] for key in event_key_values}:
		raise ValueError(
			"Reference event times must contain exactly the optimized events"
		)

	events_by_id = {int(item.event_id): item for item in events}
	if set(events_by_id) != {key[0] for key in event_key_values}:
		raise ValueError("Events must match the optimized event keys")
	ordering_variables = variables["a"]
	ordering_keys = tuple(ordering_variables)
	shared_segment_links = variables.get(
		"shared_segment_headway_links",
		(),
	)
	platform_events = defaultdict(set)
	ordering_events = {}
	# Each gene is an event visit at a physical platform. A service may appear
	# more than once when it returns to the same platform, and arrival/departure
	# events remain distinct so their order can interleave with other trains.
	for pair in ordering_keys:
		first_event = events_by_id[event_key_values[pair[0]][0]]
		second_event = events_by_id[event_key_values[pair[1]][0]]
		if first_event.location_id != second_event.location_id:
			raise ValueError(
				f"Headway pair {pair!r} spans different platform locations"
			)
		platform = first_event.location_id
		platform_events[platform].update((
			first_event.event_id,
			second_event.event_id,
		))
		ordering_events[pair] = (
			platform,
			first_event.event_id,
			second_event.event_id,
		)
	platform_keys = tuple(sorted(
		platform_events,
		key=lambda platform: (type(platform).__name__, str(platform)),
	))
	platform_reference_order = {
		platform: tuple(sorted(
			event_ids,
			key=lambda event_id: (
				float(reference_event_times[event_id]),
				events_by_id[event_id].service_id_internal,
				event_id,
			),
		))
		for platform, event_ids in platform_events.items()
	}
	if initial_sequence is not None:
		if set(initial_sequence) != set(platform_keys):
			raise ValueError(
				"Initial chromosome must contain exactly the conflict platforms"
			)
		for platform in platform_keys:
			if (
				len(initial_sequence[platform])
				!= len(platform_reference_order[platform])
				or set(initial_sequence[platform])
				!= set(platform_reference_order[platform])
			):
				raise ValueError(
					f"Initial event ordering is not a permutation at platform "
					f"{platform!r}"
				)
	for variable in ordering_variables.values():
		variable.VType = GRB.CONTINUOUS
		variable.LB = 0.0
		variable.UB = 1.0
	model.Params.OutputFlag = 0
	model.Params.Method = 1
	model.update()

	rng = np.random.default_rng(seed)
	# Convert each platform's event permutation into pairwise headway flags.
	def order_values_for_sequence(chromosome):
		ranks = {
			platform: {
				event_id: position
				for position, event_id in enumerate(chromosome[platform])
			}
			for platform in platform_keys
		}
		values = {}
		for pair, (platform, first_event_id, second_event_id) in (
			ordering_events.items()
		):
			values[pair] = int(
				ranks[platform][first_event_id]
				< ranks[platform][second_event_id]
			)
		return values

	def solve_chromosome(sequence, deadline):
		if deadline is not None:
			remaining = deadline - perf_counter()
			if remaining <= 0:
				return None
			model.Params.TimeLimit = remaining
		order_values = order_values_for_sequence(sequence)
		for pair, variable in ordering_variables.items():
			value = float(order_values[pair])
			variable.LB = value
			variable.UB = value
		model.update()
		model.optimize()
		if (
			model.Status not in {GRB.OPTIMAL, GRB.SUBOPTIMAL, GRB.TIME_LIMIT}
			or model.SolCount <= 0
		):
			return None
		return (
			float(model.ObjVal),
			{
				key: _GeneticVariable(variables["x"][key].X)
				for key in event_key_values
			},
		)

	def clone_chromosome(chromosome):
		return {
			platform: list(chromosome[platform])
			for platform in platform_keys
		}

	def chromosome_key(chromosome):
		return tuple(
			(platform, tuple(chromosome[platform]))
			for platform in platform_keys
		)

	def preserve_train_event_order(platform, event_order):
		"""Keep a train's own events in their reference chronology."""
		positions_by_service = defaultdict(list)
		for position, event_id in enumerate(event_order):
			positions_by_service[
				events_by_id[event_id].service_id_internal
			].append(position)
		for positions in positions_by_service.values():
			service_events = sorted(
				(event_order[position] for position in positions),
				key=lambda event_id: (
					events_by_id[event_id].visit_index
					if events_by_id[event_id].visit_index is not None
					else np.inf,
					float(reference_event_times[event_id]),
					event_id,
				),
			)
			for position, event_id in zip(positions, service_events):
				event_order[position] = event_id
		return event_order

	ordering_by_event_pair = {
		(first_event_id, second_event_id): (
			platform,
			first_event_id,
			second_event_id,
		)
		for platform, first_event_id, second_event_id
		in ordering_events.values()
	}
	link_adjacency = defaultdict(list)
	for (
		origin_first_id,
		origin_second_id,
		origin_orientation,
		destination_first_id,
		destination_second_id,
		destination_orientation,
	) in shared_segment_links:
		origin_pair = (origin_first_id, origin_second_id)
		destination_pair = (destination_first_id, destination_second_id)
		parity = int(origin_orientation != destination_orientation)
		link_adjacency[origin_pair].append((destination_pair, parity))
		link_adjacency[destination_pair].append((origin_pair, parity))

	shared_order_components = []
	pair_parity = {}
	for root_pair in link_adjacency:
		if root_pair in pair_parity:
			continue
		pair_parity[root_pair] = 0
		component = []
		pending_pairs = [root_pair]
		while pending_pairs:
			pair = pending_pairs.pop()
			component.append((pair, pair_parity[pair]))
			if pair not in ordering_by_event_pair:
				raise ValueError(
					f"Shared-segment link references missing headway pair {pair!r}"
				)
			for adjacent_pair, parity in link_adjacency[pair]:
				expected_parity = pair_parity[pair] ^ parity
				if adjacent_pair in pair_parity:
					if pair_parity[adjacent_pair] != expected_parity:
						raise ValueError(
							"Shared-segment ordering links have contradictory "
							"orientation parity"
						)
					continue
				pair_parity[adjacent_pair] = expected_parity
				pending_pairs.append(adjacent_pair)
		shared_order_components.append(tuple(component))

	def chromosome_ranks(chromosome):
		return {
			platform: {
				event_id: position
				for position, event_id in enumerate(chromosome[platform])
			}
			for platform in platform_keys
		}

	def chromosome_matches_shared_orderings(chromosome):
		ranks = chromosome_ranks(chromosome)
		for (
			origin_first_id,
			origin_second_id,
			origin_orientation,
			destination_first_id,
			destination_second_id,
			destination_orientation,
		) in shared_segment_links:
			origin_platform = ordering_by_event_pair[(
				origin_first_id,
				origin_second_id,
			)][0]
			destination_platform = ordering_by_event_pair[(
				destination_first_id,
				destination_second_id,
			)][0]
			origin_order = (
				ranks[origin_platform][origin_first_id]
				< ranks[origin_platform][origin_second_id]
			)
			destination_order = (
				ranks[destination_platform][destination_first_id]
				< ranks[destination_platform][destination_second_id]
			)
			if origin_orientation < 0:
				origin_order = not origin_order
			if destination_orientation < 0:
				destination_order = not destination_order
			if origin_order != destination_order:
				return False
		return True

	def topological_chromosome(chromosome, pair_order_values):
		current_ranks = chromosome_ranks(chromosome)
		repaired = {}
		for platform in platform_keys:
			event_ids = tuple(platform_events[platform])
			adjacent = {event_id: set() for event_id in event_ids}
			indegree = {event_id: 0 for event_id in event_ids}

			def add_precedence(first_id, second_id):
				if (
					first_id == second_id
					or second_id in adjacent[first_id]
				):
					return
				adjacent[first_id].add(second_id)
				indegree[second_id] += 1

			service_events = defaultdict(list)
			for event_id in event_ids:
				service_events[
					events_by_id[event_id].service_id_internal
				].append(event_id)
			for same_service_events in service_events.values():
				same_service_events.sort(key=lambda event_id: (
					events_by_id[event_id].visit_index
					if events_by_id[event_id].visit_index is not None
					else np.inf,
					float(reference_event_times[event_id]),
					event_id,
				))
				for first_id, second_id in zip(
					same_service_events,
					same_service_events[1:],
				):
					add_precedence(first_id, second_id)

			for pair, value in pair_order_values.items():
				pair_platform, first_id, second_id = (
					ordering_by_event_pair[pair]
				)
				if pair_platform != platform:
					continue
				if value:
					add_precedence(first_id, second_id)
				else:
					add_precedence(second_id, first_id)

			ready = [
				(current_ranks[platform][event_id], event_id)
				for event_id in event_ids
				if indegree[event_id] == 0
			]
			heapq.heapify(ready)
			platform_order = []
			while ready:
				_, event_id = heapq.heappop(ready)
				platform_order.append(event_id)
				for following_id in adjacent[event_id]:
					indegree[following_id] -= 1
					if indegree[following_id] == 0:
						heapq.heappush(
							ready,
							(current_ranks[platform][following_id], following_id),
						)
			if len(platform_order) != len(event_ids):
				return None
			repaired[platform] = platform_order
		return repaired

	def repair_chromosome(chromosome):
		if not shared_order_components:
			return chromosome
		current_ranks = chromosome_ranks(chromosome)
		current_values = {
			pair: int(
				current_ranks[platform][first_id]
				< current_ranks[platform][second_id]
			)
			for pair, (platform, first_id, second_id)
			in ordering_by_event_pair.items()
		}
		pair_order_values = {}
		for component in shared_order_components:
			root_value = min(
				(0, 1),
				key=lambda candidate: (
					sum(
						(current_values[pair] != (candidate ^ parity))
						for pair, parity in component
					),
					candidate,
				),
			)
			pair_order_values.update({
				pair: root_value ^ parity
				for pair, parity in component
			})

		repaired = topological_chromosome(
			chromosome,
			pair_order_values,
		)
		if repaired is None:
			pair_order_values = {
				pair: int(
					events_by_id[first_id].service_id_internal
					< events_by_id[second_id].service_id_internal
				)
				for pair, (platform, first_id, second_id)
				in ordering_by_event_pair.items()
				if pair in pair_parity
			}
			repaired = topological_chromosome(
				chromosome,
				pair_order_values,
			)
		if repaired is None:
			return None
		return repaired

	# Randomize each platform independently, then restore each train's own event
	# chronology so variation changes inter-train order rather than route order.
	def random_chromosome():
		return {
			platform: preserve_train_event_order(
				platform,
				[
					platform_reference_order[platform][index]
					for index in rng.permutation(
						len(platform_reference_order[platform])
					)
				],
			)
			for platform in platform_keys
		}

	population = [random_chromosome() for _ in range(population_size)]
	if initial_sequence is not None and population_size > 0:
		population[0] = clone_chromosome(initial_sequence)
	if priority_biased_initialization:
		priority_by_service = {
			service["internal_id"]: float(service.get("priority", 0.0))
			for service in train_services
		}
		priority_chromosome = {
			platform: sorted(
				event_ids,
				key=lambda event_id: (
					-priority_by_service[
						events_by_id[event_id].service_id_internal
					],
					float(reference_event_times[event_id]),
					rng.random(),
				),
			)
			for platform, event_ids in platform_reference_order.items()
		}
		priority_chromosome = {
			platform: preserve_train_event_order(platform, order)
			for platform, order in priority_chromosome.items()
		}
		if population_size > 1:
			population[1] = priority_chromosome
		elif population_size > 0:
			population[0] = priority_chromosome

	started_at = perf_counter()
	deadline = None if time_limit is None else started_at + time_limit
	# Bound memory use: chromosome keys contain every platform's event order.
	fitness_cache = OrderedDict()
	fitness_cache_limit = max(2 * population_size, 1)
	evaluated_candidates = 0
	feasible_candidates = 0
	best_sequence = None
	best_objective = np.inf
	best_values = {}
	print(
		f"Platform-order GA started: "
		f"{sum(len(event_ids) for event_ids in platform_reference_order.values())} "
		"train-event visits across "
		f"{len(platform_keys)} conflict platforms, "
		f"population={population_size}, generations={generations}, "
		f"crossover={crossover_rate:.2f}, mutation={mutation_rate:.2f}; "
		"fitness is the fixed-order LP objective",
		flush=True,
	)
	def evaluate_population(chromosomes):
		nonlocal evaluated_candidates, feasible_candidates
		results = []
		for chromosome in chromosomes:
			repaired = repair_chromosome(chromosome)
			if repaired is None:
				key = chromosome_key(chromosome)
				if key in fitness_cache:
					fitness_cache.move_to_end(key)
				else:
					fitness_cache[key] = None
					if len(fitness_cache) > fitness_cache_limit:
						fitness_cache.popitem(last=False)
					evaluated_candidates += 1
				results.append(None)
				continue
			for platform in platform_keys:
				chromosome[platform] = repaired[platform]
			key = chromosome_key(chromosome)
			if not chromosome_matches_shared_orderings(chromosome):
				if key in fitness_cache:
					fitness_cache.move_to_end(key)
				else:
					fitness_cache[key] = None
					if len(fitness_cache) > fitness_cache_limit:
						fitness_cache.popitem(last=False)
					evaluated_candidates += 1
				results.append(None)
				continue
			if key in fitness_cache:
				fitness_cache.move_to_end(key)
			else:
				if deadline is not None and perf_counter() >= deadline:
					results.append(None)
					continue
				fitness_cache[key] = solve_chromosome(chromosome, deadline)
				if len(fitness_cache) > fitness_cache_limit:
					fitness_cache.popitem(last=False)
				evaluated_candidates += 1
				if fitness_cache[key] is not None:
					feasible_candidates += 1
			results.append(fitness_cache[key])
		return results

	def roulette_weights(results):
		return _roulette_selection_weights(results)

	def roulette_parent(weights):
		probabilities = weights / weights.sum()
		return int(rng.choice(len(population), p=probabilities))

	def order_crossover_platform(first_parent, second_parent):
		"""Order crossover preserves each platform's visit permutation."""
		gene_count = len(first_parent)
		if gene_count < 2 or rng.random() >= crossover_rate:
			return first_parent.copy(), second_parent.copy()
		start, end = sorted(rng.choice(gene_count, size=2, replace=False))

		def make_child(segment_parent, fill_parent):
			child = [None] * gene_count
			child[start:end + 1] = segment_parent[start:end + 1]
			segment = set(child[start:end + 1])
			fill_genes = [gene for gene in fill_parent if gene not in segment]
			positions = list(range(end + 1, gene_count)) + list(range(start))
			for position, gene in zip(positions, fill_genes):
				child[position] = gene
			return child

		return (
			make_child(first_parent, second_parent),
			make_child(second_parent, first_parent),
		)

	def order_crossover(first_parent, second_parent):
		first_child = {}
		second_child = {}
		for platform in platform_keys:
			first_order, second_order = (
				order_crossover_platform(
					first_parent[platform],
					second_parent[platform],
				)
			)
			first_child[platform] = preserve_train_event_order(
				platform,
				first_order,
			)
			second_child[platform] = preserve_train_event_order(
				platform,
				second_order,
			)
		return first_child, second_child

	best_sequence = None
	for generation in range(generations + 1):
		generation_results = evaluate_population(population)
		for chromosome, result in zip(population, generation_results):
			if result is not None and result[0] < best_objective:
				best_sequence = clone_chromosome(chromosome)
				best_objective = result[0]
				best_values = result[1]
		if (
			generation % progress_interval == 0
			or generation == generations
		):
			best_label = (
				f"best objective={best_objective:.6g}"
				if best_sequence is not None
				else "no feasible chromosome yet"
			)
			print(
				f"GA progress: generation {generation}/{generations}; "
				f"feasible candidates={feasible_candidates}; "
				f"{best_label}; elapsed={perf_counter() - started_at:.1f}s",
				flush=True,
			)
		if generation == generations or (
			deadline is not None and perf_counter() >= deadline
		):
			break

		weights = roulette_weights(generation_results)
		new_population = []
		if best_sequence is not None:
			new_population.append(clone_chromosome(best_sequence))
		while len(new_population) < population_size:
			first_parent = population[roulette_parent(weights)]
			second_parent = population[roulette_parent(weights)]
			first_child, second_child = order_crossover(
				first_parent,
				second_parent,
			)
			for child in (first_child, second_child):
				for platform in platform_keys:
					platform_order = child[platform]
					if rng.random() < mutation_rate and len(platform_order) > 1:
						first_index, second_index = rng.choice(
							len(platform_order),
							size=2,
							replace=False,
						)
						platform_order[first_index], platform_order[second_index] = (
							platform_order[second_index],
							platform_order[first_index],
						)
						child[platform] = preserve_train_event_order(
							platform,
							platform_order,
						)
				new_population.append(child)
				if len(new_population) == population_size:
					break
		population = new_population

	if best_sequence is None:
		solution = _GeneticSolution(
			{}, False, np.inf, np.inf, None
		)
		solution.EvaluatedCandidates = evaluated_candidates
		solution.FeasibleCandidates = feasible_candidates
		return solution

	solution = _GeneticSolution(
		best_values,
		True,
		best_objective,
		0.0,
		None,
	)
	solution.Sequence = tuple(
		(platform, tuple(best_sequence[platform]))
		for platform in platform_keys
	)
	solution.EvaluatedCandidates = evaluated_candidates
	solution.FeasibleCandidates = feasible_candidates
	return solution


def main(
	route_graph_file=DEFAULT_ROUTE_GRAPH_FILE,
	filter_schedules_to_route_graphs=False,
	running_time_file=None,
	braking_time_file=None,
	population_size=100,
	generations=1000,
	crossover_rate=0.65,
	mutation_rate=0.05,
	seed=None,
	progress_interval=10,
	initial_event_times_file=None,
	prioritize_high_priority=False,
	time_limit=3600.0,
):
	"""Load the case study data, populate derived arrays, and build the model."""
	output_files = optimization_output_files(route_graph_file)
	default_running_time_file, default_braking_time_file = (
		running_time_files_for_route_graph(route_graph_file)
	)
	data = load_and_populate_route_events(
		route_graph_file=route_graph_file,
		filter_schedules_to_route_graphs=filter_schedules_to_route_graphs,
		running_time_file=(
			default_running_time_file
			if running_time_file is None
			else running_time_file
		),
		braking_time_file=(
			default_braking_time_file
			if braking_time_file is None
			else braking_time_file
		),
	)
	initial_event_times = None
	if initial_event_times_file is not None:
		initial_event_times = load_initial_event_times(
			initial_event_times_file,
			Events,
		)
	if initial_event_times is not None:
		print(f"Loaded GA warm start from {initial_event_times_file}")
	else:
		print(
			"No warm-start file specified; initial population uses random "
			"platform-specific event orders."
		)
	active_event_ids = tuple(item.event_id for item in Events)
	active_initial_event_ids = tuple(
		event_id
		for event_id in active_event_ids
		if Events[event_id].is_initial
	)
	active_additional_event_ids = tuple(
		event_id
		for event_id in active_event_ids
		if not Events[event_id].is_initial
	)
	active_travel_edges = tuple(E_travel)
	active_dwell_edges = tuple(E_dwell)
	active_headway_edges = tuple(E_headway)
	active_duration_train_services = tuple(T)
	active_additional_train_services = tuple(T_additional)
	headway_file = export_minimum_headways_parquet(
		events=Events,
		headway_edges=E_headway,
		headway_time_minimums=headway_time_min,
		output_file=output_files["minimum_headways"],
	)
	data["minimum_headways_file"] = headway_file
	print(f"Minimum headways written to {headway_file}")
	if data["missing_terminal_platform_nodes"]:
		print(
			"Trains without a second platform-assigned node at their "
			"end station: "
			+ ", ".join(data["missing_terminal_platform_nodes"])
		)
	running_time_maximums = running_time_max
	dwell_time_minimums = dwell_time_min
	dwell_time_maximums = dwell_time_max
	time_window_minimums = tw_min
	time_window_maximums = tw_max
	initial_schedule_times = pi
	running_time_minimums = running_time_min
	stop_matrix = rho
	reference_event_times = (
		initial_event_times
		if initial_event_times is not None
		else {
			item.event_id: (
				float(initial_schedule_times[item.event_id])
				if item.is_initial
				else (
					float(time_window_minimums[item.event_id])
					+ float(time_window_maximums[item.event_id])
				) / 2
			)
			for item in Events
		}
	)
	# The GA builds a separate reference-time ordering for every conflict
	# platform, rather than reducing the seed to one global service sequence.
	initial_sequence = None

	if T:
		trip_max = running_time_maximums
		dwell_min = dwell_time_minimums
		dwell_max = dwell_time_maximums
	else:
		trip_max = {}
		dwell_min = {}
		dwell_max = {}

	model, variables = build_sequence_optimization_model(
		trip_max=trip_max,
		dwell_min=dwell_min,
		dwell_max=dwell_max,
		time_window_min=time_window_minimums,
		time_window_max=time_window_maximums,
		train_services=T,
		additional_train_services=active_additional_train_services,
		initial_event_ids=active_initial_event_ids,
		additional_event_ids=active_additional_event_ids,
		event_key_values=tuple(
			event_key(event_id) for event_id in active_event_ids
		),
		initial_schedule_times=initial_schedule_times,
		running_time_minimums=running_time_minimums,
		stop_matrix=stop_matrix,
		travel_edges=active_travel_edges,
		travel_edge_services=[
			Events[first_id].service_id_internal
			for first_id, _ in active_travel_edges
		],
		dwell_edges=active_dwell_edges,
		headway_edges=active_headway_edges,
		headway_time_minimums=headway_time_min,
		connection_constraints=data["connection_constraints"],
		route_graphs=data["route_graphs"],
		objective_initial_deviation=c_1,
		objective_additional_duration=c_2,
		max_deviation=MAX_DEVIATION,
		big_m=M,
		event_key_fn=event_key,
		duration_train_services=active_duration_train_services,
		objective_additional_event_count=len(
			active_additional_event_ids
		),
	)

	model = genetic_optimize_sequence_model(
		model=model,
		variables=variables,
		event_key_values=tuple(
			event_key(event_id) for event_id in active_event_ids
		),
		events=Events,
		train_services=active_duration_train_services,
		reference_event_times=reference_event_times,
		population_size=population_size,
		generations=generations,
		crossover_rate=crossover_rate,
		mutation_rate=mutation_rate,
		seed=seed,
		progress_interval=progress_interval,
		initial_sequence=initial_sequence,
		priority_biased_initialization=prioritize_high_priority,
		time_limit=time_limit,
	)
	if model.SolCount <= 0:
		print(
			"Genetic algorithm did not find a feasible train sequence after "
			f"evaluating {model.EvaluatedCandidates} chromosome(s) across "
			f"{generations} generations or {time_limit}s."
		)
		return data, model, variables
	variables["x"] = {
		key: model.values[key]
		for key in variables["x"]
	}
	if model.LowerBound is None:
		data["genetic_sequence"] = model.Sequence
		data["genetic_objective"] = model.ObjVal
		print(
			f"Genetic algorithm found a feasible schedule; "
			f"objective: {model.ObjVal:.6g}; "
			f"evaluated {model.EvaluatedCandidates} chromosome(s), "
			f"{model.FeasibleCandidates} feasible"
		)
	elif model.OptimalityGap is None:
		print(
			f"Genetic algorithm found a feasible schedule; objective: "
			f"{model.ObjVal:.6g}; LP relaxation lower bound: "
			f"{model.LowerBound:.6g}; absolute gap: "
			f"{model.AbsoluteGap:.6g}; relative gap undefined for a "
			"zero objective"
		)
	else:
		print(
			f"Genetic algorithm found a feasible schedule; objective: "
			f"{model.ObjVal:.6g}; LP relaxation lower bound: "
			f"{model.LowerBound:.6g}; absolute gap: "
			f"{model.AbsoluteGap:.6g}; relative optimality gap: "
			f"{model.OptimalityGap:.2%}"
		)
	if model.SolCount > 0:
		validate_solution_event_order(
			model=model,
			x=variables["x"],
			events=Events,
			route_graphs=data["route_graphs"],
		)
		print("Solution event-order check passed")
		train_schedule = build_train_schedule_output(
			model=model,
			x=variables["x"],
			events=Events,
			route_graphs=data["route_graphs"],
		)
		data["train_schedule"] = train_schedule
		schedule_csv_file = export_train_schedule_csv(
			train_schedule,
			output_file=output_files["schedule_csv"],
		)
		schedule_parquet_file = export_train_schedule_parquet(
			train_schedule,
			output_file=output_files["schedule_parquet"],
		)
		event_times_file = export_train_event_times_parquet(
			events=[Events[event_id] for event_id in active_event_ids],
			x=variables["x"],
			route_graphs=data["route_graphs"],
			output_file=output_files["event_times"],
		)
		data["train_schedule_csv_file"] = schedule_csv_file
		data["train_schedule_file"] = schedule_parquet_file
		print(f"Train schedule CSV written to {schedule_csv_file}")
		print(f"Train schedule Parquet written to {schedule_parquet_file}")
		data["train_event_times_file"] = event_times_file
		print(f"All train event times written to {event_times_file}")
	return data, model, variables

# Size-independent constants and bootstrap collections.
M = 1e6  # Big-M value used for inactive constraints.
MAXIMUM_DWELL_TIME_SECONDS = 10 * 60
MINIMUM_DWELL_TIME_BY_ROUTE_TYPE = {
	"sprinter": 20,
	"intercity": 60,
	"maglev": 180,
}
MAX_DEVIATION = 10 * 60  # Maximum deviation from the initial schedule (s).
RUNNING_TIME_MAX_FACTOR = 3  # Ratio between maximum and minimum running time.
HEADWAY_TIME_SAFETY_FACTOR = 1.5  # Safety factor applied to headway times.
RUNNING_TIME_SUPPLEMENT={
	"sprinter": 1.07,
	"intercity": 1.07,
	"maglev": 1.07,
	"freight": 1.07
}
switching_time = {  # Switching time by pair of train categories (s).
	"maglev_maglev": 10,
	"maglev_rail": 20,
	"rail_maglev": 20,
	"rail_rail": 2,
}
sight_time = 2  # Sight time required before a movement (s).
T_additional = []  # Set of additional train services.
T_initial = []  # Set of initial train services.
V_additional = []  # Set of events belonging to additional services.
V_initial = []  # Set of events belonging to initial services.
N_additional = len(V_additional)  # Number of additional events.
N_initial = len(V_initial)  # Number of initial events.
T = T_initial + T_additional  # Set of all train services.
V = V_initial + V_additional  # Set of all events.

# Direct optimization inputs
# Binary-valued data, alphabetically ordered.
rho = np.empty((0, 0))  # 1 when service t stops at the location of event i.

# Integer/float data, alphabetically ordered.
c_1 = 1  # Objective weight for deviation from the initial schedule.
c_2 = 1  # Objective weight for additional train duration.
dwell_time_max = {}  # Sparse maximum dwell bounds keyed by event pair and service.
dwell_time_min = {}  # Sparse minimum dwell bounds keyed by event pair and service.
pi = np.empty(0)  # Scheduled time of each initial event (s from midnight).
running_time_max = {}  # Sparse maximum running bounds keyed by event pair and service.
running_time_min = {}  # Sparse minimum running bounds keyed by event pair and service.
tw_max = np.empty(0)  # Latest permitted time for additional events (s).
tw_min = np.empty(0)  # Earliest permitted time for additional events (s).

# Event and service index collections used by the optimization.
E_dwell = []  # Event pairs connected by dwell constraints.
E_travel = []  # Event pairs connected by running-time constraints.
event_keys: tuple[EventKey, ...] = ()  # Semantic keys for all events.

# Integer/float data, alphabetically ordered.
I = ()  # Dense integer indices for all events.
headway_time_min = {}  # Sparse minimum headway bounds keyed by event pair.

# String-keyed/data collections, alphabetically ordered.
braking_times = {}  # Braking times indexed by node ID and route ID (s).
station_name_dict = {}  # Mapping from station names to station identifiers.
startup_travel_times = {}  # Startup travel times by rolling-stock type (s).
train_priorities = {}  # Route priority values loaded from route_data.csv.
train_number_dict = {}  # Mapping from real-world to internal train IDs.
U = []  # Rolling-stock types and their properties.

# Event, route, and service collections, alphabetically ordered.
E_headway = []  # Event pairs subject to headway constraints.
E_running = []  # Event pairs connected by route edges.
Events = []  # Event objects.
V_arrival = []  # Arrival events.
V_crossing = []  # Crossing events.
V_departure = []  # Departure events.
V_merge = []  # Merge events.
V_run_through = []  # Station run-through events.
V_split = []  # Split events.
event_key_to_index: dict[EventKey, int] = {}  # Semantic key to dense index.
index_to_event_key: dict[int, EventKey] = {}  # Dense index to semantic key.

def _propagate_event_time_bounds(lower_bounds, upper_bounds, difference_bounds):
	"""Tighten event-time intervals from bounded event-time differences."""
	lower_bounds = dict(lower_bounds)
	upper_bounds = dict(upper_bounds)
	difference_bounds = list(difference_bounds)
	incident_edges = {}
	for index, (first_id, second_id, _, _) in enumerate(difference_bounds):
		incident_edges.setdefault(first_id, []).append(index)
		incident_edges.setdefault(second_id, []).append(index)
		lower_bounds.setdefault(first_id, 0.0)
		lower_bounds.setdefault(second_id, 0.0)
		upper_bounds.setdefault(first_id, np.inf)
		upper_bounds.setdefault(second_id, np.inf)
	if any(lower_bounds[key] > upper_bounds[key] for key in lower_bounds):
		return None

	pending = deque(range(len(difference_bounds)))
	pending_set = set(pending)
	while pending:
		index = pending.popleft()
		pending_set.remove(index)
		first_id, second_id, minimum_delta, maximum_delta = difference_bounds[index]
		updates = []
		if np.isfinite(minimum_delta):
			updates.extend((
				(second_id, "lower", lower_bounds[first_id] + minimum_delta),
				(first_id, "upper", upper_bounds[second_id] - minimum_delta),
			))
		if np.isfinite(maximum_delta):
			updates.extend((
				(second_id, "upper", upper_bounds[first_id] + maximum_delta),
				(first_id, "lower", lower_bounds[second_id] - maximum_delta),
			))

		changed = set()
		for event_id, bound_type, candidate in updates:
			if not np.isfinite(candidate):
				continue
			if bound_type == "lower":
				if candidate <= lower_bounds[event_id] + 1e-9:
					continue
				lower_bounds[event_id] = candidate
			else:
				if candidate >= upper_bounds[event_id] - 1e-9:
					continue
				upper_bounds[event_id] = candidate
			if lower_bounds[event_id] > upper_bounds[event_id]:
				return None
			changed.add(event_id)
		for event_id in changed:
			for adjacent in incident_edges[event_id]:
				if adjacent not in pending_set:
					pending.append(adjacent)
					pending_set.add(adjacent)
	return lower_bounds, upper_bounds


def _classify_headway_edges(
	headway_edges,
	lower_bounds,
	upper_bounds,
	headway_time_minimums,
	big_m,
):
	"""Drop redundant headways and identify pairs with a forced order."""
	remaining = []
	fixed_order = []
	for first_id, second_id in headway_edges:
		forward_headway = headway_time_minimums.get(
			(first_id, second_id),
			-big_m,
		)
		reverse_headway = headway_time_minimums.get(
			(second_id, first_id),
			-big_m,
		)
		if upper_bounds[first_id] <= lower_bounds[second_id]:
			if upper_bounds[first_id] + forward_headway <= lower_bounds[second_id]:
				continue
			fixed_order.append(
				(first_id, second_id, forward_headway)
			)
		elif upper_bounds[second_id] <= lower_bounds[first_id]:
			if upper_bounds[second_id] + reverse_headway <= lower_bounds[first_id]:
				continue
			fixed_order.append(
				(second_id, first_id, reverse_headway)
			)
		else:
			remaining.append((first_id, second_id))
	return remaining, fixed_order


def _preprocess_headway_edges(
	headway_edges,
	headway_time_minimums,
	initial_event_ids,
	additional_event_ids,
	initial_schedule_times,
	time_window_min,
	time_window_max,
	max_deviation,
	travel_edges,
	travel_edge_services,
	running_time_minimums,
	trip_max,
	dwell_edges,
	trains,
	stop_matrix,
	dwell_min,
	dwell_max,
	connection_constraints,
	big_m,
):
	"""Propagate route time bounds, then simplify headway disjunctions."""
	event_ids = tuple(dict.fromkeys(
		tuple(initial_event_ids) + tuple(additional_event_ids)
	))
	lower_bounds = {event_id: 0.0 for event_id in event_ids}
	upper_bounds = {event_id: np.inf for event_id in event_ids}
	headway_edges = list(headway_edges)

	for event_id in initial_event_ids:
		scheduled_time = float(initial_schedule_times[event_id])
		if not np.isfinite(scheduled_time):
			return headway_edges, [], {}
		lower_bounds[event_id] = max(
			0.0,
			scheduled_time - max_deviation,
		)
		upper_bounds[event_id] = scheduled_time + max_deviation
	for event_id in additional_event_ids:
		minimum_time = float(time_window_min[event_id])
		maximum_time = float(time_window_max[event_id])
		if np.isnan(minimum_time) or np.isnan(maximum_time):
			return headway_edges, [], {}
		lower_bounds[event_id] = max(0.0, minimum_time)
		upper_bounds[event_id] = maximum_time

	difference_bounds = []
	for (first_id, second_id), service_id in zip(
		travel_edges,
		travel_edge_services,
	):
		minimum_delta = float(
			running_time_minimums.get(
				(first_id, second_id, service_id),
				-big_m,
			)
		)
		maximum_delta = float(
			trip_max.get(
				(first_id, second_id, service_id),
				big_m,
			)
		)
		if (
			np.isnan(minimum_delta)
			or np.isnan(maximum_delta)
			or minimum_delta > maximum_delta
		):
			return headway_edges, [], {}
		difference_bounds.append((
			first_id,
			second_id,
			minimum_delta,
			maximum_delta,
		))

	for first_id, second_id in dwell_edges:
		minimum_deltas = []
		maximum_deltas = []
		for train_id in trains:
			stop_indicator = stop_matrix[first_id, train_id]
			if stop_indicator <= 0:
				continue
			minimum_deltas.append(
				stop_indicator
				* dwell_min.get(
					(first_id, second_id, train_id),
					-big_m,
				)
			)
			maximum_deltas.append(
				stop_indicator
				* dwell_max.get(
					(first_id, second_id, train_id),
					big_m,
				)
			)
		if not minimum_deltas:
			continue
		minimum_delta = float(max(minimum_deltas))
		maximum_delta = float(min(maximum_deltas))
		if (
			np.isnan(minimum_delta)
			or np.isnan(maximum_delta)
			or minimum_delta > maximum_delta
		):
			return headway_edges, [], {}
		difference_bounds.append((
			first_id,
			second_id,
			minimum_delta,
			maximum_delta,
		))

	for arrival_id, departure_id, minimum_transfer_seconds in connection_constraints:
		if arrival_id not in lower_bounds or departure_id not in lower_bounds:
			continue
		minimum_delta = float(minimum_transfer_seconds)
		if not np.isfinite(minimum_delta):
			return headway_edges, [], {}
		difference_bounds.append((
			arrival_id,
			departure_id,
			minimum_delta,
			np.inf,
		))

	for first_id, second_id in headway_edges:
		lower_bounds.setdefault(first_id, 0.0)
		lower_bounds.setdefault(second_id, 0.0)
		upper_bounds.setdefault(first_id, np.inf)
		upper_bounds.setdefault(second_id, np.inf)
	propagated = _propagate_event_time_bounds(
		lower_bounds,
		upper_bounds,
		difference_bounds,
	)
	if propagated is None:
		return headway_edges, [], {}
	lower_bounds, upper_bounds = propagated
	remaining_headway_edges, fixed_order_headway_edges = _classify_headway_edges(
		headway_edges,
		lower_bounds,
		upper_bounds,
		headway_time_minimums,
		big_m,
	)
	def finite_big_m(value):
		return max(0.0, float(value)) if np.isfinite(value) else float(big_m)

	headway_big_m_values = {
		(first_id, second_id): (
			finite_big_m(upper_bounds[first_id] - lower_bounds[second_id]),
			finite_big_m(upper_bounds[second_id] - lower_bounds[first_id]),
		)
		for first_id, second_id in remaining_headway_edges
	}
	return (
		remaining_headway_edges,
		fixed_order_headway_edges,
		headway_big_m_values,
	)


def build_sequence_optimization_model(
	trip_max,
	dwell_min,
	dwell_max,
	time_window_min: np.ndarray,
	time_window_max: np.ndarray,
	train_services,
	additional_train_services,
	initial_event_ids,
	additional_event_ids,
	event_key_values,
	initial_schedule_times: np.ndarray,
	running_time_minimums: dict[tuple[int, int, int], float],
	stop_matrix: np.ndarray,
	travel_edges,
	travel_edge_services,
	dwell_edges,
	headway_edges,
	headway_time_minimums: dict[tuple[int, int], float],
	objective_initial_deviation,
	objective_additional_duration,
	max_deviation,
	big_m,
	event_key_fn,
	trains=None,
	duration_train_services=None,
	objective_additional_event_count=None,
	connection_constraints=(),
	route_graphs=None,
):
	"""Build the Gurobi model with event times represented by ``x[i]``.

	Event-set variables such as ``V_initial`` and ``V_additional`` contain
	integer event IDs. Schedule values in ``pi`` are parameters only; they do
	not fix ``x`` unless the caller adds an explicit equality constraint.
	"""
	if trains is None:
		trains = tuple(range(len(train_services)))
	else:
		trains = tuple(
			train["internal_id"] if isinstance(train, dict) else train
			for train in trains
		)
	if duration_train_services is None:
		duration_train_services = train_services
	initial_event_ids = tuple(initial_event_ids)
	additional_event_ids = tuple(additional_event_ids)
	travel_edges = list(travel_edges)
	travel_edge_services = list(travel_edge_services)
	dwell_edges = list(dwell_edges)
	headway_edges = list(headway_edges)
	connection_constraints = tuple(connection_constraints)
	headway_edges, fixed_order_headway_edges, headway_big_m_values = (
		_preprocess_headway_edges(
		headway_edges,
		headway_time_minimums,
		initial_event_ids,
		additional_event_ids,
		initial_schedule_times,
		time_window_min,
		time_window_max,
		max_deviation,
		travel_edges,
		travel_edge_services,
		running_time_minimums,
		trip_max,
		dwell_edges,
		trains,
		stop_matrix,
		dwell_min,
		dwell_max,
		connection_constraints,
		big_m,
		)
	)
	model = gp.Model("Thesis Model")
	model.params.Threads = 8
	model.params.NodefileStart = 0.5

	#time of event i
	x = model.addVars(event_key_values, vtype=GRB.CONTINUOUS, name="x", lb=0,)

	#travel time of train t
	duration_service_ids = tuple(
		service["internal_id"]
		for service in duration_train_services
	)
	duration_services_by_id = {
		service["internal_id"]: service
		for service in duration_train_services
	}
	delta_t = model.addVars(
		duration_service_ids,
		vtype=GRB.CONTINUOUS,
		name="dt",
		lb=0,
	)
	event_key_to_dense_index = {
		key: index for index, key in enumerate(event_key_values)
	}

	headway_ordering_keys = _headway_ordering_variable_keys(
		headway_edges,
		event_key_to_dense_index,
		event_key_fn,
	)
	a = model.addVars(
		headway_ordering_keys,
		vtype=GRB.BINARY,
		name="a",
	)

	def ordering_variable(first_key, second_key):
		return a[
			event_key_to_dense_index[first_key],
			event_key_to_dense_index[second_key],
		]

	#difference between the scheduled and actual time of event i
	ad = model.addVars([event_key_fn(index) for index in initial_event_ids],vtype=GRB.CONTINUOUS,name="ad",lb=0)

	if objective_additional_event_count is None:
		objective_additional_event_count = N_additional
	model.setObjective(
		gp.quicksum(objective_initial_deviation * ad[event_key_fn(i)] for i in initial_event_ids)
		+ objective_additional_duration * gp.quicksum(
			delta_t[service["internal_id"]]
			for service in additional_train_services
		)/max(1, len(additional_train_services)), GRB.MINIMIZE
	)

	model.addConstrs(
		(
			delta_t[service_id]
			== x[event_key_fn(duration_services_by_id[service_id]["arrival_event"])]
			- x[event_key_fn(duration_services_by_id[service_id]["departure_event"])]
			for service_id in duration_service_ids
		),
		name="service_duration",
	)

	model.addConstrs( #additional trains must be after beginning of time window
		(
			x[event_key_fn(i)] >= time_window_min[i]
			for i in additional_event_ids
		),
		name="min_time_window_additional",
	)
	model.addConstrs( #additional trains must be before end of time window
		(
			x[event_key_fn(i)] <= time_window_max[i]
			for i in additional_event_ids
		),
		name="max_time_window_additional",
	)

	model.addConstrs( #initial trains cannot be more than MAX_DEVIATION seconds later than the initial schedule
		x[event_key_fn(i)] - initial_schedule_times[i] <= max_deviation
		for i in initial_event_ids
	)
	model.addConstrs( #initial trains cannot be more than MAX_DEVIATION seconds earlier than the initial schedule
		initial_schedule_times[i] - x[event_key_fn(i)] <= max_deviation
		for i in initial_event_ids
	)

	model.addConstrs(
		(
			x[event_key_fn(j)] - x[event_key_fn(i)]
			>= running_time_minimums.get(
				(i, j, service_id),
				-big_m,
			)
			for (i, j), service_id in zip(
				travel_edges,
				travel_edge_services,
			)
		),
		name="travel_time_min",
	)
	for connection_index, (
		arrival_event_id,
		departure_event_id,
		minimum_transfer_seconds,
	) in enumerate(connection_constraints):
		arrival_event_key = event_key_fn(arrival_event_id)
		departure_event_key = event_key_fn(departure_event_id)
		if (
			arrival_event_key not in event_key_to_dense_index
			or departure_event_key not in event_key_to_dense_index
		):
			raise ValueError(
				"Connection constraint references an event excluded from "
				"the optimization model"
			)
		model.addConstr( #Connection constraints
			x[event_key_fn(departure_event_id)]
			- x[event_key_fn(arrival_event_id)]
			>= minimum_transfer_seconds,
			name=f"connection_preservation[{connection_index}]",
		)
	model.addConstrs(
		(
			x[event_key_fn(j)] - x[event_key_fn(i)]
			<= trip_max.get((i, j, service_id), big_m)
			for (i, j), service_id in zip(
				travel_edges,
				travel_edge_services,
			)
		),
		name="travel_time_max",
	)
	model.addConstrs(
		(
			x[event_key_fn(j)] - x[event_key_fn(i)]
			>= stop_matrix[i, t]
			* dwell_min.get((i, j, t), -big_m)
			for i, j in dwell_edges
			for t in trains
			if stop_matrix[i, t] > 0
		),
		name="dwell_time_min",
	)
	model.addConstrs(
		(
			x[event_key_fn(j)] - x[event_key_fn(i)]
			<= stop_matrix[i, t]
			* dwell_max.get((i, j, t), big_m)
			for i, j in dwell_edges
			for t in trains
			if stop_matrix[i, t] > 0
		),
		name="dwell_time_max",
	)
	model.addConstrs(
		(
			x[event_key_fn(j)] - x[event_key_fn(i)]
			>= headway_time_minimums.get((i, j), -big_m)
			* ordering_variable(event_key_fn(i), event_key_fn(j))
			- headway_big_m_values.get((i, j), (big_m, big_m))[0] * (
				1 - ordering_variable(event_key_fn(i), event_key_fn(j))
			)
			for i, j in headway_edges
		),
		name="headway_constraint_1",
	)

	model.addConstrs(
		(
			x[event_key_fn(i)] - x[event_key_fn(j)]
			>= headway_time_minimums.get((j, i), -big_m)
			* (1 - ordering_variable(event_key_fn(i), event_key_fn(j)))
			- headway_big_m_values.get((i, j), (big_m, big_m))[1]
			* ordering_variable(event_key_fn(i), event_key_fn(j))
			for i, j in headway_edges
		),
		name="headway_constraint_2",
	)
	for edge_index, (earlier_id, later_id, minimum_headway) in enumerate(
		fixed_order_headway_edges
	):
		model.addConstr(
			x[event_key_fn(later_id)] - x[event_key_fn(earlier_id)]
			>= minimum_headway,
			name=f"headway_fixed_order[{edge_index}]",
		)

	model.addConstrs(#part 1 of linearizing absolute value for deviation from initial schedule
		(
			ad[event_key_fn(i)] >= x[event_key_fn(i)] - initial_schedule_times[i]
			for i in initial_event_ids
		)
	)

	model.addConstrs(#part 2 of linearizing absolute value for deviation from initial schedule
		(
			ad[event_key_fn(i)] >= initial_schedule_times[i] - x[event_key_fn(i)]
			for i in initial_event_ids
		)
	)
	shared_segment_links = (
		_shared_segment_headway_links(
			headway_edges,
			Events,
			route_graphs,
		)
		if route_graphs
		else ()
	)
	for link_index, (
			origin_first_id,
			origin_second_id,
			origin_orientation,
			destination_first_id,
			destination_second_id,
			destination_orientation,
	) in enumerate(shared_segment_links):
		origin_order = ordering_variable(
			event_key_fn(origin_first_id),
			event_key_fn(origin_second_id),
		)
		destination_order = ordering_variable(
			event_key_fn(destination_first_id),
			event_key_fn(destination_second_id),
		)
		if origin_orientation < 0:
			origin_order = 1 - origin_order
		if destination_orientation < 0:
			destination_order = 1 - destination_order
		model.addConstr(
			origin_order == destination_order,
			name=f"shared_segment_order[{link_index}]",
		)

	return model, {
		"x": x,
		"delta_t": delta_t,
		"a": a,
		"ad": ad,
		"shared_segment_headway_links": shared_segment_links,
	}


def _headway_ordering_variable_keys(
	headway_edges,
	event_key_to_dense_index,
	event_key_fn,
):
	"""Return dense event-index pairs that need headway ordering variables."""
	return list(dict.fromkeys(
		(
			event_key_to_dense_index[event_key_fn(first_id)],
			event_key_to_dense_index[event_key_fn(second_id)],
		)
		for first_id, second_id in headway_edges
	))


def _shared_segment_headway_links(headway_edges, events, route_graphs):
	"""Join headway pairs at consecutive visits sharing a directed edge."""
	events_by_id = {int(item.event_id): item for item in events}
	graph_by_route_id = {
		str(route_id).strip(): graph
		for route_id, graph in route_graphs.items()
	}
	pairs_by_visit = defaultdict(list)
	route_ids_by_service = {}
	for first_id, second_id in headway_edges:
		first = events_by_id[first_id]
		second = events_by_id[second_id]
		first_service = first.service_id_internal
		second_service = second.service_id_internal
		if (
			first_service == second_service
			or first.location_id != second.location_id
			or first.visit_index is None
			or second.visit_index is None
		):
			continue

		low_service, high_service = sorted((first_service, second_service))
		if first_service == low_service:
			low_visit, high_visit = first.visit_index, second.visit_index
			orientation = 1
		else:
			low_visit, high_visit = second.visit_index, first.visit_index
			orientation = -1
		key = (
			low_service,
			high_service,
			low_visit,
			high_visit,
			first.location_id,
		)
		pairs_by_visit[key].append((first_id, second_id, orientation))
		route_ids_by_service.setdefault(first_service, first.route_id)
		route_ids_by_service.setdefault(second_service, second.route_id)

	segments_by_service = {}
	for service_id, route_id in route_ids_by_service.items():
		graph = graph_by_route_id.get(str(route_id).strip())
		if graph is None:
			raise KeyError(f"No route graph found for train {route_id!r}")
		route_node_ids = tuple(graph.graph.get("route_node_ids", ()))
		assigned_edges = tuple(graph.graph.get("assigned_edges", ()))
		if len(assigned_edges) != max(0, len(route_node_ids) - 1):
			raise ValueError(
				f"Route graph {route_id!r} must have one assigned edge per "
				"consecutive node pair"
			)
		segments_by_service[service_id] = tuple(
			(
				route_node_ids[visit_index],
				route_node_ids[visit_index + 1],
				str(assigned_edges[visit_index]),
			)
			for visit_index in range(len(assigned_edges))
		)

	links = set()
	for (
		low_service,
		high_service,
		low_visit,
		high_visit,
		origin_node,
	), origin_pairs in pairs_by_visit.items():
		low_segments = segments_by_service.get(low_service, ())
		high_segments = segments_by_service.get(high_service, ())
		if (
			low_visit >= len(low_segments)
			or high_visit >= len(high_segments)
		):
			continue
		low_segment = low_segments[low_visit]
		high_segment = high_segments[high_visit]
		if (
			low_segment != high_segment
			or low_segment[0] != origin_node
			or low_segment[0] == low_segment[1]
		):
			continue

		destination_key = (
			low_service,
			high_service,
			low_visit + 1,
			high_visit + 1,
			low_segment[1],
		)
		for origin_first_id, origin_second_id, origin_orientation in origin_pairs:
			for (
				destination_first_id,
				destination_second_id,
				destination_orientation,
			) in pairs_by_visit.get(destination_key, ()):
				links.add((
					origin_first_id,
					origin_second_id,
					origin_orientation,
					destination_first_id,
					destination_second_id,
					destination_orientation,
				))
	return tuple(sorted(links))


def available_optimization_route_graphs(route_directory=None):
	"""Return all available case-study graphs in stable filename order."""
	if route_directory is None:
		route_directory = INTERNAL_ROUTES_DIR
	graph_pattern = f"{DEFAULT_ROUTE_GRAPH_FILE.stem}*.pkl"
	route_graph_files = sorted(
		path
		for path in Path(route_directory).glob(graph_pattern)
		if path.is_file()
	)
	if not route_graph_files:
		raise FileNotFoundError(
			"No case-study route graphs were found in "
			f"{route_directory}; run Route_Construction_Timetable.py first."
		)
	return route_graph_files


def _case_study_selection_label(route_graph_file):
	stem = Path(route_graph_file).stem
	prefix = DEFAULT_ROUTE_GRAPH_FILE.stem
	if stem.startswith(f"{prefix}_"):
		label = stem[len(prefix) + 1:]
	else:
		label = stem
	label = re.sub(
		r"(\d{2})-(\d{2})-\d{2}_to_(\d{2})-(\d{2})-\d{2}",
		r"\1:\2-\3:\4",
		label,
	)
	return label.replace("_", " ")


def _filter_schedules_for_route_graph(route_graph_file):
	stem = Path(route_graph_file).stem
	return stem.startswith(DEFAULT_ROUTE_GRAPH_FILE.stem)


def select_optimization_model(route_graph_files=None, selection=None):
	"""Choose one available case-study route graph for optimization."""
	if route_graph_files is None:
		route_graph_files = available_optimization_route_graphs()
	else:
		route_graph_files = sorted(Path(path) for path in route_graph_files)
	if not route_graph_files:
		raise FileNotFoundError("No case-study route graphs are available.")

	legacy_models = {
		"standard": DEFAULT_ROUTE_GRAPH_FILE,
		"core-two-stops-17-18":
			DEFAULT_CORE_TWO_STOPS_17_18_ROUTE_GRAPH_FILE,
		"standard-without-additional-routes":
			DEFAULT_NO_ADDITIONAL_ROUTE_GRAPH_FILE,
		"core-two-stops-17-18-without-additional-routes":
			DEFAULT_CORE_TWO_STOPS_17_18_NO_ADDITIONAL_ROUTE_GRAPH_FILE,
	}

	def resolve_selection(value):
		if value in legacy_models:
			target = legacy_models[value]
			for index, route_graph_file in enumerate(route_graph_files, start=1):
				if route_graph_file == target:
					return route_graph_file
			raise ValueError(
				f"The selected case study is not available: {target}"
			)
		if value.isdigit():
			index = int(value)
			if 1 <= index <= len(route_graph_files):
				return route_graph_files[index - 1]
		for route_graph_file in route_graph_files:
			if value in (
				route_graph_file.name,
				route_graph_file.stem,
				str(route_graph_file),
			):
				return route_graph_file
		raise ValueError("Selection does not match an available case study.")

	if selection is not None:
		route_graph_file = resolve_selection(str(selection).strip())
		return (
			route_graph_file,
			_filter_schedules_for_route_graph(route_graph_file),
		)

	while True:
		print("Select a case study to optimize:")
		for choice, route_graph_file in enumerate(route_graph_files, start=1):
			print(
				f"  {choice}. {_case_study_selection_label(route_graph_file)} "
				f"({route_graph_file.name})"
			)
		choice = input(
			f"Enter a number from 1 to {len(route_graph_files)}: "
		).strip()
		try:
			route_graph_file = resolve_selection(choice)
		except ValueError:
			print(
				f"Invalid choice. Enter a number from 1 to "
				f"{len(route_graph_files)}."
			)
			continue
		return (
			route_graph_file,
			_filter_schedules_for_route_graph(route_graph_file),
		)


def select_arnhem_platform_assignment():
	"""Prompt independently for the Arnhem Centraal platform assignment."""
	choice = _prompt_case_study_choice(
		"Arnhem Centraal Routing:",
		{"A": "Normal", "B": "Alternate"},
	)
	return "standard" if choice == "A" else "alternate"


def _prompt_case_study_choice(question, options):
	while True:
		print(question)
		for letter, label in options.items():
			print(f"{letter}. {label}")
		choice = input("Enter your choice: ").strip().upper()
		if choice in options:
			return choice
		print(f"Invalid choice. Enter one of {', '.join(options)}.")


def select_case_study_preferences(
	route_directory=None,
	arnhem_assignment=None,
):
	"""Prompt for train cohorts, time window, and Arnhem routing."""
	route_directory = (
		INTERNAL_ROUTES_DIR
		if route_directory is None
		else Path(route_directory)
	)
	maglev_selection = {
		"A": "none",
		"B": "odd",
		"C": "all",
	}[_prompt_case_study_choice(
		"How many maglev trains:",
		{
			"A": "None",
			"B": "only odd-numbered",
			"C": "all",
		},
	)]
	freight_selection = {
		"A": "none",
		"B": "odd",
		"C": "all",
	}[_prompt_case_study_choice(
		"How many freight trains:",
		{
			"A": "None",
			"B": "only odd-numbered",
			"C": "all",
		},
	)]
	window_choice = _prompt_case_study_choice(
		"Time window:",
		{
			"A": "16:00-19:00",
			"B": "17:00-18:00",
		},
	)
	time_window_suffix = {
		"A": "16-00-00_to_19-00-00",
		"B": "17-00-00_to_18-00-00",
	}[window_choice]
	if arnhem_assignment is None:
		arnhem_assignment = select_arnhem_platform_assignment()
	if arnhem_assignment not in {"standard", "alternate"}:
		raise ValueError(
			f"Unknown Arnhem Centraal routing {arnhem_assignment!r}"
		)

	route_graph_file = case_study_route_graph_path(
		route_directory / DEFAULT_ROUTE_GRAPH_FILE.name,
		maglev_selection,
		freight_selection,
		time_window_suffix,
		arnhem_assignment == "alternate",
	)
	if not route_graph_file.is_file():
		raise FileNotFoundError(
			f"No route graph exists for the selected case study: "
			f"{route_graph_file}. Run Route_Construction_Timetable.py "
			"to generate all case-study variants."
		)
	return route_graph_file, True


def route_graph_file_for_arnhem_assignment(route_graph_file, assignment):
	"""Select the matching standard or alternate Arnhem route graph."""
	if assignment not in {"standard", "alternate"}:
		raise ValueError(
			f"Unknown Arnhem Centraal platform assignment {assignment!r}"
		)
	route_graph_file = Path(route_graph_file)
	alternate_suffix = "_arnhem_alternate"
	is_alternate = route_graph_file.stem.endswith(alternate_suffix)
	if assignment == "alternate":
		if is_alternate:
			return route_graph_file
		new_stem = f"{route_graph_file.stem}{alternate_suffix}"
	else:
		if not is_alternate:
			return route_graph_file
		new_stem = route_graph_file.stem[:-len(alternate_suffix)]
	return route_graph_file.with_name(f"{new_stem}{route_graph_file.suffix}")


def running_time_files_for_route_graph(route_graph_file):
	"""Select running-time and braking data calculated for the chosen graph."""
	route_graph_stem = Path(route_graph_file).stem
	base_stem = DEFAULT_ROUTE_GRAPH_FILE.stem
	if route_graph_stem == base_stem:
		case_suffix = ""
	elif route_graph_stem.startswith(f"{base_stem}_"):
		case_suffix = route_graph_stem[len(base_stem):]
	else:
		case_suffix = f"_{route_graph_stem}"
	return (
		INTERNAL_RUNNING_TIME_DIR
		/ f"running_time_between_nodes{case_suffix}.parquet",
		INTERNAL_RUNNING_TIME_DIR
		/ f"braking_times_by_node{case_suffix}.parquet",
	)


class event:
	def __init__(
		self,
		event_id,
		is_initial,
		service_id_internal,
		service_id_external,
		location_id,
		event_type,
		train_type=None,
		train_model=None,
		initial_time=None,
		route_id=None,
		related_route_id=None,
		node=None,
		endpoint_type="station",
		visit_index=None,
	):
		self.event_id = event_id
		self.service_id_internal = service_id_internal
		self.service_id_external = service_id_external
		self.location_id = location_id
		self.event_type = event_type
		self.is_initial = is_initial
		self.train_type = train_type
		self.train_model = train_model
		self.scheduled_time = initial_time
		self.initial_time = initial_time
		self.route_id = route_id
		self.related_route_id = related_route_id
		self.node = node
		self.endpoint_type = endpoint_type
		self.visit_index = visit_index
		self.window_min: int | None = None
		self.window_max: int | None = None

	@property
	def event_key(self) -> EventKey:
		if self.route_id is None:
			raise ValueError("An event must have a route ID")
		return (
			int(self.event_id),
			int(self.location_id),
			str(self.event_type),
			bool(self.is_initial),
			str(self.train_type),
			int(self.initial_time or 0),
			str(self.route_id),
		)

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--model",
		help=(
			"Select an available route graph by menu number, filename, or "
			"filename stem, bypassing the case-study preference questions."
		),
	)
	parser.add_argument(
		"--arnhem-platforms",
		choices=("standard", "alternate"),
		help=(
			"Override the Arnhem routing choice when selecting a case study."
		),
	)
	parser.add_argument(
		"--route-graph-file",
		default=None,
		help=(
			"Route-graph pickle to optimize directly, bypassing case-study "
			"selection."
		),
	)
	parser.add_argument(
		"--filter-schedules-to-route-graphs",
		action="store_true",
		help=(
			"Keep only schedule rows corresponding to the selected route "
			"graphs; use this when optimizing a deliberately filtered route set."
		),
	)
	parser.add_argument(
		"--population-size",
		type=int,
		default=100,
		help="Number of train-order chromosomes in each GA generation.",
	)
	parser.add_argument(
		"--generations",
		type=int,
		default=1000,
		help="Number of genetic algorithm generations to run.",
	)
	parser.add_argument(
		"--crossover-rate",
		type=float,
		default=0.65,
		help="Probability of order-preserving crossover (0 to 1).",
	)
	parser.add_argument(
		"--mutation-rate",
		type=float,
		default=0.05,
		help="Probability of swapping two train IDs in a chromosome (0 to 1).",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=None,
		help="Random seed for reproducible genetic algorithm runs.",
	)
	parser.add_argument(
		"--progress-interval",
		type=int,
		default=10,
		help="Print GA progress every N generations (default: 10).",
	)
	parser.add_argument(
		"--initial-event-times-file",
		type=Path,
		default=None,
		help=(
			"Optional prior event-time Parquet used to seed the GA; its event "
			"IDs and route/event/location identities must match exactly."
		),
	)
	parser.add_argument(
		"--prioritize-high-priority",
		action="store_true",
		help="Seed part of the initial population with high-priority trains first.",
	)
	parser.add_argument(
		"--time-limit",
		type=float,
		default=3600.0,
		help="Maximum wall-clock time in seconds for LP fitness evaluations.",
	)
	args = parser.parse_args()
	if args.route_graph_file is not None:
		if args.model is not None or args.arnhem_platforms is not None:
			parser.error(
				"--route-graph-file cannot be combined with --model or "
				"--arnhem-platforms"
			)
		route_graph_file = args.route_graph_file
		filter_schedules_to_route_graphs = (
			args.filter_schedules_to_route_graphs
		)
	else:
		if args.model is not None:
			(
				route_graph_file,
				filter_schedules_to_route_graphs,
			) = select_optimization_model(selection=args.model)
			if args.arnhem_platforms is not None:
				route_graph_file = route_graph_file_for_arnhem_assignment(
					route_graph_file,
					args.arnhem_platforms,
				)
		else:
			(
				route_graph_file,
				filter_schedules_to_route_graphs,
			) = select_case_study_preferences(
				arnhem_assignment=args.arnhem_platforms,
			)
		if not Path(route_graph_file).is_file():
			raise FileNotFoundError(route_graph_file)
	main(
		route_graph_file=route_graph_file,
		filter_schedules_to_route_graphs=filter_schedules_to_route_graphs,
		population_size=args.population_size,
		generations=args.generations,
		crossover_rate=args.crossover_rate,
		mutation_rate=args.mutation_rate,
		seed=args.seed,
		progress_interval=args.progress_interval,
		initial_event_times_file=args.initial_event_times_file,
		prioritize_high_priority=args.prioritize_high_priority,
		time_limit=args.time_limit,
	)
