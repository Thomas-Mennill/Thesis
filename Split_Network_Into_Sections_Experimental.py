import bisect
import heapq
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict, deque

import geopandas as gpd
import folium
import networkx as nx
import pandas as pd
from branca.element import Element
from shapely.geometry import (
	LineString,
	MultiLineString,
	MultiPolygon,
	Point,
	Polygon,
)
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

from project_paths import (
    INPUT_NETWORK_DIR,
    MAPS_DIR,
    OUTPUT_NETWORK_SPLIT_DIR,
    cleanup_stale_output_files,
    clear_generated_output_directory,
    ensure_parent_directory,
)

INPUT_FILE = INPUT_NETWORK_DIR / "NL_Railway_Data_Signals.geojson"
SPEED_LIMIT_SOURCE_FILE = INPUT_NETWORK_DIR / "NL_Railway_Data_2.geojson"
OUTPUT_FILTERED_DATA = OUTPUT_NETWORK_SPLIT_DIR / "third_try_filtered_data.geojson"
OUTPUT_NON_TRACK_DATA = OUTPUT_NETWORK_SPLIT_DIR / "third_try_non_track_data.geojson"
OUTPUT_COMPONENT_FOLDER = OUTPUT_NETWORK_SPLIT_DIR / "between_station_sections"
OUTPUT_STATION_FOLDER = OUTPUT_NETWORK_SPLIT_DIR / "station_nodes"
OUTPUT_NETWORK_MAP = MAPS_DIR / "redefined_network_map.html"
OUTPUT_PLATFORM_ENDPOINT_DIAGNOSTIC_MAP = MAPS_DIR / (
	"platform_endpoint_diagnostic_map.html"
)
OUTPUT_STATION_BOUNDARY_ORIGIN_DIAGNOSTIC_MAP = (
	MAPS_DIR / "station_boundary_origin_diagnostic_map.html"
)
OUTPUT_STATION_BOUNDARY_GEOMETRY_POINTS_MAP = (
	MAPS_DIR / "station_boundary_geometry_points_map.html"
)
PROJECTED_CRS = "EPSG:28992"
TRACK_LOCATION_DISTANCE_M = 10
STATION_SEARCH_DISTANCE_M = 500
PLATFORM_END_DISTANCE_M = 4
PLATFORM_END_CANDIDATE_DISTANCE_M = 4
MAX_PLATFORM_END_CORNER_DISTANCE_M = 6
PLATFORM_TRACK_ASSIGNMENT_DISTANCE_M = 4
PLATFORM_CORNERS_PER_PLATFORM = 2
# CASE-STUDY CUSTOM RULE: Remove these incorrect Amsterdam Centraal platform
# components from the input station geometry.
CUSTOM_PLATFORM_COMPONENT_DELETIONS = (
	("Amsterdam Centraal", "2b", (2, 3)),
)
# CASE-STUDY CUSTOM RULE: These station/platform pairs need a non-default
# number of platform corner points to preserve their track geometry.
PLATFORM_CORNER_COUNT_EXCEPTIONS = {
	("utrecht centraal", "12"): 3,
	("elst", "1"): 4,
	("maarn", "1"): 3,
}
PLATFORM_CORNER_PREFERRED_MAX_ANGLE_DEGREES = 100
PLATFORM_CORNER_FALLBACK_MAX_ANGLE_DEGREES = 135
PLATFORM_MIN_EDGE_WIDTH_RATIO = 0.25
PLATFORM_END_PARALLEL_TOLERANCE_DEGREES = 5
PLATFORM_END_PARALLELISM_THRESHOLD = math.cos(math.radians(
	PLATFORM_END_PARALLEL_TOLERANCE_DEGREES
))
PLATFORM_END_JUNCTION_DISTANCE_M = 80
PLATFORM_END_CONSOLIDATION_DISTANCE_M = 10
PLATFORM_END_PATH_DISTANCE_M = 1_000
STATION_BOUNDARY_LINE_EXTENSION_M = 100
PLATFORM_SHARED_LOCATION_TOLERANCE_M = 0.001
MAX_STATION_PAIR_DISTANCE_M = 50_000
MAX_STATION_COMPONENT_DIAMETER_M = 2_000
REMOVED_ATTRIBUTES = frozenset({
	"wikidata", "wifi:operator", "wheelchair", "wheelchair:description",
	"air_conditioning", "wikimedia_commons", "wikipedia", "addr:city",
	"addr:country", "addr:housenumber", "addr:postcode", "addr:street",
	"brand", "bridge:wikipedia", "bridge:structure", "bridge:material",
	"bridge:movable", "bridge:name", "bridge:start_date", "building",
	"building:material", "check_date:wheelchair", "check_date",
	"access:conditional", "alt_name", "alt_name:-1999-05-30", "attraction",
	"comment", "construction", "covered", "construction:railway:etcs",
	"cutting", "cutting:name", "departures_board", "description",
	"description:ProRail", "description:nl", "designation", "detail",
	"disused:railway", "drinking_water",
	"drinking_water:refill:self_service", "ele", "embankment",
	"embankment:name", "entrance", "fixme", "gauge", "height", "iata",
	"image", "internet_access", "internet_access:fee",
	"internet_access:operator", "internet_access:ssid", "layer", "level",
	"loc_name", "local_name", "material", "name:ar", "name:ckb", "name:de",
	"name:el", "name:es", "name:etymology:wikidata", "name:fa", "name:fr",
	"name:fy", "name:ja", "name:ko", "name:nl", "name:pnb", "name:ru",
	"name:ur", "name:zh", "name:zh-Hant", "network", "network:short",
	"network:subway", "network:train", "network:wikidata",
	"network:wikipedia", "not:building", "not:network:wikidata", "note:nl",
	"note:start_date", "note", "note:NL", "opening_date", "opening_hours",
	"operator", "operator:short", "operator:subway", "operator:train",
	"operator:website", "operator:wikidata", "outdoor_seating", "old_name",
	"old_name:-1997", "old_name:-1999-05-30", "old_name:-2000-05-29",
	"old_name:-2015-11-19", "old_name:-2019-12-15", "old_name:1863-2015",
	"old_name:1866-1989", "old_name:1866-2015", "old_name:1867-2016",
	"old_name:1868-1999", "old_name:1881-1921", "old_name:1885-1921",
	"old_name:1921-1955", "old_name:1969-2010", "old_name:1971-2015",
	"old_name:1985-2006", "proposed:bridge", "proposed:electrified",
	"proposed:frequency", "proposed:voltage", "ruins", "source",
	"source:ProRail", "source:date", "source:height", "source:height:date",
	"source:name", "spotpass", "start_date", "subway",
	"supervised", "toilets", "toilets:wheelchair", "tunnel", "tunnel:name",
	"tunnel:wikipedia", "usage", "voltage", "website", "workrules",
	"ref:DB_Netz_AG", "ref:FR:sncf:resarail", "ref:FR:uic8", "ref:ProRail",
	"ref:ProRailID", "ref:ProRailSpoortak", "ref:bag", "ref:crs",
})


def is_yes(value):
	return str(value).strip().lower() == "yes"


def feature_name(row):
	for column in ("name", "official_name", "uic_name", "@id"):
		value = row.get(column)
		if value is not None and str(value).strip() and str(value).lower() != "nan":
			return str(value).strip()
	return "None"


def normalized_platform_numbers(value):
	if value is None:
		return set()
	numbers = set()
	for part in str(value).split(";"):
		match = re.fullmatch(
			r"(?:spoor\s*)?(\d+)\s*([a-z]?)",
			part.strip(),
			flags=re.IGNORECASE,
		)
		if match is not None:
			numbers.add(
				f"{int(match.group(1))}{match.group(2).casefold()}"
			)
	return numbers


def platform_number_groups(platform):
	for column in ("local_ref", "ref", "name"):
		numbers = normalized_platform_numbers(platform.get(column))
		if numbers:
			return {
				re.sub(r"[a-z]$", "", number)
				for number in numbers
			}
	return set()


def platform_corner_count_for(station_name, platform):
	station_name = str(station_name).strip().casefold()
	exception_counts = [
		corner_count
		for (exception_station, platform_number), corner_count
		in PLATFORM_CORNER_COUNT_EXCEPTIONS.items()
		if (
			station_name == exception_station
			and platform_number in platform_number_groups(platform)
		)
	]
	return max(exception_counts, default=PLATFORM_CORNERS_PER_PLATFORM)


def platform_polygon_indexes_to_remove(data, tracks):
	"""Find unnumbered or track-isolated platform polygons."""
	track_geometries = []
	for _, track in tracks.iterrows():
		track_geometry = track.geometry
		if track_geometry is None or track_geometry.is_empty:
			continue
		track_geometries.append(track_geometry)
	track_tree = STRtree(track_geometries) if track_geometries else None

	indexes_to_remove = []
	platforms = data[data["railway"].eq("platform")]
	for index, platform in platforms.iterrows():
		geometry = platform.geometry
		if not isinstance(geometry, (Polygon, MultiPolygon)):
			continue
		numbers = set()
		for column in ("local_ref", "ref", "name"):
			numbers = normalized_platform_numbers(platform.get(column))
			if numbers:
				break
		if not numbers:
			indexes_to_remove.append(index)
			continue

		vertices = [
			Point(coordinate[:2])
			for part in polygon_parts(geometry)
			for coordinate in list(part.exterior.coords)[:-1]
		]
		has_adjacent_track = False
		if track_tree is not None:
			for vertex in vertices:
				candidate_indexes = track_tree.query(
					vertex.buffer(
						MAX_PLATFORM_END_CORNER_DISTANCE_M
					).envelope,
					predicate="intersects",
				)
				for candidate_index in candidate_indexes:
					candidate_index = int(candidate_index)
					if (
						vertex.distance(
							track_geometries[candidate_index]
						)
						<= MAX_PLATFORM_END_CORNER_DISTANCE_M
					):
						has_adjacent_track = True
						break
				if has_adjacent_track:
					break
		if not has_adjacent_track:
			indexes_to_remove.append(index)
	return indexes_to_remove


def non_heavy_rail_platform_indexes(data):
	"""Return platforms explicitly associated with tram, metro, or light rail."""
	platforms = data[data["railway"].eq("platform")]
	non_rail_platforms = (
		platforms["tram"].map(is_yes)
		| platforms["subway"].map(is_yes)
		| platforms["light_rail"].map(is_yes)
	)
	return platforms.index[non_rail_platforms]


def line_parts(geometry):
	if geometry is None or geometry.is_empty:
		return []
	if geometry.geom_type == "LineString":
		return [geometry]
	if geometry.geom_type == "MultiLineString":
		return list(geometry.geoms)
	return []


def point_parts(geometry):
	if geometry is None or geometry.is_empty:
		return []
	if geometry.geom_type == "Point":
		return [geometry]
	if geometry.geom_type in {"LineString", "LinearRing"}:
		coordinates = list(geometry.coords)
		return [
			Point(coordinates[0]),
			Point(coordinates[-1]),
		]
	return [
		point
		for part in getattr(geometry, "geoms", ())
		for point in point_parts(part)
	]


def insert_points_into_edge_geometry(coordinates, points):
	"""Insert projected points between their immediate edge-geometry neighbours."""
	coordinates = list(coordinates)
	if len(coordinates) < 2 or not points:
		return coordinates

	insertions_by_segment = defaultdict(list)
	for segment_index, (first, second) in enumerate(
		zip(coordinates, coordinates[1:])
	):
		segment = LineString([first[:2], second[:2]])
		for point in points:
			point_geometry = Point(point)
			if segment.distance(point_geometry) > 1e-7:
				continue
			position = segment.project(point_geometry)
			if position <= 1e-7 or segment.length - position <= 1e-7:
				continue
			insertions_by_segment[segment_index].append(
				(position, tuple(point))
			)

	result = []
	for segment_index, coordinate in enumerate(coordinates[:-1]):
		result.append(coordinate)
		previous_point = Point(coordinate[:2])
		for _, point in sorted(insertions_by_segment[segment_index]):
			if previous_point.distance(Point(point)) <= 1e-7:
				continue
			result.append(point)
			previous_point = Point(point)
	result.append(coordinates[-1])
	return result


def collect_edge_geometry_point_records(graph):
	return [
		{
			"geometry": Point(coordinate[:2]),
			"edge_id": str(
				edge_data.get(
					"edge_id",
					f"{first}-{second}-{edge_key}",
				)
			),
			"vertex_index": vertex_index,
			"is_graph_node": (
				float(coordinate[0]),
				float(coordinate[1]),
			) in graph,
		}
		for first, second, edge_key, edge_data in graph.edges(
			keys=True, data=True
		)
		for vertex_index, coordinate in enumerate(
			edge_data.get("geometry", [])
		)
	]


def serializable_attributes(row):
	attributes = {}
	for column, value in row.items():
		if column == "geometry" or column in REMOVED_ATTRIBUTES:
			continue
		if value is None:
			attributes[column] = None
			continue
		try:
			if value != value:
				attributes[column] = None
				continue
		except (TypeError, ValueError):
			pass
		if hasattr(value, "item"):
			try:
				value = value.item()
			except Exception:
				value = str(value)
		attributes[column] = value
	return attributes


def remove_platform_closest_to_station(data, station_name):
	"""Remove the nearest platform assigned to a named heavy-rail station."""
	if "train" not in data.columns:
		print(
			f"[Progress] No platform removed for {station_name!r}; "
			"train-station tags are unavailable."
		)
		return data
	station_mask = (
		data["railway"].eq("station")
		& data["train"].map(is_yes)
		& data.apply(feature_name, axis=1).eq(station_name)
	)
	station_features = data[station_mask]
	if station_features.empty:
		print(
			f"[Progress] No platform removed for {station_name!r}; "
			"no heavy-rail station was found."
		)
		return data

	platforms = data.loc[
		data["railway"].eq("platform")
		& ~data.index.isin(non_heavy_rail_platform_indexes(data))
	]
	if platforms.empty:
		print(
			f"[Progress] No platform removed for {station_name!r}; "
			"no heavy-rail platforms were found."
		)
		return data

	platform_station_names = station_platform_names(data)[1]
	platforms = platforms.loc[[
		index
		for index in platforms.index
		if platform_station_names.get(index) == station_name
	]]
	if platforms.empty:
		print(
			f"[Progress] No platform removed for {station_name!r}; "
			"no platforms were assigned to it."
		)
		return data

	metric_data = data.to_crs(PROJECTED_CRS)
	station_geometry = metric_data.loc[
		station_features.index, "geometry"
	].iloc[0]
	distances = metric_data.loc[
		platforms.index, "geometry"
	].distance(station_geometry)
	platform_index = distances.idxmin()
	filtered = data.drop(index=platform_index).copy()
	print(
		f"[Progress] Removed platform {platform_index!r}, closest to "
		f"{station_name!r} ({distances.loc[platform_index]:.1f} m)."
	)
	return filtered


def filter_input_features(data):
	"""Filter non-heavy-rail features and unpaired platform polygons early."""
	print(f"[Progress] Filtering {len(data):,} input features...")
	railway = (
		data["railway"]
		.astype("string")
		.fillna("")
		.str.strip()
		.str.casefold()
	)
	non_heavy_rail_features = railway.isin({
		"tram", "subway", "light_rail",
	})
	non_heavy_rail_tracks = railway.eq("rail") & (
		data["tram"].map(is_yes)
		| data["subway"].map(is_yes)
		| data["light_rail"].map(is_yes)
	)
	non_rail_platform_indexes = non_heavy_rail_platform_indexes(data)
	early_excluded_indexes = data.index[
		non_heavy_rail_features | non_heavy_rail_tracks
	].union(non_rail_platform_indexes)
	filtered = data.drop(index=early_excluded_indexes).copy()
	print(
		f"[Progress] Removed {len(early_excluded_indexes):,} non-heavy-rail "
		"features before spatial filtering."
	)

	metric_data = filtered.to_crs(PROJECTED_CRS)
	tracks = metric_data[metric_data["railway"].eq("rail")]
	if tracks.empty:
		raise ValueError("The input contains no railway=rail features")
	unpaired_platform_indexes = platform_polygon_indexes_to_remove(
		metric_data,
		tracks,
	)
	if unpaired_platform_indexes:
		filtered = filtered.drop(index=unpaired_platform_indexes).copy()
		metric_data = metric_data.drop(
			index=unpaired_platform_indexes
		).copy()
	print(
		f"[Progress] Removed {len(unpaired_platform_indexes):,} unnumbered, "
		"unconnected, or mismatched platform polygons before corner processing."
	)

	track_union = tracks.geometry.union_all()
	signals = metric_data[metric_data["railway"].eq("signal")]
	signal_distance = signals.geometry.distance(track_union)
	distant_signal_indexes = signal_distance[
		signal_distance > TRACK_LOCATION_DISTANCE_M
	].index

	filtered = filtered.drop(index=distant_signal_indexes).copy()
	filtered = remove_platform_closest_to_station(
		filtered,
		"Strandvliet",
	)
	filtered = filtered.drop(
		columns=[
			column for column in filtered.columns
			if column in REMOVED_ATTRIBUTES
		],
		errors="ignore",
	)
	print(
		f"Filtered {len(distant_signal_indexes)} distant signals after "
		"early non-heavy-rail exclusion."
	)
	return filtered.to_crs(PROJECTED_CRS)


def station_platform_names(data):
	"""Assign each retained platform to its nearest named train station."""
	print("[Progress] Associating railway platforms with stations...")
	stations = data[data["railway"].eq("station")].copy()
	stations = stations[stations["train"].map(is_yes)]
	platforms = data[data["railway"].eq("platform")].copy()
	print(
		f"[Progress] Found {len(stations):,} train stations and "
		f"{len(platforms):,} platforms."
	)
	if stations.empty or platforms.empty:
		print("[Progress] No stations or platforms available for association.")
		return platforms, {}

	station_points = stations.copy()
	station_points["station_name"] = station_points.apply(feature_name, axis=1)
	joined = gpd.sjoin_nearest(
		platforms[["geometry"]],
		station_points[["geometry", "station_name"]],
		how="left",
		distance_col="station_distance_m",
	)
	print(
		f"[Progress] Associated {joined['station_name'].notna().sum():,}/"
		f"{len(joined):,} platforms with named stations."
	)
	return platforms, joined["station_name"].to_dict()


def remove_utrecht_platform_source_row(data, platform_station_names_by_index):
	"""Exclude Utrecht Centraal's platform feature with source row index 19."""
	index = 19
	if index not in data.index:
		print(
			"[Progress] Utrecht Centraal platform source row 19 was already "
			"absent after filtering."
		)
		return data

	platform = data.loc[index]
	if (
		platform.get("railway") != "platform"
		or platform_station_names_by_index.get(index) != "Utrecht Centraal"
		or "4" not in platform_number_groups(platform)
	):
		raise ValueError(
			"Source row 19 no longer identifies Utrecht Centraal platform 4."
		)
	filtered = data.drop(index=index).copy()
	print(
		"[Progress] Removed Utrecht Centraal platform source row 19 "
		"(platform number 4)."
	)
	return filtered


def _source_feature_id(row):
	for key in ("@id", "id"):
		value = row.get(key)
		if value is None or pd.isna(value):
			continue
		value = str(value).strip()
		if value:
			return value
	return None


def _is_missing_source_value(value):
	if value is None:
		return True
	try:
		missing = pd.isna(value)
	except (TypeError, ValueError):
		missing = False
	if not hasattr(missing, "__len__") and bool(missing):
		return True
	return isinstance(value, str) and not value.strip()


def supplement_platform_features(
	data,
	platform_source,
	source_name=SPEED_LIMIT_SOURCE_FILE,
):
	"""Prefer fallback platform geometry and add platform IDs absent in data."""
	if data.crs is None or platform_source.crs is None:
		raise ValueError("Both platform source datasets must define a CRS")
	if platform_source.crs != data.crs:
		platform_source = platform_source.to_crs(data.crs)

	enriched = data.copy()
	for column in platform_source.columns:
		if column not in enriched.columns:
			enriched[column] = None
	if "platform_source_dataset" not in enriched.columns:
		enriched["platform_source_dataset"] = None
	primary_platform_indices = {}
	for index, row in enriched.iterrows():
		if str(row.get("railway", "")).strip().casefold() != "platform":
			continue
		feature_id = _source_feature_id(row)
		if feature_id is not None:
			primary_platform_indices.setdefault(feature_id, []).append(index)

	added_rows = []
	updated_count = 0
	for _, fallback_row in platform_source.iterrows():
		if (
			str(fallback_row.get("railway", "")).strip().casefold()
			!= "platform"
		):
			continue
		feature_id = _source_feature_id(fallback_row)
		if feature_id is None:
			continue

		primary_indices = primary_platform_indices.get(feature_id)
		if not primary_indices:
			new_row = fallback_row.copy()
			new_row["platform_source_dataset"] = str(source_name)
			added_rows.append(new_row)
			primary_platform_indices[feature_id] = []
			continue

		for index in primary_indices:
			enriched.at[index, "geometry"] = fallback_row.geometry
			for column, value in fallback_row.items():
				if column == "geometry":
					continue
				if _is_missing_source_value(enriched.at[index, column]):
					if (
						isinstance(value, str)
						and not pd.api.types.is_object_dtype(
							enriched[column].dtype
						)
						and not pd.api.types.is_string_dtype(
							enriched[column].dtype
						)
					):
						enriched[column] = enriched[column].astype(object)
					enriched.at[index, column] = value
			enriched.at[index, "platform_source_dataset"] = str(source_name)
		updated_count += 1

	if added_rows:
		enriched = gpd.GeoDataFrame(
			pd.concat(
				[enriched, pd.DataFrame(added_rows)],
				ignore_index=True,
				sort=False,
			),
			geometry="geometry",
			crs=data.crs,
		)
	return enriched, updated_count, len(added_rows)


def supplement_missing_speed_limits(
	data,
	speed_limit_source,
	source_name=SPEED_LIMIT_SOURCE_FILE,
):
	"""Fill missing source speed tags by matching stable OSM feature IDs."""
	feature_ids_needing_speed = set()
	for _, row in data.iterrows():
		speed_limit = row.get("maxspeed")
		if (
			speed_limit is not None
			and not pd.isna(speed_limit)
			and str(speed_limit).strip()
		):
			continue
		feature_id = _source_feature_id(row)
		if feature_id is not None:
			feature_ids_needing_speed.add(feature_id)
	supplemental_speed_by_id = {}
	for _, row in speed_limit_source.iterrows():
		feature_id = _source_feature_id(row)
		if feature_id not in feature_ids_needing_speed:
			continue
		speed_limit = row.get("maxspeed")
		if speed_limit is None or pd.isna(speed_limit) or not str(speed_limit).strip():
			continue
		speed_limit = str(speed_limit).strip()
		previous = supplemental_speed_by_id.get(feature_id)
		if previous is not None and previous != speed_limit:
			raise ValueError(
				f"Conflicting supplemental maxspeed values for "
				f"{feature_id!r}: {previous!r} and {speed_limit!r}"
			)
		supplemental_speed_by_id[feature_id] = speed_limit

	enriched = data.copy()
	if "maxspeed" not in enriched.columns:
		enriched["maxspeed"] = None
	if "maxspeed_source_dataset" not in enriched.columns:
		enriched["maxspeed_source_dataset"] = None
	for index, row in enriched.iterrows():
		current_speed = row.get("maxspeed")
		if (
			current_speed is not None
			and not pd.isna(current_speed)
			and str(current_speed).strip()
		):
			continue
		feature_id = _source_feature_id(row)
		if feature_id is None:
			continue
		supplemental_speed = supplemental_speed_by_id.get(feature_id)
		if supplemental_speed is None:
			continue
		enriched.at[index, "maxspeed"] = supplemental_speed
		enriched.at[index, "maxspeed_source_dataset"] = str(source_name)
	return enriched


def remove_custom_platform_components(data, platform_station_names_by_index):
	"""Remove configured platform components while retaining other components."""
	filtered = data.copy()
	platforms = filtered[filtered["railway"].eq("platform")]
	for station_name, platform_number, component_numbers in (
		CUSTOM_PLATFORM_COMPONENT_DELETIONS
	):
		matching_indexes = [
			index
			for index, platform in platforms.iterrows()
			if (
				platform_station_names_by_index.get(index) == station_name
				and any(
					platform_number in normalized_platform_numbers(
						platform.get(column)
					)
					for column in ("local_ref", "ref", "name")
				)
			)
		]
		if not matching_indexes:
			print(
				f"[Progress] {station_name} platform {platform_number} "
				"was already absent before custom component deletion."
			)
			continue
		if len(matching_indexes) != 1:
			raise ValueError(
				f"Expected one {station_name} platform {platform_number} "
				f"feature for custom component deletion; found "
				f"{len(matching_indexes)}."
			)

		index = matching_indexes[0]
		geometry = filtered.at[index, "geometry"]
		parts = list(polygon_parts(geometry))
		if (
			geometry is None
			or geometry.is_empty
			or max(component_numbers) > len(parts)
			or len(parts) <= len(component_numbers)
		):
			raise ValueError(
				f"{station_name} platform {platform_number} no longer has "
				"the expected polygon components."
			)
		remaining_parts = [
			part for part_index, part in enumerate(parts, start=1)
			if part_index not in component_numbers
		]
		filtered.at[index, "geometry"] = MultiPolygon(remaining_parts)
		platforms = filtered[filtered["railway"].eq("platform")]
		print(
			f"[Progress] Removed components "
			f"{', '.join(map(str, component_numbers))} from "
			f"{station_name} platform {platform_number}."
		)
	return filtered


def train_station_geometries_by_name(data):
	"""Union named heavy-rail station geometries by station name."""
	geometries_by_name = defaultdict(list)
	for _, station in data[data["railway"].eq("station")].iterrows():
		if (
			is_yes(station.get("train"))
			and station.geometry is not None
			and not station.geometry.is_empty
		):
			geometries_by_name[feature_name(station)].append(
				station.geometry
			)
	return {
		name: unary_union(geometries)
		for name, geometries in geometries_by_name.items()
	}


def add_graph_node(graph, node, **attributes):
	"""Add a graph node while preserving a monotonic, stable node ID."""
	node_exists = node in graph
	node_attributes = graph.nodes[node] if node_exists else None
	if node_attributes is None or "node_id" not in node_attributes:
		next_node_id = graph.graph.get("_next_node_id")
		if next_node_id is None:
			existing_ids = [
				attrs["node_id"]
				for _, attrs in graph.nodes(data=True)
				if isinstance(attrs.get("node_id"), int)
			]
			next_node_id = max(existing_ids, default=0) + 1
		graph.graph["_next_node_id"] = next_node_id + 1
		if node_attributes is None:
			graph.add_node(node, node_id=next_node_id, **attributes)
		else:
			node_attributes["node_id"] = next_node_id
			node_attributes.update({
				key: value for key, value in attributes.items()
				if key != "node_id"
			})
		return
	graph.nodes[node].update({
		key: value for key, value in attributes.items()
		if key != "node_id"
	})


def add_graph_edge(graph, first, second, **attributes):
	"""Add an edge while preserving a monotonic, stable edge ID."""
	add_graph_node(graph, first)
	add_graph_node(graph, second)
	if "edge_id" not in attributes:
		next_edge_id = graph.graph.setdefault("_next_edge_id", 1)
		attributes["edge_id"] = next_edge_id
		graph.graph["_next_edge_id"] = next_edge_id + 1
	else:
		graph.graph["_next_edge_id"] = max(
			graph.graph.get("_next_edge_id", 1),
			attributes["edge_id"] + 1,
		)
	return graph.add_edge(first, second, **attributes)


def split_graph_edges_at_points(
	graph,
	cuts_by_edge,
	merge_tolerance_m=0.001,
):
	"""Split graph edges at projected points and return merged-node aliases."""
	node_aliases = {}
	for edge_identifier, edge_cuts in cuts_by_edge.items():
		first, second, edge_key = edge_identifier
		if not graph.has_edge(first, second, edge_key):
			continue
		edge_data = graph[first][second][edge_key]
		coordinates = list(edge_data.get("geometry", []))
		if len(coordinates) < 2:
			continue
		forward_endpoint_distance = (
			Point(coordinates[0]).distance(Point(first))
			+ Point(coordinates[-1]).distance(Point(second))
		)
		reverse_endpoint_distance = (
			Point(coordinates[0]).distance(Point(second))
			+ Point(coordinates[-1]).distance(Point(first))
		)
		if reverse_endpoint_distance < forward_endpoint_distance:
			coordinates.reverse()
		if min(
			forward_endpoint_distance,
			reverse_endpoint_distance,
		) > 0.01:
			raise ValueError(
				f"Edge {edge_identifier!r} geometry endpoints do not match "
				"its graph nodes."
			)
		geometry = LineString(coordinates)
		if geometry.is_empty or geometry.length <= 0:
			continue

		cut_groups = []
		for _position, original_node in edge_cuts:
			node = original_node
			cut_point = nearest_points(Point(node), geometry)[1]
			position = geometry.project(cut_point)
			if Point(node).distance(cut_point) <= 1e-8:
				snapped_node = (float(node[0]), float(node[1]))
			else:
				snapped_node = (
					round(cut_point.x, 3),
					round(cut_point.y, 3),
				)
			if snapped_node != node:
				node_aliases[original_node] = snapped_node
			node = snapped_node
			if position <= merge_tolerance_m:
				node_aliases[original_node] = first
				node_aliases[node] = first
			elif geometry.length - position <= merge_tolerance_m:
				node_aliases[original_node] = second
				node_aliases[node] = second
			else:
				cut_groups.append((position, node, original_node))

		cut_groups.sort()
		merged_cut_groups = []
		for position, node, original_node in cut_groups:
			if (
				merged_cut_groups
				and position - merged_cut_groups[-1][0]
				<= merge_tolerance_m
			):
				merged_cut_groups[-1][1].append(node)
				node_aliases[original_node] = (
					merged_cut_groups[-1][1][0]
				)
			else:
				merged_cut_groups.append([position, [node]])
				node_aliases[original_node] = node

		if not merged_cut_groups:
			continue
		points = [(0.0, first)]
		for position, nodes in merged_cut_groups:
			representative = nodes[0]
			points.append((position, representative))
			for node in nodes:
				node_aliases[node] = representative
		points.append((geometry.length, second))

		vertex_positions = [0.0]
		for previous, current in zip(coordinates, coordinates[1:]):
			vertex_positions.append(
				vertex_positions[-1]
				+ Point(previous).distance(Point(current))
			)
		graph.remove_edge(first, second, edge_key)
		for (start_position, start_node), (end_position, end_node) in zip(
			points, points[1:]
		):
			if end_position - start_position <= merge_tolerance_m:
				continue
			segment_coordinates = [start_node]
			segment_coordinates.extend(
				coordinate
				for vertex_position, coordinate in zip(
					vertex_positions, coordinates
				)
				if (
					start_position + merge_tolerance_m < vertex_position
					< end_position - merge_tolerance_m
				)
			)
			segment_coordinates.append(end_node)
			segment = LineString(segment_coordinates)
			segment_data = dict(edge_data)
			segment_data.pop("edge_id", None)
			segment_data["geometry"] = list(segment.coords)
			segment_data["length_m"] = segment.length
			add_graph_edge(graph, start_node, end_node, **segment_data)
	return node_aliases


def switch_junction_nodes(graph):
	return [
		node
		for node, attributes in graph.nodes(data=True)
		if "switch" in attributes.get("retained_for", set())
	]


def platform_end_junction_nodes(graph):
	return [
		node
		for node, attributes in graph.nodes(data=True)
		if (
			(
				"switch" in attributes.get("retained_for", set())
				and graph.degree(node) != 2
			)
			or "rail_rail_crossing"
			in attributes.get("retained_for", set())
			or graph.degree(node) == 4
		)
	]


def remove_degree_two_switch_nodes(graph):
	"""Contract degree-two switch nodes without changing rail connectivity."""
	removed_nodes = set()
	for node, attributes in list(graph.nodes(data=True)):
		if (
			"switch" not in attributes.get("retained_for", set())
			or graph.degree(node) != 2
		):
			continue
		if contract_graph_node(graph, node):
			removed_nodes.add(node)
		else:
			print(
				f"[Warning] Kept degree-two switch node {node!r}; "
				"its incident edges could not be safely contracted."
			)
	return removed_nodes


def add_dataset_location_nodes(graph, data):
	"""Snap dataset switch and signal locations onto the rail graph."""
	edge_records = []
	for first, second, edge_key, edge_data in graph.edges(
		keys=True, data=True
	):
		coordinates = edge_data.get("geometry")
		if coordinates and len(coordinates) >= 2:
			edge_records.append((
				first,
				second,
				edge_key,
				LineString(coordinates),
			))
	if not edge_records:
		return

	edge_tree = STRtree([record[3] for record in edge_records])
	cuts_by_edge = defaultdict(list)
	node_causes = defaultdict(set)
	signal_directions_by_node = defaultdict(set)
	for _, feature in data[
		data["railway"].isin({"switch", "signal"})
	].iterrows():
		geometry = feature.geometry
		if geometry is None or geometry.is_empty or geometry.geom_type != "Point":
			continue
		cause = str(feature.get("railway"))
		if cause == "signal":
			main_signal = feature.get("railway:signal:main")
			if (
				main_signal is None
				or str(main_signal).strip().casefold()
				in {"", "nan", "none"}
			):
				continue
		edge_index = int(edge_tree.nearest(geometry))
		first, second, edge_key, edge_geometry = edge_records[edge_index]
		if edge_geometry.distance(geometry) > TRACK_LOCATION_DISTANCE_M:
			continue
		projected_point = nearest_points(geometry, edge_geometry)[1]
		position = edge_geometry.project(projected_point)
		node = (round(projected_point.x, 3), round(projected_point.y, 3))
		if cause == "signal":
			direction = feature.get("railway:signal:direction")
			if (
				direction is not None
				and str(direction).strip().casefold()
				not in {"", "nan", "none"}
			):
				signal_directions_by_node[node].add(str(direction).strip())
		if node in graph and Point(node).distance(projected_point) <= 0.001:
			node_causes[node].add(cause)
		else:
			cuts_by_edge[(first, second, edge_key)].append((position, node))
			node_causes[node].add(cause)

	aliases = split_graph_edges_at_points(graph, cuts_by_edge)
	resolved_signal_directions = defaultdict(set)
	for node, directions in signal_directions_by_node.items():
		resolved_signal_directions[
			aliases.get(node, node)
		].update(directions)
	for node, causes in node_causes.items():
		node = aliases.get(node, node)
		if not causes:
			continue
		add_graph_node(graph, node)
		attributes = graph.nodes[node]
		attributes.setdefault("retained_for", set()).update(causes)
		directions = resolved_signal_directions.get(node)
		if directions:
			attributes.setdefault("signal_directions", set()).update(
				directions
			)


def add_track_edges(graph, data):
	tracks = data[data["railway"].eq("rail")]
	print(
		f"[Progress] Preparing {len(tracks):,} track features..."
	)
	for track_number, (index, row) in enumerate(tracks.iterrows(), start=1):
		if track_number == 1 or track_number % 1000 == 0 or track_number == len(tracks):
			print(f"[Progress] Building track graph: {track_number:,}/{len(tracks):,} tracks")
		for line in line_parts(row.geometry):
			coordinates = list(line.coords)
			for start, end in zip(coordinates, coordinates[1:]):
				start_node = (round(start[0], 3), round(start[1], 3))
				end_node = (round(end[0], 3), round(end[1], 3))
				if start_node == end_node:
					continue
				segment = LineString([start_node, end_node])
				add_graph_node(graph, start_node, station="None")
				add_graph_node(graph, end_node, station="None")
				add_graph_edge(
					graph,
					start_node,
					end_node,
					geometry=list(segment.coords),
					length_m=segment.length,
					source_index=int(index),
					attributes=serializable_attributes(row),
				)


def polygon_width_axis(polygon):
	rectangle = polygon.minimum_rotated_rectangle
	if not isinstance(rectangle, Polygon):
		return None
	coordinates = list(rectangle.exterior.coords)
	edges = [
		LineString([
			coordinates[index],
			coordinates[index + 1],
		])
		for index in range(len(coordinates) - 1)
	]
	if not edges:
		return None
	shortest_edge = min(edges, key=lambda edge: edge.length)
	width = shortest_edge.length
	if width <= 0:
		return None
	start, end = list(shortest_edge.coords)[:2]
	return (
		((end[0] - start[0]) / width, (end[1] - start[1]) / width),
		width,
	)


def corner_width_direction(incoming, outgoing, platform_width_axis):
	perpendicular_directions = []
	for edge_vector in (incoming, outgoing):
		edge_length = math.hypot(*edge_vector)
		if edge_length == 0:
			continue
		perpendicular_directions.append((
			-edge_vector[1] / edge_length,
			edge_vector[0] / edge_length,
		))
	return max(
		perpendicular_directions,
		key=lambda direction: abs(
			direction[0] * platform_width_axis[0]
			+ direction[1] * platform_width_axis[1]
		),
		default=platform_width_axis,
	)


def local_platform_width(
	polygon,
	vertex,
	width_axis,
	fallback_width,
	fallback_width_axis=None,
):
	"""Measure local width, retrying the platform axis if the corner axis is tangent."""
	min_x, min_y, max_x, max_y = polygon.bounds
	extent = math.hypot(max_x - min_x, max_y - min_y) + fallback_width
	width_axes = [width_axis]
	if fallback_width_axis is not None:
		axis_alignment = abs(
			width_axis[0] * fallback_width_axis[0]
			+ width_axis[1] * fallback_width_axis[1]
		)
		if not math.isclose(axis_alignment, 1.0, abs_tol=1e-8):
			width_axes.append(fallback_width_axis)
	for axis in width_axes:
		start = (
			vertex.x - axis[0] * extent,
			vertex.y - axis[1] * extent,
		)
		end = (
			vertex.x + axis[0] * extent,
			vertex.y + axis[1] * extent,
		)
		section = polygon.intersection(LineString([start, end]))
		intervals = []
		for part in linear_parts(section):
			projected = [
				(coordinate[0] - vertex.x) * axis[0]
				+ (coordinate[1] - vertex.y) * axis[1]
				for coordinate in part.coords
			]
			intervals.append((min(projected), max(projected)))
		intervals.sort()
		merged_intervals = []
		for start, end in intervals:
			if (
				merged_intervals
				and start <= merged_intervals[-1][1] + 1e-8
			):
				merged_intervals[-1] = (
					merged_intervals[-1][0],
					max(merged_intervals[-1][1], end),
				)
			else:
				merged_intervals.append((start, end))
		for start, end in merged_intervals:
			if (
				start <= 1e-8
				and end >= -1e-8
				and end - start > 1e-8
			):
				return end - start
	return fallback_width


def polygon_exterior_vertices(polygon):
	coordinates = []
	for coordinate in polygon.exterior.coords:
		if not coordinates or coordinate != coordinates[-1]:
			coordinates.append(coordinate)
	if len(coordinates) > 1 and coordinates[0] == coordinates[-1]:
		coordinates.pop()
	if len(coordinates) < 3:
		return []

	signed_area_twice = sum(
		coordinates[index][0]
		* coordinates[(index + 1) % len(coordinates)][1]
		- coordinates[(index + 1) % len(coordinates)][0]
		* coordinates[index][1]
		for index in range(len(coordinates))
	)
	if math.isclose(signed_area_twice, 0.0, abs_tol=1e-12):
		return []
	orientation = 1 if signed_area_twice > 0 else -1
	width_measurement = polygon_width_axis(polygon)
	corner_candidates = []
	for index, current in enumerate(coordinates):
		previous = coordinates[index - 1]
		following = coordinates[(index + 1) % len(coordinates)]
		incoming = (
			current[0] - previous[0],
			current[1] - previous[1],
		)
		outgoing = (
			following[0] - current[0],
			following[1] - current[1],
		)
		turn = math.degrees(math.atan2(
			incoming[0] * outgoing[1]
			- incoming[1] * outgoing[0],
			incoming[0] * outgoing[0]
			+ incoming[1] * outgoing[1],
		))
		interior_angle = 180.0 - orientation * turn
		if not (
			0.0 < interior_angle
			<= PLATFORM_CORNER_FALLBACK_MAX_ANGLE_DEGREES + 1e-9
		):
			continue
		point = Point(current)
		has_long_width_projection = True
		if width_measurement is not None:
			platform_width_axis, fallback_width = width_measurement
			local_width_axis = corner_width_direction(
				incoming,
				outgoing,
				platform_width_axis,
			)
			edge_vectors = (incoming, outgoing)
			edge_lengths = tuple(
				math.hypot(*edge_vector)
				for edge_vector in edge_vectors
			)
			edge_index = max(
				range(2),
				key=lambda candidate_index: (
					abs(
						edge_vectors[candidate_index][0]
						* local_width_axis[0]
						+ edge_vectors[candidate_index][1]
						* local_width_axis[1]
					) / edge_lengths[candidate_index]
					if edge_lengths[candidate_index]
					else -1
				),
			)
			edge_vector = edge_vectors[edge_index]
			projected_edge_length = abs(
				edge_vector[0] * local_width_axis[0]
				+ edge_vector[1] * local_width_axis[1]
			)
			local_width = local_platform_width(
				polygon,
				point,
				local_width_axis,
				fallback_width,
				fallback_width_axis=platform_width_axis,
			)
			has_long_width_projection = (
				projected_edge_length
				>= PLATFORM_MIN_EDGE_WIDTH_RATIO * local_width
			)
		corner_candidates.append((
			index,
			point,
			has_long_width_projection,
			interior_angle
			< PLATFORM_CORNER_PREFERRED_MAX_ANGLE_DEGREES - 1e-9,
		))
	return corner_candidates


def polygon_exterior_corners(
	polygon,
	track_tree,
	track_geometries,
	competitor_tree=None,
	competitor_vertices=None,
	competitor_priorities=None,
	corner_count=PLATFORM_CORNERS_PER_PLATFORM,
):
	corner_candidates = []
	for component in polygon_parts(polygon):
		for _, point, has_long_width_projection, preferred_angle in (
			polygon_exterior_vertices(component)
		):
			corner_candidates.append((
				len(corner_candidates),
				point,
				has_long_width_projection,
				preferred_angle,
			))
	if not corner_candidates or track_tree is None or not track_geometries:
		return []
	if competitor_tree is None:
		competitor_vertices = [
			point for _, point, _, _ in corner_candidates
		]
		competitor_priorities = [
			priority for _, _, priority, _ in corner_candidates
		]
		competitor_tree = STRtree(competitor_vertices)
	elif competitor_priorities is None:
		competitor_priorities = [True] * len(competitor_vertices)

	def eligible_candidates(candidates):
		eligible = []
		for index, point, has_long_width_projection, _preferred_angle in candidates:
			nearest_track_index = int(track_tree.nearest(point))
			track_point = nearest_points(
				point,
				track_geometries[nearest_track_index],
			)[1]
			track_distance = point.distance(track_point)
			if track_distance > MAX_PLATFORM_END_CORNER_DISTANCE_M:
				continue
			nearby_vertex_indexes = competitor_tree.query(
				track_point.buffer(track_distance).envelope
			)
			if any(
				(
					not has_long_width_projection
					or competitor_priorities[int(vertex_index)]
				)
				and track_point.distance(
					competitor_vertices[int(vertex_index)]
				) < track_distance
				for vertex_index in nearby_vertex_indexes
			):
				continue
			eligible.append((
				not has_long_width_projection,
				track_distance,
				index,
				point,
			))
		return eligible

	def select_candidates(candidates, count):
		if not candidates or count <= 0:
			return []
		near_track_candidates = [
			candidate
			for candidate in candidates
			if candidate[1] <= PLATFORM_END_CANDIDATE_DISTANCE_M
		]
		if len(near_track_candidates) >= count:
			return sorted(near_track_candidates)[:count]
		return sorted(
			candidates,
			key=lambda candidate: (
				candidate[1],
				candidate[0],
				candidate[2],
			),
		)[:count]

	preferred_candidates = eligible_candidates([
		candidate
		for candidate in corner_candidates
		if candidate[3]
	])
	selected = select_candidates(
		preferred_candidates,
		corner_count,
	)
	if len(selected) < corner_count:
		fallback_candidates = eligible_candidates([
			candidate
			for candidate in corner_candidates
			if not candidate[3]
		])
		selected.extend(select_candidates(
			fallback_candidates,
			corner_count - len(selected),
		))
	return [point for _, _, _, point in selected]


def polygon_parts(geometry):
	if isinstance(geometry, Polygon):
		yield geometry
	else:
		for part in getattr(geometry, "geoms", ()):
			yield from polygon_parts(part)


def platform_endpoints(
	geometry,
	track_tree=None,
	track_geometries=None,
	competitor_tree=None,
	competitor_vertices=None,
	competitor_priorities=None,
	corner_count=PLATFORM_CORNERS_PER_PLATFORM,
):
	"""Return line endpoints or selected track-nearest polygon vertices."""
	if geometry is None or geometry.is_empty:
		return []
	track_geometries = track_geometries or []
	if geometry.geom_type == "MultiPolygon":
		return polygon_exterior_corners(
			geometry,
			track_tree,
			track_geometries,
			competitor_tree,
			competitor_vertices,
			competitor_priorities,
			corner_count,
		)
	if geometry.geom_type == "MultiLineString":
		parts = [part for part in geometry.geoms if not part.is_empty]
		if not parts:
			return []
		geometry = max(parts, key=lambda part: part.length)
	if geometry.geom_type == "LineString":
		coordinates = list(geometry.coords)
		return [Point(coordinates[0]), Point(coordinates[-1])]
	if isinstance(geometry, Polygon):
		return polygon_exterior_corners(
			geometry,
			track_tree,
			track_geometries,
			competitor_tree,
			competitor_vertices,
			competitor_priorities,
			corner_count,
		)
	return []


def platform_track_geometry_index(data):
	"""Build the track index used to rank platform-corner candidates."""
	track_geometries = [
		geometry
		for geometry in data.loc[
			data["railway"].eq("rail"), "geometry"
		]
		if geometry is not None and not geometry.is_empty
	]
	return (
		STRtree(track_geometries) if track_geometries else None,
		track_geometries,
	)


def platform_endpoints_by_index(data, platform_station_names_by_index=None):
	"""Select track-nearest platform endpoints after global vertex filtering."""
	track_tree, track_geometries = platform_track_geometry_index(data)
	platforms = data[data["railway"].eq("platform")]
	platform_station_names_by_index = (
		platform_station_names_by_index or {}
	)
	competitor_candidates = [
		(point, has_long_width_projection)
		for _, platform in platforms.iterrows()
		if platform.geometry is not None and not platform.geometry.is_empty
		for polygon in polygon_parts(platform.geometry)
		for _, point, has_long_width_projection, _preferred_angle
		in polygon_exterior_vertices(polygon)
	]
	competitor_vertices = [
		point for point, _ in competitor_candidates
	]
	competitor_priorities = [
		priority for _, priority in competitor_candidates
	]
	competitor_tree = (
		STRtree(competitor_vertices) if competitor_vertices else None
	)
	return {
		platform_index: platform_endpoints(
			platform.geometry,
			track_tree,
			track_geometries,
			competitor_tree,
			competitor_vertices,
			competitor_priorities,
			platform_corner_count_for(
				platform_station_names_by_index.get(platform_index),
				platform,
			),
		)
		for platform_index, platform in platforms.iterrows()
	}


def geometry_direction(geometry):
	"""Return a unit direction vector for a linear geometry."""
	if geometry is None or geometry.is_empty:
		return None
	if isinstance(geometry, Polygon):
		rectangle = geometry.minimum_rotated_rectangle
		if not isinstance(rectangle, Polygon):
			return None
		coordinates = list(rectangle.exterior.coords)[:-1]
		if len(coordinates) != 4:
			return None
		edges = [
			LineString([
				coordinates[index],
				coordinates[(index + 1) % len(coordinates)],
			])
			for index in range(len(coordinates))
		]
		geometry = max(edges, key=lambda edge: edge.length)
	if isinstance(geometry, MultiLineString):
		parts = [part for part in geometry.geoms if not part.is_empty]
		if not parts:
			return None
		geometry = max(parts, key=lambda part: part.length)
	if geometry.geom_type != "LineString":
		return None
	coordinates = list(geometry.coords)
	if len(coordinates) < 2:
		return None
	first = coordinates[0]
	last = coordinates[-1]
	length = math.hypot(last[0] - first[0], last[1] - first[1])
	if length == 0:
		return None
	return ((last[0] - first[0]) / length, (last[1] - first[1]) / length)


def linear_parts(geometry):
	"""Yield lineal components used to derive local geometry directions."""
	if geometry is None or geometry.is_empty:
		return
	if geometry.geom_type in {"LineString", "LinearRing"}:
		yield geometry
	elif geometry.geom_type == "Polygon":
		yield geometry.exterior
		yield from geometry.interiors
	else:
		for part in getattr(geometry, "geoms", ()):
			yield from linear_parts(part)


def local_directions_at(geometry, point):
	"""Return local segment directions nearest to a point on a geometry."""
	nearest_distance = math.inf
	directions = []
	for line in linear_parts(geometry):
		coordinates = list(line.coords)
		if len(coordinates) < 2:
			continue
		cumulative_distances = [0.0]
		for first, second in zip(coordinates, coordinates[1:]):
			cumulative_distances.append(
				cumulative_distances[-1]
				+ Point(first).distance(Point(second))
			)
		nearest_point = nearest_points(line, point)[0]
		position = line.project(nearest_point)
		distance = nearest_point.distance(point)
		segment_index = min(
			bisect.bisect_right(cumulative_distances, position) - 1,
			len(coordinates) - 2,
		)
		segment_indexes = {segment_index}
		if (
			segment_index > 0
			and abs(position - cumulative_distances[segment_index])
			<= 0.01
		):
			segment_indexes.add(segment_index - 1)
		if (
			segment_index + 1 < len(coordinates) - 1
			and abs(position - cumulative_distances[segment_index + 1])
			<= 0.01
		):
			segment_indexes.add(segment_index + 1)
		if line.geom_type == "LinearRing" and (
			position <= 0.01
			or line.length - position <= 0.01
		):
			segment_indexes.update({0, len(coordinates) - 2})

		local_directions = [
			geometry_direction(LineString([
				coordinates[index],
				coordinates[index + 1],
			]))
			for index in segment_indexes
		]
		local_directions = [
			direction for direction in local_directions
			if direction is not None
		]
		if distance < nearest_distance - 0.01:
			nearest_distance = distance
			directions = local_directions
		elif math.isclose(distance, nearest_distance, abs_tol=0.01):
			directions.extend(local_directions)
	return directions


def local_directions_are_parallel(first_directions, second_directions):
	"""Return whether any local direction pair is parallel within tolerance."""
	return any(
		abs(first[0] * second[0] + first[1] * second[1])
		>= PLATFORM_END_PARALLELISM_THRESHOLD
		for first in first_directions
		for second in second_directions
	)


def platform_directions_at(geometry, point):
	"""Return the platform's longitudinal direction at a candidate point."""
	if geometry is None or geometry.is_empty:
		return []
	if geometry.geom_type == "MultiPolygon":
		geometry = min(geometry.geoms, key=lambda part: part.distance(point))
	if geometry.geom_type == "Polygon":
		direction = geometry_direction(geometry)
		return [direction] if direction is not None else []
	return local_directions_at(geometry, point)


def platform_tangent_alignment_score(track_geometry, platform_geometry, point):
	"""Measure track-tangent alignment with a platform's longitudinal axis."""
	track_directions = local_directions_at(track_geometry, point)
	platform_directions = platform_directions_at(platform_geometry, point)
	if not track_directions or not platform_directions:
		return 0.0
	return max(
		abs(track[0] * platform[0] + track[1] * platform[1])
		for track in track_directions
		for platform in platform_directions
	)


def graph_node_platform_alignment_score(graph, node, platform_geometry):
	"""Measure the best incident track tangent's alignment at a graph node."""
	scores = []
	for _, _, _, edge_data in graph.edges(node, keys=True, data=True):
		coordinates = edge_data.get("geometry")
		if coordinates and len(coordinates) >= 2:
			scores.append(platform_tangent_alignment_score(
				LineString(coordinates),
				platform_geometry,
				Point(node),
			))
	return max(scores) if scores else 0.0


def rail_path_distance_within(graph, first, second, maximum_distance):
	"""Return shortest rail distance when it is within the supplied limit."""
	if first == second:
		return 0.0
	if first not in graph or second not in graph:
		return None

	def edge_weight(_first, _second, edge_data):
		candidate_edges = (
			edge_data.values()
			if graph.is_multigraph()
			else (edge_data,)
		)
		lengths = []
		for attributes in candidate_edges:
			length = attributes.get("length_m")
			if length is None:
				coordinates = attributes.get("geometry", [])
				length = (
					LineString(coordinates).length
					if len(coordinates) >= 2
					else math.inf
				)
			lengths.append(float(length))
		return min(lengths, default=math.inf)

	distances = nx.single_source_dijkstra_path_length(
		graph,
		first,
		cutoff=maximum_distance,
		weight=edge_weight,
	)
	return distances.get(second)


def angle_valid_path_distance_within(
	graph,
	first,
	second,
	transitions,
	maximum_distance,
):
	"""Return shortest distance over paths whose turns exceed 90 degrees."""
	if first == second:
		return 0.0
	if first not in graph or second not in graph:
		return None

	def edge_length(state):
		edge_data = graph.get_edge_data(state[0], state[1], state[2])
		if edge_data is None:
			return math.inf
		length = edge_data.get("length_m")
		if length is not None:
			return float(length)
		coordinates = edge_data.get("geometry", [])
		return (
			LineString(coordinates).length
			if len(coordinates) >= 2
			else math.inf
		)

	queue = []
	distances = {}
	sequence = 0
	for neighbor, edge_keys in graph[first].items():
		for edge_key in edge_keys:
			state = (first, neighbor, edge_key)
			distance = edge_length(state)
			if distance > maximum_distance:
				continue
			distances[state] = distance
			heapq.heappush(queue, (distance, sequence, state))
			sequence += 1

	while queue:
		distance, _sequence, state = heapq.heappop(queue)
		if distance != distances.get(state):
			continue
		if state[1] == second:
			return distance
		for next_state in transitions.get(state, ()):
			next_distance = distance + edge_length(next_state)
			if (
				next_distance > maximum_distance
				or next_distance >= distances.get(next_state, math.inf)
			):
				continue
			distances[next_state] = next_distance
			heapq.heappush(
				queue,
				(next_distance, sequence, next_state),
			)
			sequence += 1
	return None


def platform_ids_at_corner(
	platform_index,
	corner,
	platform_geometry_records,
	platform_geometry_tree,
):
	"""Return other platform IDs whose geometry shares this platform corner."""
	if platform_geometry_tree is None:
		return set()
	point = Point(corner)
	nearby_indexes = platform_geometry_tree.query(
		point.buffer(PLATFORM_SHARED_LOCATION_TOLERANCE_M),
		predicate="intersects",
	)
	return {
		platform_geometry_records[int(index)][0]
		for index in nearby_indexes
		if (
			platform_geometry_records[int(index)][0] != platform_index
			and platform_geometry_records[int(index)][1].distance(point)
			<= PLATFORM_SHARED_LOCATION_TOLERANCE_M
		)
	}


def mark_platform_end_nodes(
	graph,
	data,
	platform_station_names_by_index,
	endpoints_by_platform=None,
):
	"""Retain platform ends at corners, nearby junctions, and dead ends."""
	station_geometries_by_name = train_station_geometries_by_name(data)
	platforms = data[data["railway"].eq("platform")]
	if platforms.empty or not station_geometries_by_name or not graph:
		return
	graph.graph["platform_endpoint_rejections"] = {}
	platform_geometry_records = [
		(index, platform.geometry)
		for index, platform in platforms.iterrows()
		if platform.geometry is not None and not platform.geometry.is_empty
	]
	platform_geometry_tree = (
		STRtree([
			geometry for _, geometry in platform_geometry_records
		])
		if platform_geometry_records
		else None
	)

	if endpoints_by_platform is None:
		endpoints_by_platform = platform_endpoints_by_index(
			data,
			platform_station_names_by_index,
		)
	edge_records = []
	for first, second, edge_key, edge_data in graph.edges(
		keys=True, data=True
	):
		coordinates = edge_data.get("geometry")
		if coordinates and len(coordinates) >= 2:
			edge_records.append((
				first,
				second,
				edge_key,
				LineString(coordinates),
			))
	edge_tree = (
		STRtree([record[3] for record in edge_records])
		if edge_records else None
	)
	platforms_by_station = defaultdict(list)
	for platform_index, platform in platforms.iterrows():
		station_name = platform_station_names_by_index.get(platform_index)
		if station_name is None:
			continue
		station_name = str(station_name).strip()
		if station_name.casefold() not in {"", "nan"}:
			platforms_by_station[station_name].append((platform_index, platform))

	cuts_by_edge = defaultdict(list)
	endpoint_candidates = []
	platform_status = {}
	platform_corner_counts = {}
	platforms_by_id = {}
	stations_without_geometry = []
	for station_name, station_platforms in platforms_by_station.items():
		station_geometry = station_geometries_by_name.get(station_name)
		group_geometries = defaultdict(list)
		for _platform_index, platform in station_platforms:
			if platform.geometry is None or platform.geometry.is_empty:
				continue
			for number_group in platform_number_groups(platform):
				group_geometries[number_group].append(platform.geometry)
		switch_platform_geometries = {}
		for platform_index, platform in station_platforms:
			related_geometries = [
				geometry
				for number_group in platform_number_groups(platform)
				for geometry in group_geometries[number_group]
			]
			switch_platform_geometries[platform_index] = (
				unary_union(related_geometries)
				if related_geometries
				else platform.geometry
			)
		if station_geometry is None:
			stations_without_geometry.append(station_name)
			for platform_index, _platform in station_platforms:
				platform_key = (station_name, platform_index)
				corner_count = len(
					endpoints_by_platform.get(platform_index, [])
				)
				platform_corner_counts[platform_key] = corner_count
				platform_status[platform_key] = (
					["no_station_geometry"] * corner_count
					if corner_count
					else ["no_platform_corners"]
				)
				platforms_by_id[(station_name, platform_index)] = (
					platform_index, _platform
				)
			continue
		station_search_area = station_geometry.buffer(
			STATION_SEARCH_DISTANCE_M
		)
		nearby_edge_indexes = (
			edge_tree.query(
				station_search_area,
				predicate="intersects",
			)
			if edge_tree is not None
			else []
		)
		nearby_edges = []
		for index in nearby_edge_indexes:
			edge_record = edge_records[int(index)]
			for local_geometry in linear_parts(
				edge_record[3].intersection(station_search_area)
			):
				if local_geometry.length > 0:
					nearby_edges.append((edge_record, local_geometry))
		nearby_edge_tree = (
			STRtree([local_geometry for _, local_geometry in nearby_edges])
			if nearby_edges else None
		)

		for platform_index, platform in station_platforms:
			platform_key = (station_name, platform_index)
			platforms_by_id[platform_key] = (platform_index, platform)
			platform_geometry = platform.geometry
			if platform_geometry is None or platform_geometry.is_empty:
				platform_status[platform_key] = ["empty_geometry"]
				platform_corner_counts[platform_key] = 0
				continue
			corner_count = platform_corner_count_for(
				station_name,
				platform,
			)
			corners = endpoints_by_platform.get(platform_index, [])
			switch_platform_geometry = switch_platform_geometries.get(
				platform_index,
				platform_geometry,
			)
			platform_corner_counts[platform_key] = len(corners)
			if not corners:
				platform_status[platform_key] = ["no_platform_corners"]
				continue
			polygon_components = list(polygon_parts(platform_geometry))
			corner_component_indexes = []
			for corner in corners:
				component_index = next((
					index
					for index, component in enumerate(polygon_components)
					if component.exterior.distance(corner) <= 1e-8
				), 0)
				corner_component_indexes.append(component_index)
			statuses: list[str | None] = [None] * len(corners)
			candidate_records = []
			for corner_index, corner in enumerate(corners):
				intersecting_platform_ids = platform_ids_at_corner(
					platform_index,
					corner,
					platform_geometry_records,
					platform_geometry_tree,
				)
				if nearby_edge_tree is None:
					statuses[corner_index] = "no_candidate"
					continue
				nearest_edge_index = int(
					nearby_edge_tree.nearest(corner)
				)
				edge_record, local_geometry = nearby_edges[
					nearest_edge_index
				]
				candidate_point = nearest_points(
					corner, local_geometry
				)[1]
				corner_distance = corner.distance(candidate_point)
				position = edge_record[3].project(candidate_point)
				candidate_node = (
					round(candidate_point.x, 3),
					round(candidate_point.y, 3),
				)
				candidate_point = Point(candidate_node)
				corner_distance = corner.distance(candidate_point)
				if corner_distance > PLATFORM_END_CANDIDATE_DISTANCE_M:
					assert edge_tree is not None
					nearest_edge_index = int(edge_tree.nearest(corner))
					edge_record = edge_records[nearest_edge_index]
					candidate_point = nearest_points(
						corner, edge_record[3]
					)[1]
					position = edge_record[3].project(candidate_point)
					candidate_node = (
						round(candidate_point.x, 3),
						round(candidate_point.y, 3),
					)
					candidate_point = Point(candidate_node)
					corner_distance = corner.distance(candidate_point)
					if (
						corner_distance
						> MAX_PLATFORM_END_CORNER_DISTANCE_M
					):
						statuses[corner_index] = "corner_distance"
						continue
					if (
						station_geometry.distance(corner)
						> STATION_SEARCH_DISTANCE_M
					):
						statuses[corner_index] = "outside_station_search"
						continue
				if (
					station_geometry.distance(candidate_point)
					> STATION_SEARCH_DISTANCE_M
				):
					statuses[corner_index] = "outside_station_search"
					continue
				candidate_records.append({
					"corner_index": corner_index,
					"component_index": corner_component_indexes[
						corner_index
					],
					"corner": corner,
					"edge_record": edge_record,
					"position": position,
					"candidate_node": candidate_node,
					"candidate_point": candidate_point,
					"corner_distance": corner_distance,
					"intersecting_platform_ids": (
						intersecting_platform_ids
					),
				})

			candidates_by_component = defaultdict(list)
			for candidate in candidate_records:
				candidates_by_component[
					candidate["component_index"]
				].append(candidate)
			accepted_candidates = []
			for component_candidates in candidates_by_component.values():
				nearby_candidates = [
					candidate
					for candidate in component_candidates
					if candidate["corner_distance"]
					<= PLATFORM_END_CANDIDATE_DISTANCE_M
				]
				accepted_candidates.extend(
					nearby_candidates[:corner_count]
				)
				if len(nearby_candidates) < corner_count:
					fallback_candidates = sorted(
						(
							candidate
							for candidate in component_candidates
							if candidate["corner_distance"]
							> PLATFORM_END_CANDIDATE_DISTANCE_M
						),
						key=lambda candidate: (
							candidate["corner_distance"],
							candidate["corner_index"],
						),
					)
					accepted_candidates.extend(
						fallback_candidates[
							:corner_count
							- len(nearby_candidates)
						]
					)
			accepted_corner_indexes = {
				candidate["corner_index"]
				for candidate in accepted_candidates
			}

			for candidate in candidate_records:
				corner_index = candidate["corner_index"]
				if corner_index not in accepted_corner_indexes:
					statuses[corner_index] = "corner_distance"
					continue
				edge_record = candidate["edge_record"]
				candidate_node = candidate["candidate_node"]
				if (
					candidate_node not in graph
				):
					first, second, edge_key, _edge_geometry = edge_record
					cuts_by_edge[(first, second, edge_key)].append(
						(candidate["position"], candidate_node)
					)
				endpoint_candidates.append({
					"platform_index": platform_index,
					"station": station_name,
					"edge_geometry": tuple(
						edge_record[3].coords
					),
					"platform_geometry": platform_geometry,
					"switch_platform_geometry": switch_platform_geometry,
					"corner_distance": candidate["corner_distance"],
					"corner_index": corner_index,
					"corner": tuple(candidate["corner"].coords[0]),
					"node": candidate_node,
					"intersecting_platform_ids": (
						candidate["intersecting_platform_ids"]
					),
					"candidate_point": candidate["candidate_point"],
				})
				statuses[corner_index] = "candidate"
			platform_status[platform_key] = statuses

	aliases = split_graph_edges_at_points(graph, cuts_by_edge)
	junction_nodes = platform_end_junction_nodes(graph)
	junction_node_set = set(junction_nodes)
	junction_tree = (
		STRtree([Point(node) for node in junction_nodes])
		if junction_nodes else None
	)
	selected_ends = defaultdict(list)
	final_nodes_by_platform = defaultdict(set)
	superseded_endpoint_nodes = set()
	intersecting_endpoint_nodes = set()
	for candidate in endpoint_candidates:
		platform_index = candidate["platform_index"]
		station_name = candidate["station"]
		platform_geometry = candidate["platform_geometry"]
		switch_platform_geometry = candidate[
			"switch_platform_geometry"
		]
		original_candidate_node = aliases.get(
			candidate["node"],
			candidate["node"],
		)
		candidate_node = original_candidate_node
		candidate_point = Point(candidate_node)
		qualifying_junctions = []
		if junction_tree is not None:
			junction_indexes = junction_tree.query(
				candidate_point.buffer(PLATFORM_END_JUNCTION_DISTANCE_M),
				predicate="intersects",
			)
			for junction_index in junction_indexes:
				junction_node = junction_nodes[int(junction_index)]
				junction_point = Point(junction_node)
				path_distance = rail_path_distance_within(
					graph,
					candidate_node,
					junction_node,
					PLATFORM_END_JUNCTION_DISTANCE_M,
				)
				if (
					junction_point.distance(candidate_point)
					> PLATFORM_END_JUNCTION_DISTANCE_M
					or path_distance is None
					or junction_point.distance(switch_platform_geometry)
					> PLATFORM_END_CANDIDATE_DISTANCE_M
					or graph_node_platform_alignment_score(
						graph, junction_node, switch_platform_geometry
					) < PLATFORM_END_PARALLELISM_THRESHOLD
				):
					continue
				qualifying_junctions.append((
					path_distance,
					junction_point.distance(candidate_point),
					junction_node,
				))
		if qualifying_junctions:
			superseded_endpoint_nodes.add(original_candidate_node)
			final_nodes = [
				junction_node
				for _, _, junction_node in sorted(qualifying_junctions)
			]
		else:
			final_nodes = [original_candidate_node]
		for final_node in final_nodes:
			final_point = Point(final_node)
			if candidate["intersecting_platform_ids"]:
				intersecting_endpoint_nodes.add(final_node)
			final_nodes_by_platform[(station_name, platform_index)].add(
				final_node
			)
			selected_ends[final_node].append({
				"station": station_name,
				"station_distance": station_geometries_by_name[
					station_name
				].distance(final_point),
				"platform_id": str(platform_index),
				"platform_index": platform_index,
				"corner_index": candidate["corner_index"],
				"corner": candidate["corner"],
				"original_node": original_candidate_node,
				"edge_geometry": candidate["edge_geometry"],
				"is_platform_intersection": bool(
					candidate["intersecting_platform_ids"]
				),
				"intersecting_platform_ids": (
					candidate["intersecting_platform_ids"]
				),
				"platform_distance": final_point.distance(
					platform_geometry
				),
			})

	removed_platform_end_nodes = set()
	for node, metadata_entries in selected_ends.items():
		attributes = graph.nodes[node]
		if (
			node in intersecting_endpoint_nodes
			and node not in junction_node_set
		):
			removed_platform_end_nodes.add(node)
			for metadata in metadata_entries:
				platform_key = (
					metadata["station"],
					metadata["platform_index"],
				)
				statuses = platform_status.get(platform_key, [])
				corner_index = metadata["corner_index"]
				if (
					corner_index < len(statuses)
					and statuses[corner_index] == "candidate"
				):
					statuses[corner_index] = (
						"platform_intersection"
					)
					graph.graph["platform_endpoint_rejections"][
						(metadata["platform_id"], corner_index)
					] = {
						"reason": "platform_intersection",
						"intersecting_platform_ids": sorted(
							metadata["intersecting_platform_ids"]
						),
					}
			continue
		platform_ids = {
			metadata["platform_id"] for metadata in metadata_entries
		}
		is_platform_border = (
			len(platform_ids) > 1
			or node in intersecting_endpoint_nodes
		)
		attributes["is_platform_border"] = is_platform_border
		attributes.setdefault("retained_for", set()).add("platform_end")
		for metadata in metadata_entries:
			station_name = metadata["station"]
			attributes.update({
				"nearest_station": station_name,
				"nearest_station_distance_m": metadata["station_distance"],
				"nearest_platform": metadata["platform_id"],
				"nearest_platform_distance_m": metadata["platform_distance"],
			})
			distances = attributes.setdefault("platform_station_distances", {})
			distances[station_name] = min(
				distances.get(station_name, math.inf),
				metadata["platform_distance"],
			)
			attributes.setdefault("platform_stations", set()).add(station_name)
			attributes.setdefault("platform_ids", set()).add(
				metadata["platform_id"]
			)
			attributes.setdefault(
				"platform_end_corners", set()
			).add((
				metadata["platform_id"],
				metadata["corner_index"],
			))
			dx = metadata["original_node"][0] - metadata["corner"][0]
			dy = metadata["original_node"][1] - metadata["corner"][1]
			attributes.setdefault("platform_end_origins", []).append({
				"station": station_name,
				"platform_id": metadata["platform_id"],
				"corner": metadata["corner"],
				"original_node": metadata["original_node"],
				"direction": (dx, dy),
				"track_geometry": metadata["edge_geometry"],
				"is_platform_intersection": metadata[
					"is_platform_intersection"
				],
			})

	for node in graph:
		if (
			graph.degree(node) != 1
			or "platform_end"
			in graph.nodes[node].get("retained_for", set())
		):
			continue
		point = Point(node)
		platform_indexes = platform_geometry_tree.query(
			point.buffer(PLATFORM_END_DISTANCE_M).envelope,
		)
		nearby_platforms = []
		for platform_geometry_index in platform_indexes:
			platform_index, platform_geometry = platform_geometry_records[
				int(platform_geometry_index)
			]
			distance = platform_geometry.distance(point)
			station_name = platform_station_names_by_index.get(platform_index)
			if (
				distance > PLATFORM_END_DISTANCE_M
				or station_name is None
			):
				continue
			station_name = str(station_name).strip()
			if station_name not in station_geometries_by_name:
				continue
			nearby_platforms.append((
				distance,
				str(platform_index),
				platform_index,
				station_name,
				platform_geometry,
			))
		if not nearby_platforms:
			continue
		(
			platform_distance,
			platform_id,
			platform_index,
			station_name,
			platform_geometry,
		) = min(nearby_platforms)
		attributes = graph.nodes[node]
		attributes["is_platform_border"] = False
		attributes.setdefault("retained_for", set()).add("platform_end")
		attributes.update({
			"nearest_station": station_name,
			"nearest_station_distance_m": (
				station_geometries_by_name[station_name].distance(point)
			),
			"nearest_platform": platform_id,
			"nearest_platform_distance_m": platform_distance,
		})
		distances = attributes.setdefault("platform_station_distances", {})
		distances[station_name] = min(
			distances.get(station_name, math.inf),
			platform_distance,
		)
		attributes.setdefault("platform_stations", set()).add(station_name)
		attributes.setdefault("platform_ids", set()).add(platform_id)
		platform_point = nearest_points(point, platform_geometry)[1]
		edge_data = next(iter(
			graph.edges(node, keys=True, data=True)
		))[3]
		track_geometry = tuple(edge_data.get("geometry", ()))
		origin = {
			"station": station_name,
			"platform_id": platform_id,
			"corner": tuple(platform_point.coords[0]),
			"original_node": tuple(node),
			"direction": (
				node[0] - platform_point.x,
				node[1] - platform_point.y,
			),
			"track_geometry": track_geometry,
			"is_platform_intersection": False,
		}
		attributes.setdefault("platform_end_origins", []).append(origin)
	consolidate_nearby_platform_end_nodes(
		graph,
		station_geometries_by_name,
	)
	classify_platform_end_anchor_status(graph)

	for node in superseded_endpoint_nodes.difference(selected_ends):
		if node in graph and not graph.nodes[node].get("retained_for"):
			contract_graph_node(graph, node)
	for node in removed_platform_end_nodes:
		if (
			node in graph
			and not graph.nodes[node].get("retained_for")
			and graph.degree(node) == 2
		):
			contract_graph_node(graph, node)
	for platform_nodes in final_nodes_by_platform.values():
		platform_nodes.difference_update(removed_platform_end_nodes)

	incomplete_platforms = []
	reason_totals = Counter()
	corner_match_distribution = Counter()
	for platform_key, (platform_index, _platform) in platforms_by_id.items():
		expected_corners = platform_corner_counts.get(platform_key, 0)
		statuses = platform_status.get(platform_key, [])
		matched_corners = statuses.count("candidate")
		distinct_end_count = len(final_nodes_by_platform[platform_key])
		corner_match_distribution[
			f"{matched_corners}/{expected_corners}"
		] += 1
		if expected_corners and matched_corners == expected_corners:
			continue
		reasons = Counter(
			status for status in statuses if status != "candidate"
		)
		if expected_corners == 0 and not reasons:
			reasons["no_platform_corners"] += 1
		reason_totals.update(reasons)
		incomplete_platforms.append(
			f"{platform_key[0]} [{platform_index}] "
			f"({matched_corners}/{expected_corners} corners matched; "
			f"{distinct_end_count} distinct end nodes: {dict(reasons)})"
		)
	if incomplete_platforms:
		print(
			f"[Progress] Platform corner matches (matched/expected): "
			f"{dict(corner_match_distribution)}."
		)
		print(
			f"[Warning] {len(incomplete_platforms):,}/"
			f"{len(platforms_by_id):,} platforms have unmatched corners. "
			f"Reasons: "
			f"{dict(reason_totals)}. Examples: "
			+ "; ".join(incomplete_platforms[:12])
		)
	if stations_without_geometry:
		print(
			f"[Warning] No train-station geometry for "
			f"{len(stations_without_geometry):,} platform station(s): "
			+ ", ".join(stations_without_geometry[:12])
		)


def classify_platform_end_anchor_status(graph):
	"""Make every retained platform end a station anchor."""
	for _node, attributes in graph.nodes(data=True):
		if "platform_end" not in attributes.get("retained_for", set()):
			continue
		anchor_stations = set(attributes.get("platform_stations", set()))
		attributes["station_anchor_stations"] = anchor_stations
		attributes["is_station_anchor"] = True


def consolidate_nearby_platform_end_nodes(
	graph,
	station_geometries_by_name,
):
	"""Keep the station-center-nearest reachable endpoint within each cluster."""
	discarded_nodes = set()
	transitions = None
	for component in nx.connected_components(graph):
		nodes_by_station = defaultdict(list)
		for node in component:
			attributes = graph.nodes[node]
			if "platform_end" not in attributes.get("retained_for", set()):
				continue
			stations = set(attributes.get("platform_stations", set()))
			if len(stations) == 1:
				nodes_by_station[next(iter(stations))].append(node)

		for station_name, nodes in nodes_by_station.items():
			station_geometry = station_geometries_by_name.get(station_name)
			if len(nodes) < 2 or station_geometry is None:
				continue
			points = [Point(node) for node in nodes]
			tree = STRtree(points)
			parents = list(range(len(nodes)))

			def find(index):
				while parents[index] != index:
					parents[index] = parents[parents[index]]
					index = parents[index]
				return index

			def union(first, second):
				first_root = find(first)
				second_root = find(second)
				if first_root != second_root:
					parents[second_root] = first_root

			for index, point in enumerate(points):
				nearby_indexes = tree.query(
					point.buffer(
						PLATFORM_END_CONSOLIDATION_DISTANCE_M
					).envelope,
				)
				for nearby_index in nearby_indexes:
					nearby_index = int(nearby_index)
					if nearby_index <= index:
						continue
					if (
						point.distance(points[nearby_index])
						> PLATFORM_END_CONSOLIDATION_DISTANCE_M
					):
						continue
					first_attributes = graph.nodes[nodes[index]]
					second_attributes = graph.nodes[nodes[nearby_index]]
					first_platforms = {
						str(platform_id)
						for platform_id in first_attributes.get(
							"platform_ids", set()
						)
					}
					second_platforms = {
						str(platform_id)
						for platform_id in second_attributes.get(
							"platform_ids", set()
						)
					}
					first_corners = set(
						first_attributes.get("platform_end_corners", set())
					)
					second_corners = set(
						second_attributes.get("platform_end_corners", set())
					)
					if (
						first_platforms.isdisjoint(second_platforms)
						or first_corners.intersection(second_corners)
					):
						if transitions is None:
							transitions = angle_valid_path_transitions(
								graph
							)
						first_node = nodes[index]
						second_node = nodes[nearby_index]
						if (
							angle_valid_path_distance_within(
								graph,
								first_node,
								second_node,
								transitions,
								PLATFORM_END_PATH_DISTANCE_M,
							)
							is None
							or angle_valid_path_distance_within(
								graph,
								second_node,
								first_node,
								transitions,
								PLATFORM_END_PATH_DISTANCE_M,
							)
							is None
						):
							continue
						union(index, nearby_index)

			clusters = defaultdict(list)
			for index, node in enumerate(nodes):
				clusters[find(index)].append(node)
			center = station_geometry.centroid
			for cluster in clusters.values():
				if len(cluster) < 2:
					continue
				retained_node = min(
					cluster,
					key=lambda node: (
						center.distance(Point(node)),
						repr(node),
					),
				)
				for node in cluster:
					if node == retained_node:
						continue
					attributes = graph.nodes[node]
					retained_for = set(
						attributes.get("retained_for", set())
					)
					retained_for.discard("platform_end")
					if retained_for:
						attributes["retained_for"] = retained_for
					else:
						attributes.pop("retained_for", None)
					for key in (
						"platform_end_origins",
						"platform_end_corners",
						"platform_station_distances",
						"platform_stations",
						"platform_ids",
						"nearest_station",
						"nearest_station_distance_m",
						"nearest_platform",
						"nearest_platform_distance_m",
						"is_platform_border",
						"station_anchor_stations",
						"is_station_anchor",
					):
						attributes.pop(key, None)
					discarded_nodes.add(node)

	if discarded_nodes:
		print(
			f"[Progress] Consolidated {len(discarded_nodes):,} nearby "
			"platform-end node(s) into the station-center-nearest nodes."
		)
	return discarded_nodes


def classify_junction_locations(graph):
	"""Mark switches, crossings, and end-of-line locations."""
	for node in graph.nodes:
		degree = graph.degree(node)
		if degree == 1:
			graph.nodes[node].setdefault(
				"retained_for", set()
			).add("end_of_line")
		if degree == 4:
			graph.nodes[node].setdefault(
				"retained_for", set()
			).add("rail_rail_crossing")


def contract_graph_node(graph, node):
	"""Replace a degree-two node with one geometry-preserving edge."""
	if node not in graph or graph.degree(node) != 2:
		return False
	neighbors = list(graph.neighbors(node))
	if len(neighbors) != 2 or neighbors[0] == neighbors[1]:
		return False
	incident_edges = list(graph.edges(node, keys=True, data=True))
	if len(incident_edges) != 2:
		return False

	first, second = neighbors
	edge_by_neighbor = {
		(other if start == node else start): attributes
		for start, other, _key, attributes in incident_edges
	}
	first_edge = edge_by_neighbor.get(first)
	second_edge = edge_by_neighbor.get(second)
	if first_edge is None or second_edge is None:
		return False
	first_coordinates = list(first_edge.get("geometry", []))
	second_coordinates = list(second_edge.get("geometry", []))
	if not first_coordinates or not second_coordinates:
		return False
	if Point(first_coordinates[0]).distance(Point(first)) > Point(
		first_coordinates[-1]
	).distance(Point(first)):
		first_coordinates.reverse()
	if Point(second_coordinates[0]).distance(Point(node)) > Point(
		second_coordinates[-1]
	).distance(Point(node)):
		second_coordinates.reverse()
	first_coordinates[0] = first
	first_coordinates[-1] = node
	second_coordinates[0] = node
	second_coordinates[-1] = second
	combined_geometry = first_coordinates + second_coordinates[1:]
	combined_geometry[0] = first
	combined_geometry[-1] = second
	merged_data = dict(first_edge)
	merged_data.pop("edge_id", None)
	merged_data["geometry"] = combined_geometry
	merged_data["length_m"] = LineString(combined_geometry).length
	graph.remove_node(node)
	add_graph_edge(graph, first, second, **merged_data)
	return True


def contract_untyped_degree_two_nodes(graph):
	"""Contract untyped degree-two nodes before station-section splitting."""
	untyped_nodes = [
		node
		for node, attributes in graph.nodes(data=True)
		if not attributes.get("retained_for")
	]
	contracted_nodes = set()
	isolated_nodes = set()
	unhandled_nodes_by_degree = defaultdict(list)
	for node in untyped_nodes:
		if node not in graph or graph.nodes[node].get("retained_for"):
			continue
		degree = graph.degree(node)
		if degree == 0:
			graph.remove_node(node)
			isolated_nodes.add(node)
		elif degree == 2:
			if contract_graph_node(graph, node):
				contracted_nodes.add(node)
			else:
				unhandled_nodes_by_degree[degree].append(node)
		else:
			unhandled_nodes_by_degree[degree].append(node)

	if contracted_nodes:
		print(
			f"[Progress] Contracted {len(contracted_nodes):,} untyped "
			"degree-two nodes into edge geometry before station-section "
			"splitting."
		)
	if isolated_nodes:
		print(
			f"[Progress] Removed {len(isolated_nodes):,} isolated untyped "
			"nodes before station-section splitting."
		)
	for degree, nodes in sorted(unhandled_nodes_by_degree.items()):
		if degree > 2:
			print(
				f"[Warning] Kept {len(nodes):,} untyped node(s) with degree "
				f"{degree}; removing them would alter connectivity. "
				f"Examples: {nodes[:10]!r}"
			)
		else:
			print(
				f"[Warning] Kept {len(nodes):,} untyped node(s) with degree "
				f"{degree} because they could not be safely contracted. "
				f"Examples: {nodes[:10]!r}"
			)
	return contracted_nodes | isolated_nodes


def reduce_graph_to_locations(graph):
	"""Contract non-location degree-two nodes while retaining connectivity."""
	queue = deque(
		node for node, attributes in graph.nodes(data=True)
		if not attributes.get("retained_for")
	)
	queued = set(queue)
	while queue:
		node = queue.popleft()
		queued.discard(node)
		if node not in graph or graph.nodes[node].get("retained_for"):
			continue

		degree = graph.degree(node)
		neighbors = list(graph.neighbors(node))
		if degree <= 1:
			affected = list(graph.neighbors(node))
			graph.remove_node(node)
			for neighbor in affected:
				if neighbor not in queued:
					queue.append(neighbor)
					queued.add(neighbor)
			continue
		if degree != 2 or len(neighbors) != 2 or neighbors[0] == neighbors[1]:
			continue

		first, second = neighbors
		incident_edges = list(graph.edges(node, keys=True, data=True))
		if len(incident_edges) != 2:
			continue

		first_edge = incident_edges[0][3]
		edge_by_neighbor = {
			(other if start == node else start): attributes
			for start, other, _key, attributes in incident_edges
		}
		first_edge = edge_by_neighbor.get(first)
		second_edge = edge_by_neighbor.get(second)
		if first_edge is None or second_edge is None:
			continue
		first_coordinates = list(first_edge.get("geometry", []))
		second_coordinates = list(second_edge.get("geometry", []))
		if not first_coordinates or not second_coordinates:
			continue
		if Point(first_coordinates[0]).distance(Point(first)) > Point(
			first_coordinates[-1]
		).distance(Point(first)):
			first_coordinates.reverse()
		if Point(second_coordinates[0]).distance(Point(node)) > Point(
			second_coordinates[-1]
		).distance(Point(node)):
			second_coordinates.reverse()
		first_coordinates[0] = first
		first_coordinates[-1] = node
		second_coordinates[0] = node
		second_coordinates[-1] = second
		combined_geometry = first_coordinates + second_coordinates[1:]
		combined_geometry[0] = first
		combined_geometry[-1] = second
		merged_data = dict(first_edge)
		merged_data.pop("edge_id", None)
		merged_data["geometry"] = combined_geometry
		merged_data["length_m"] = LineString(combined_geometry).length
		graph.remove_node(node)
		add_graph_edge(graph, first, second, **merged_data)
		for neighbor in (first, second):
			if neighbor not in queued:
				queue.append(neighbor)
				queued.add(neighbor)


def station_anchor_nodes(graph):
	"""Return explicit station anchors, retaining compatibility with old graphs."""
	anchors = set()
	for node, attributes in graph.nodes(data=True):
		is_anchor = attributes.get("is_station_anchor")
		if is_anchor is None:
			retained_for = attributes.get("retained_for", set())
			is_anchor = (
				"platform_end" in retained_for
				or "station_boundary" in retained_for
			)
		if is_anchor:
			anchors.add(node)
	return anchors


def station_nodes_from_retained_platforms(graph, diagnostic_context=None):
	"""Assign nodes when their paths to the first anchors agree on a station."""
	message_prefix = (
		f"{diagnostic_context}: " if diagnostic_context else ""
	)
	print(
		f"[Progress] {message_prefix}Assigning station membership to "
		f"{graph.number_of_nodes():,} graph nodes..."
	)
	anchor_nodes = station_anchor_nodes(graph)
	station_nodes = {node: set() for node in graph}
	unassigned_anchors = 0
	for node in anchor_nodes:
		attributes = graph.nodes[node]
		memberships = {
			station
			for station in attributes.get("station_anchor_stations", set())
			if station and station != "None"
		}
		memberships.update(
			origin["station"]
			for origin in attributes.get("platform_end_origins", [])
			if origin.get("station") and origin["station"] != "None"
		)
		if not memberships:
			memberships = {
				station
				for station in attributes.get("platform_stations", set())
				if station and station != "None"
			}
		if not memberships:
			unassigned_anchors += 1
		station_nodes[node] = memberships
		attributes["platform_stations"] = set(memberships)

	conflicting_nodes = 0
	non_anchor_nodes = set(graph) - anchor_nodes
	for component in nx.connected_components(graph.subgraph(non_anchor_nodes)):
		boundary_anchors = {
			neighbor
			for node in component
			for neighbor in graph.neighbors(node)
			if neighbor in anchor_nodes
		}
		anchor_memberships = [
			station_nodes[anchor]
			for anchor in boundary_anchors
		]
		reachable_stations = set()
		for memberships in anchor_memberships:
			reachable_stations.update(memberships)
		if (
			anchor_memberships
			and all(len(memberships) == 1 for memberships in anchor_memberships)
			and len(reachable_stations) == 1
		):
			station = next(iter(reachable_stations))
			for node in component:
				station_nodes[node].add(station)
		elif boundary_anchors:
			conflicting_nodes += len(component)

	for node, memberships in station_nodes.items():
		if memberships:
			graph.nodes[node]["platform_stations"] = set(memberships)
		else:
			graph.nodes[node].pop("platform_stations", None)
	if unassigned_anchors or conflicting_nodes:
		print(
			f"[Warning] {message_prefix}{unassigned_anchors:,} "
			f"station anchors lack station "
			f"labels; {conflicting_nodes:,} nodes have conflicting paths and "
			"remain unassigned."
		)
	print(
		f"[Progress] {message_prefix}Assigned station membership to "
		f"{len(station_nodes):,} nodes."
	)
	return station_nodes


def station_platform_entries(data, platform_station_names_by_index):
	"""Return platform geometries and assignment metadata grouped by station."""
	platforms_by_station = defaultdict(list)
	for index, platform in data[data["railway"].eq("platform")].iterrows():
		station_name = platform_station_names_by_index.get(index)
		if not station_name or station_name == "None":
			continue
		platform_geometry = platform.geometry
		if platform_geometry is None or platform_geometry.is_empty:
			continue
		number = None
		for column in ("local_ref", "ref", "name"):
			value = platform.get(column)
			if (
				value is not None
				and str(value).strip().casefold() not in {"", "nan", "none"}
			):
				number = str(value).strip()
				break
		if number is None:
			number = str(len(platforms_by_station[station_name]) + 1)
		platforms_by_station[station_name].append((
			platform_geometry,
			number,
			str(index),
		))
	return platforms_by_station


def platform_boundary_rings(geometry):
	"""Yield polygon rings or line vertices that describe a platform boundary."""
	if isinstance(geometry, Polygon):
		yield geometry.exterior
		yield from geometry.interiors
	elif geometry.geom_type in {"LineString", "LinearRing"}:
		yield geometry
	else:
		for part in getattr(geometry, "geoms", ()):
			yield from platform_boundary_rings(part)


def platform_boundary_length_near_edge(platform_geometry, edge_geometry):
	"""Sum platform-boundary segments within the platform-edge distance limit."""
	total_length = 0.0
	for ring in platform_boundary_rings(platform_geometry):
		coordinates = list(ring.coords)
		for index, (first, second) in enumerate(zip(
			coordinates,
			coordinates[1:],
		)):
			boundary_segment = LineString([first, second])
			if (
				edge_geometry.distance(boundary_segment)
				<= PLATFORM_TRACK_ASSIGNMENT_DISTANCE_M
			):
				total_length += Point(first).distance(Point(second))
	return total_length


def assign_station_edges(graph, station_nodes, data=None, platform_station_names_by_index=None,):
	"""Assign each station edge to the nearby platform with most boundary length."""
	platforms_by_station = (
		station_platform_entries(data, platform_station_names_by_index)
		if data is not None and platform_station_names_by_index is not None
		else defaultdict(list)
	)
	assigned_platform_edges = 0
	edges_by_station = defaultdict(list)
	for first, second, edge_key, _ in list(
		graph.edges(keys=True, data=True)
	):
		if not graph.has_edge(first, second, edge_key):
			continue
		edge_data = graph[first][second][edge_key]
		common_stations = (
			station_nodes.get(first, set())
			& station_nodes.get(second, set())
		)
		station_name = (
			next(iter(common_stations))
			if len(common_stations) == 1
			else None
		)
		edge_data.pop("platform_number", None)
		coordinates = edge_data.get("geometry", [])
		if len(coordinates) < 2:
			edge_data["station"] = station_name or "None"
			continue
		edge_geometry = LineString(coordinates)
		edge_data["station"] = station_name or "None"
		if station_name is None:
			continue
		edges_by_station[station_name].append(
			(first, second, edge_key, edge_geometry, edge_data)
		)

	for station_name in sorted(edges_by_station):
		platform_entries = platforms_by_station.get(station_name, [])
		if not platform_entries:
			continue
		for first, second, _edge_key, edge_geometry, edge_data in (
			edges_by_station[station_name]
		):
			if any(
				"platform_end"
				not in graph.nodes[node].get("retained_for", set())
				for node in (first, second)
			):
				continue
			matching_platforms = []
			for platform_geometry, number, platform_id in platform_entries:
				nearby_length = platform_boundary_length_near_edge(
					platform_geometry,
					edge_geometry,
				)
				if nearby_length > 0:
					matching_platforms.append((
						-nearby_length,
						number,
						platform_id,
					))
			if matching_platforms:
				_, edge_data["platform_number"], _platform_id = min(
					matching_platforms
				)
				assigned_platform_edges += 1

	stations = {
		station
		for memberships in station_nodes.values()
		for station in memberships
	}
	stations_with_platform_edges = {
		edge_data["station"]
		for _, _, edge_data in graph.edges(data=True)
		if edge_data.get("platform_number") is not None
	}
	unassigned_stations = sorted(stations - stations_with_platform_edges)
	print(
		f"[Progress] Assigned platform numbers to "
		f"{assigned_platform_edges:,} track edges."
	)
	if unassigned_stations:
		print(
			"[Warning] No platform-numbered track edges found for station(s): "
			+ ", ".join(unassigned_stations)
		)


def angle_valid_path_transitions(graph):
	"""Precompute directed edge transitions that satisfy the turn-angle rule."""
	directed_states = []
	for first, second, edge_key, edge_data in graph.edges(
		keys=True, data=True
	):
		directed_states.extend((
			((first, second, edge_key), edge_data),
			((second, first, edge_key), edge_data),
		))

	directions = {
		state: edge_direction_from_node(edge_data, state[1])
		for state, edge_data in directed_states
	}
	transitions = {}
	for state, _ in directed_states:
		previous, current, _ = state
		incoming = directions[state]
		if incoming is None:
			continue
		valid_next_states = []
		for neighbor, edge_keys in graph[current].items():
			if neighbor == previous:
				continue
			for next_key in edge_keys:
				next_state = (current, neighbor, next_key)
				outgoing = directions[(neighbor, current, next_key)]
				if (
					outgoing is not None
					and angle_between_vectors(
						(0, 0), incoming, outgoing
					) > math.radians(90)
				):
					valid_next_states.append(next_state)
		if valid_next_states:
			transitions[state] = tuple(valid_next_states)
	return transitions


def nearest_track_segment_normal(coordinates, point):
	"""Return a unit normal to the nearest non-degenerate track segment."""
	point = Point(point)
	nearest_segment = None
	nearest_distance = math.inf
	for first, second in zip(coordinates, coordinates[1:]):
		segment = LineString([first, second])
		distance = segment.distance(point)
		length = math.hypot(
			second[0] - first[0],
			second[1] - first[1],
		)
		if length > 0 and distance < nearest_distance:
			nearest_distance = distance
			nearest_segment = (
				-(second[1] - first[1]) / length,
				(second[0] - first[0]) / length,
			)
	return nearest_segment


def has_valid_path_to_station_anchor(
	graph,
	start,
	station_name,
	station_nodes,
	anchor_stations,
	transitions,
):
	"""Find an angle-valid path to this station's anchor without crossing others."""
	if station_name in anchor_stations.get(start, set()):
		return True
	if station_nodes.get(start, set()) - {station_name}:
		return False

	start_states = [
		(start, neighbor, key)
		for neighbor, edge_keys in graph[start].items()
		for key in edge_keys
	]
	queue = deque(start_states)
	visited = set(start_states)
	while queue:
		previous, current, key = queue.popleft()
		if station_nodes.get(current, set()) - {station_name}:
			continue
		if station_name in anchor_stations.get(current, set()):
			return True
		if not graph.has_edge(previous, current, key):
			continue
		for state in transitions.get((previous, current, key), ()):
			if state not in visited:
				visited.add(state)
				queue.append(state)
	return False


def prune_station_boundary_nodes(graph, boundary_candidates):
	"""Keep the farthest pair of same-station boundaries on degree-2 paths."""
	boundaries_by_station = defaultdict(set)
	boundary_nodes = set(boundary_candidates)
	for node, station_names in boundary_candidates.items():
				for station_name in station_names:
					boundaries_by_station[station_name].add(node)

	blocked_nodes = station_anchor_nodes(graph) | boundary_nodes
	degree_two_nodes = {
				node
				for node in graph
				if node not in blocked_nodes and graph.degree(node) == 2
	}
	degree_two_components = {}
	for component in nx.connected_components(
				graph.subgraph(degree_two_nodes)
	):
				for node in component:
					degree_two_components[node] = component
	retained_boundaries = defaultdict(set)
	for station_name, station_boundaries in boundaries_by_station.items():
				eligible_nodes = set(station_boundaries)
				for boundary in station_boundaries:
					for neighbor in graph.neighbors(boundary):
						eligible_nodes.update(
							degree_two_components.get(neighbor, set())
						)
				for component in nx.connected_components(
					graph.subgraph(eligible_nodes)
				):
					group = component & station_boundaries
					if len(group) <= 2:
						for node in group:
							retained_boundaries[node].add(station_name)
						continue

					distance_graph = nx.Graph()
					distance_graph.add_nodes_from(component)
					for first, second, _edge_key, edge_data in graph.subgraph(
						component
					).edges(keys=True, data=True):
						length = edge_data.get("length_m")
						if length is None:
							coordinates = edge_data.get("geometry")
							if coordinates and len(coordinates) >= 2:
								length = LineString(coordinates).length
							else:
								length = Point(first).distance(Point(second))
						length = float(length)
						if not math.isfinite(length) or length < 0:
							raise ValueError(
								f"Invalid edge length {length!r} in station-boundary "
								"pruning."
							)
						previous_length = distance_graph.get_edge_data(
							first,
							second,
							{},
						).get("length_m")
						if previous_length is None or length < previous_length:
							distance_graph.add_edge(
								first,
								second,
								length_m=length,
							)

					ordered_boundaries = sorted(group, key=repr)
					farthest_pair = None
					farthest_distance = -1.0
					farthest_pair_key = None
					for index, first in enumerate(ordered_boundaries):
						distances = nx.single_source_dijkstra_path_length(
							distance_graph,
							first,
							weight="length_m",
						)
						for second in ordered_boundaries[index + 1:]:
							distance = distances[second]
							pair_key = (repr(first), repr(second))
							if (
								distance > farthest_distance
								and not math.isclose(
									distance,
									farthest_distance,
									abs_tol=1e-9,
								)
							) or (
								math.isclose(
									distance,
									farthest_distance,
									abs_tol=1e-9,
								)
								and (
									farthest_pair_key is None
									or pair_key < farthest_pair_key
								)
							):
								farthest_pair = (first, second)
								farthest_distance = distance
								farthest_pair_key = pair_key

					if farthest_pair is None:
						raise ValueError(
							"Could not select a farthest pair of station-boundary "
							"nodes."
						)
					for node in farthest_pair:
						retained_boundaries[node].add(station_name)
	return retained_boundaries


def add_station_boundaries_from_platform_end_lines(
	graph,
	station_centers,
):
	"""Create and prune station boundaries along platform-end projection lines."""
	lines_by_station = []
	search_line_records = []
	for platform_end_node, attributes in graph.nodes(data=True):
		for origin in attributes.get("platform_end_origins", []):
			if origin["is_platform_intersection"]:
				continue
			origin_record = {
				"platform_end_node": tuple(platform_end_node),
				"station": str(origin["station"]),
				"platform_id": str(origin["platform_id"]),
				"corner": tuple(origin["corner"]),
				"original_node": tuple(origin["original_node"]),
			}
			origin_key = (
				origin_record["platform_end_node"],
				origin_record["station"],
				origin_record["platform_id"],
				origin_record["corner"],
				origin_record["original_node"],
			)
			corner = origin["corner"]
			original_node = origin["original_node"]
			source_directions = local_directions_at(
				LineString(origin["track_geometry"]),
				Point(original_node),
			)
			if not source_directions:
				continue
			direction = origin["direction"]
			length = math.hypot(*direction)
			if length <= 1e-9:
				direction = nearest_track_segment_normal(
					origin["track_geometry"],
					corner,
				)
				if direction is None:
					continue
			else:
				direction = (
					direction[0] / length,
					direction[1] / length,
				)
			start = (
				corner[0] - direction[0]
				* STATION_BOUNDARY_LINE_EXTENSION_M,
				corner[1] - direction[1]
				* STATION_BOUNDARY_LINE_EXTENSION_M,
			)
			end = (
				corner[0] + direction[0]
				* STATION_BOUNDARY_LINE_EXTENSION_M,
				corner[1] + direction[1]
				* STATION_BOUNDARY_LINE_EXTENSION_M,
			)
			if origin["station"] in station_centers:
				boundary_line = LineString([start, end])
				lines_by_station.append((
					origin["station"],
					boundary_line,
					source_directions,
					origin_key,
					origin_record,
				))
				search_line_records.append({
					**origin_record,
					"geometry": boundary_line,
				})
	edge_geometry_point_records = collect_edge_geometry_point_records(graph)
	if not lines_by_station:
		return {
			"boundary_records": [],
			"search_lines": search_line_records,
			"edge_geometry_points": edge_geometry_point_records,
			"intersecting_edges": [],
			"nearest_geometry_points": [],
			"near_line_nodes": [],
		}

	def line_source_label(origin_record):
		return (
			f"{origin_record['station']} platform "
			f"{origin_record['platform_id']} corner "
			f"{origin_record['corner']}"
		)

	def collect_near_line_node_records():
		graph_nodes = [
			(node, Point(node), attributes)
			for node, attributes in graph.nodes(data=True)
		]
		node_tree = (
			STRtree([point for _, point, _ in graph_nodes])
			if graph_nodes else None
		)
		nodes_near_search_lines = {}
		for _, boundary_line, _, _, origin_record in lines_by_station:
			if node_tree is None:
				break
			source_label = line_source_label(origin_record)
			for node_index in node_tree.query(
				boundary_line.buffer(1.01),
				predicate="intersects",
			):
				node, point, attributes = graph_nodes[int(node_index)]
				distance = boundary_line.distance(point)
				if distance > 1.0:
					continue
				record = nodes_near_search_lines.setdefault(node, {
					"geometry": point,
					"node_id": str(attributes.get("node_id", node)),
					"distance_m": distance,
					"sources": set(),
				})
				record["distance_m"] = min(record["distance_m"], distance)
				record["sources"].add(source_label)
		return [
			{
				"geometry": record["geometry"],
				"node_id": record["node_id"],
				"distance_m": record["distance_m"],
				"search_lines": "; ".join(sorted(record["sources"])),
			}
			for record in nodes_near_search_lines.values()
		]

	near_line_node_records = collect_near_line_node_records()

	edge_records = [
		(first, second, edge_key, edge_data, LineString(edge_data["geometry"]))
		for first, second, edge_key, edge_data in graph.edges(
			keys=True, data=True
		)
		if len(edge_data.get("geometry", [])) >= 2
	]
	if not edge_records:
		return {
			"boundary_records": [],
			"search_lines": search_line_records,
			"edge_geometry_points": edge_geometry_point_records,
			"intersecting_edges": [],
			"nearest_geometry_points": [],
			"near_line_nodes": near_line_node_records,
		}
	edge_tree = STRtree([record[4] for record in edge_records])
	edge_records_by_key = {
		record[:3]: record for record in edge_records
	}
	new_geometry_points_by_edge = defaultdict(set)
	candidate_points_by_edge = defaultdict(set)
	search_edges_by_key = {}
	nearest_geometry_point_records = []
	for (
		station_name,
		boundary_line,
		source_directions,
		origin_key,
		origin_record,
	) in lines_by_station:
		for edge_index in edge_tree.query(
			boundary_line,
			predicate="intersects",
		):
			edge_record = edge_records[int(edge_index)]
			edge_key = edge_record[:3]
			intersecting_edge = search_edges_by_key.setdefault(
				edge_key,
				{
					"geometry": edge_record[4],
					"edge_id": str(
						edge_record[3].get(
							"edge_id",
							f"{edge_record[0]}-{edge_record[1]}-"
							f"{edge_record[2]}",
						)
					),
					"sources": set(),
				},
			)
			intersecting_edge["sources"].add(
				line_source_label(origin_record)
			)
			coordinates = edge_record[3]["geometry"]
			existing_vertices_on_line = [
				(
					boundary_line.distance(Point(coordinate[:2])),
					coordinate_index,
					tuple(coordinate[:2]),
				)
				for coordinate_index, coordinate in enumerate(coordinates)
				if boundary_line.distance(Point(coordinate[:2])) <= 1e-7
			]
			if existing_vertices_on_line:
				candidate_coordinates = [
					min(existing_vertices_on_line)[2]
				]
				coordinate_source = "existing_edge_vertex"
			else:
				intersection = boundary_line.intersection(edge_record[4])
				candidate_coordinates = [
					(float(point.x), float(point.y))
					for point in point_parts(intersection)
				]
				if not candidate_coordinates:
					raise ValueError(
						"Intersecting search line and edge produced no "
						f"intersection points: {edge_key!r}"
					)
				new_geometry_points_by_edge[edge_key].update(
					candidate_coordinates
				)
				coordinate_source = "line_edge_intersection"

			for candidate_coordinate in candidate_coordinates:
				candidate_point = Point(candidate_coordinate)
				candidate_points_by_edge[edge_key].add(
					candidate_coordinate
				)
				parallelism_passed = local_directions_are_parallel(
					source_directions,
					local_directions_at(
						edge_record[4],
						candidate_point,
					),
				)
				point_record = {
					"geometry": candidate_point,
					"edge_id": str(
						edge_record[3].get(
							"edge_id",
							f"{edge_record[0]}-{edge_record[1]}-"
							f"{edge_record[2]}",
						)
					),
					"distance_m": boundary_line.distance(candidate_point),
					"search_line": line_source_label(origin_record),
					"coordinate_source": coordinate_source,
					"parallelism_passed": parallelism_passed,
					"candidate_status": (
						"eligible"
						if parallelism_passed
						else "filtered_nonparallel"
					),
					"filter_reason": (
						""
						if parallelism_passed
						else (
							"Local edge geometry is not parallel to "
							"the source track direction."
						)
					),
					"_edge_key": edge_key,
					"_station": station_name,
					"_coordinate": candidate_coordinate,
					"_origin_key": origin_key,
					"_origin_record": origin_record,
				}
				nearest_geometry_point_records.append(point_record)
	intersecting_edge_records = [
		{
			"geometry": record["geometry"],
			"edge_id": record["edge_id"],
			"search_lines": "; ".join(sorted(record["sources"])),
		}
		for record in search_edges_by_key.values()
	]

	cuts_by_edge = defaultdict(list)
	for edge_key, points in new_geometry_points_by_edge.items():
		first, second, key = edge_key
		edge_data = graph[first][second][key]
		edge_data["geometry"] = insert_points_into_edge_geometry(
			edge_data["geometry"],
			points,
		)
		edge_data["length_m"] = LineString(edge_data["geometry"]).length
	for edge_key, points in candidate_points_by_edge.items():
		edge_geometry = edge_records_by_key[edge_key][4]
		cuts_by_edge[edge_key].extend(
			(
				edge_geometry.project(Point(coordinate)),
				coordinate,
			)
			for coordinate in points
		)
	aliases = split_graph_edges_at_points(
		graph,
		cuts_by_edge,
		merge_tolerance_m=1e-8,
	)
	for point_record in nearest_geometry_point_records:
		point_record["graph_node"] = aliases.get(
			point_record["_coordinate"],
			point_record["_coordinate"],
		)
		if point_record["graph_node"] not in graph:
			raise ValueError(
				"Unfiltered nearest geometry point was not split into a "
				f"graph node: {point_record['_coordinate']!r}"
			)
		point_record["is_graph_node"] = True

	coordinates_by_edge_station = defaultdict(
		lambda: defaultdict(dict)
	)
	for point_record in nearest_geometry_point_records:
		if not point_record["parallelism_passed"]:
			continue
		coordinates_by_edge_station[
			(
				point_record["_edge_key"],
				point_record["_station"],
				point_record["_origin_key"],
			)
		][point_record["graph_node"]] = point_record["_origin_record"]

	selected_candidate_keys = set()
	selected_nodes_by_origin = {}
	candidate_origins_by_node = defaultdict(dict)
	for (edge_key, station_name, origin_key), coordinates in (
		coordinates_by_edge_station.items()
	):
		center = station_centers[station_name]
		coordinate = max(
			coordinates.keys(),
			key=lambda point: (
				Point(point).distance(center),
				point,
			),
		)
		selected_nodes_by_origin[
			(edge_key, station_name, origin_key)
		] = coordinate
		selected_candidate_keys.add(
			(edge_key, station_name, origin_key, coordinate)
		)
		node = (float(coordinate[0]), float(coordinate[1]))
		if node not in graph:
			raise ValueError(
				"Selected station-boundary candidate is not a graph node: "
				f"{node!r}"
			)
		candidate_origins_by_node[node][origin_key] = (
			coordinates[coordinate]
		)

	for point_record in nearest_geometry_point_records:
		point_record["_selected_for_boundary"] = (
			point_record["_edge_key"],
			point_record["_station"],
			point_record["_origin_key"],
			point_record["graph_node"],
		) in selected_candidate_keys
		if point_record["_selected_for_boundary"]:
			point_record["boundary_node"] = point_record["graph_node"]
			point_record["candidate_status"] = "selected"
		elif point_record["parallelism_passed"]:
			selected_node = selected_nodes_by_origin.get(
				(
					point_record["_edge_key"],
					point_record["_station"],
					point_record["_origin_key"],
				)
			)
			if selected_node is None:
				raise ValueError(
					"A point passed local-parallelism but no boundary "
					"candidate was selected for its edge and search line."
				)
			point_record["candidate_status"] = "not_selected_furthest"
			point_record["filter_reason"] = (
				"Another locally parallel point on this edge for this "
				"search line is farther from the station center: "
				f"{selected_node!r}."
			)
	resolved_candidates = defaultdict(set)
	resolved_candidate_origins = defaultdict(dict)
	for node, origins in candidate_origins_by_node.items():
		resolved_node = aliases.get(node, node)
		resolved_candidate_origins[resolved_node].update(origins)
		resolved_candidates[resolved_node].update(
			origin["station"] for origin in origins.values()
		)
	near_line_node_records = collect_near_line_node_records()
	if not resolved_candidates:
		for point_record in nearest_geometry_point_records:
			for key in (
				"_edge_key",
				"_station",
				"_coordinate",
				"_origin_key",
				"_origin_record",
				"_selected_for_boundary",
			):
				point_record.pop(key, None)
		return {
			"boundary_records": [],
			"search_lines": search_line_records,
			"edge_geometry_points": collect_edge_geometry_point_records(graph),
			"intersecting_edges": intersecting_edge_records,
			"nearest_geometry_points": nearest_geometry_point_records,
			"near_line_nodes": near_line_node_records,
		}

	station_nodes = station_nodes_from_retained_platforms(
		graph,
		diagnostic_context="Station-boundary path check",
	)
	anchor_stations = {
		node: attributes.get("station_anchor_stations", set())
		for node, attributes in graph.nodes(data=True)
	}
	transitions = angle_valid_path_transitions(graph)
	remaining_boundaries = defaultdict(set)
	for node, station_names in resolved_candidates.items():
		for station_name in station_names:
			if not has_valid_path_to_station_anchor(
				graph,
				node,
				station_name,
				station_nodes,
				anchor_stations,
				transitions,
			):
				remaining_boundaries[node].add(station_name)

	retained_boundaries = prune_station_boundary_nodes(
		graph,
		remaining_boundaries,
	)
	for node, station_names in retained_boundaries.items():
		attributes = graph.nodes[node]
		attributes.setdefault("retained_for", set()).add(
			"station_boundary"
		)
		attributes["is_station_anchor"] = True
		attributes.setdefault("platform_stations", set()).update(
			station_names
		)
		attributes.setdefault("station_anchor_stations", set()).update(
			station_names
		)

	boundary_records = []
	for node, origins in resolved_candidate_origins.items():
		for origin in origins.values():
			station_name = origin["station"]
			is_retained = station_name in retained_boundaries.get(
				node,
				set(),
			)
			was_path_candidate = station_name in remaining_boundaries.get(
				node,
				set(),
			)
			boundary_records.append({
				**origin,
				"boundary_node": node,
				"status": (
					"retained"
					if is_retained
					else (
						"pruned_degree_two_chain"
						if was_path_candidate
						else "removed_anchor_path"
					)
				),
			})

	for point_record in nearest_geometry_point_records:
		if not point_record["_selected_for_boundary"]:
			continue
		station_name = point_record["_station"]
		boundary_node = point_record["boundary_node"]
		if station_name in retained_boundaries.get(boundary_node, set()):
			point_record["candidate_status"] = (
				"retained_station_boundary"
			)
			point_record["filter_reason"] = (
				"Retained as a station boundary."
			)
		elif station_name in remaining_boundaries.get(
			boundary_node,
			set(),
		):
			point_record["candidate_status"] = (
				"pruned_degree_two_chain"
			)
			point_record["filter_reason"] = (
				"Another boundary in the same station's degree-2-connected "
				"group was kept farther away."
			)
		else:
			point_record["candidate_status"] = "filtered_anchor_path"
			point_record["filter_reason"] = (
				"A valid path to an anchor for this station already exists."
			)
	for point_record in nearest_geometry_point_records:
		for key in (
			"_edge_key",
			"_station",
			"_coordinate",
			"_origin_key",
			"_origin_record",
			"_selected_for_boundary",
		):
			point_record.pop(key, None)
	return {
		"boundary_records": boundary_records,
		"search_lines": search_line_records,
		"edge_geometry_points": collect_edge_geometry_point_records(graph),
		"intersecting_edges": intersecting_edge_records,
		"nearest_geometry_points": nearest_geometry_point_records,
		"near_line_nodes": near_line_node_records,
	}


def write_station_boundary_geometry_points_map(
	boundary_diagnostics,
	output_file=OUTPUT_STATION_BOUNDARY_GEOMETRY_POINTS_MAP,
):
	"""Map every edge geometry vertex alongside generated search lines."""
	edge_geometry_point_records = boundary_diagnostics[
		"edge_geometry_points"
	]
	search_line_records = boundary_diagnostics["search_lines"]
	if not edge_geometry_point_records:
		raise ValueError("Cannot map edge geometry points: none were recorded")
	if not search_line_records:
		raise ValueError("Cannot map edge geometry points without search lines")

	points_map_data = gpd.GeoDataFrame(
		edge_geometry_point_records,
		geometry="geometry",
		crs=PROJECTED_CRS,
	).to_crs("EPSG:4326")
	search_line_map_data = gpd.GeoDataFrame(
		search_line_records,
		geometry="geometry",
		crs=PROJECTED_CRS,
	).to_crs("EPSG:4326")
	bounds = points_map_data.geometry.total_bounds
	line_bounds = search_line_map_data.geometry.total_bounds
	bounds = (
		min(bounds[0], line_bounds[0]),
		min(bounds[1], line_bounds[1]),
		max(bounds[2], line_bounds[2]),
		max(bounds[3], line_bounds[3]),
	)
	network_map = folium.Map(
		location=[
			(bounds[1] + bounds[3]) / 2,
			(bounds[0] + bounds[2]) / 2,
		],
		zoom_start=8,
		tiles="OpenStreetMap",
		prefer_canvas=True,
	)

	search_line_layer = folium.FeatureGroup(
		name="Boundary search lines (+/-100m from platform corner)",
		show=True,
	).add_to(network_map)
	for _, row in search_line_map_data.iterrows():
		coordinates = list(row.geometry.coords)
		folium.PolyLine(
			locations=[
				[coordinate[1], coordinate[0]]
				for coordinate in coordinates
			],
			color="#6a3d9a",
			weight=2,
			opacity=0.8,
			tooltip=(
				f"{row['station']} platform {row['platform_id']}; "
				f"corner {row['corner']}"
			),
		).add_to(search_line_layer)

	geometry_points_layer = folium.FeatureGroup(
		name="Every edge geometry point",
		show=True,
	).add_to(network_map)
	folium.GeoJson(
		points_map_data,
		marker=folium.CircleMarker(
			radius=2,
			color="#e31a1c",
			weight=1,
			fill=True,
			fill_color="#e31a1c",
			fill_opacity=0.8,
		),
		tooltip=folium.GeoJsonTooltip(
			fields=["edge_id", "vertex_index", "is_graph_node"],
			aliases=[
				"Edge",
				"Geometry vertex",
				"Current graph node",
			],
		),
	).add_to(geometry_points_layer)

	folium.LayerControl().add_to(network_map)
	network_map.fit_bounds([
		[bounds[1], bounds[0]],
		[bounds[3], bounds[2]],
	])
	network_map.save(ensure_parent_directory(output_file))
	print(
		f"[Progress] Wrote {len(points_map_data):,} edge geometry points "
		f"and {len(search_line_map_data):,} search lines to {output_file}."
	)


def connected_station_names(graph, nodes, station_nodes):
	"""Return all station labels attached to a calculated node set."""
	station_names = set()
	for node in nodes:
		station_names.update(station_nodes.get(node, set()))
		for _, _, edge_data in graph.edges(node, data=True):
			station_name = edge_data.get("station", "None")
			if station_name != "None":
				station_names.add(station_name)
	return tuple(sorted(station_names))


def edge_direction_from_node(edge_data, node):
	"""Return direction to the geometry point immediately beside ``node``."""
	coordinates = list(edge_data.get("geometry", []))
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


def valid_station_pair_edges(graph, station_nodes, first_station, second_station):
	"""Return edges that belong to at least one angle-valid station path."""
	allowed_stations = {first_station, second_station}
	directed_edges = []
	for first, second, edge_key, edge_data in graph.edges(
		keys=True, data=True
	):
		if first == second:
			continue
		directed_edges.extend([
			(first, second, edge_key, edge_data),
			(second, first, edge_key, edge_data),
		])

	start_states = set()
	target_states = set()
	transitions = {}
	for previous, current, edge_key, edge_data in directed_edges:
		current_stations = station_nodes.get(current, set())
		if current_stations - allowed_stations:
			continue
		state = (previous, current, edge_key)
		if first_station in station_nodes.get(previous, set()):
			start_states.add(state)
		if second_station in current_stations:
			target_states.add(state)
		if current_stations & allowed_stations:
			transitions[state] = []
			continue

		outgoing = []
		incoming_direction = edge_direction_from_node(edge_data, current)
		for neighbor, edge_keys in graph[current].items():
			if neighbor == previous:
				continue
			if station_nodes.get(neighbor, set()) - allowed_stations:
				continue
			for next_key, next_data in edge_keys.items():
				outgoing_direction = edge_direction_from_node(
					next_data, current
				)
				if incoming_direction is None or outgoing_direction is None:
					continue
				if angle_between_vectors(
					(0, 0),
					incoming_direction,
					outgoing_direction,
				) <= math.radians(90):
					continue
				outgoing.append((current, neighbor, next_key))
		transitions[state] = outgoing

	reachable = set(start_states)
	queue = deque(start_states)
	while queue:
		state = queue.popleft()
		for next_state in transitions.get(state, []):
			if next_state not in reachable:
				reachable.add(next_state)
				queue.append(next_state)

	reverse_transitions = {}
	for state, next_states in transitions.items():
		for next_state in next_states:
			reverse_transitions.setdefault(next_state, []).append(state)
	can_reach_target = set(target_states)
	queue = deque(target_states)
	while queue:
		state = queue.popleft()
		for previous_state in reverse_transitions.get(state, []):
			if previous_state not in can_reach_target:
				can_reach_target.add(previous_state)
				queue.append(previous_state)

	valid_states = reachable & can_reach_target
	return {
		(state[0], state[1], state[2])
		for state in valid_states
	}


def build_station_sections(graph, station_nodes):
	"""Build angle-valid paths between different assigned stations."""
	anchors = station_anchor_nodes(graph)
	station_nodes_by_anchor = defaultdict(set)
	for node in anchors:
		for station in station_nodes.get(node, set()):
			station_nodes_by_anchor[station].add(node)
	station_names = sorted(station_nodes_by_anchor)
	allowed_pairs = {
		tuple(sorted((first_station, second_station)))
		for index, first_station in enumerate(station_names)
		for second_station in station_names[index + 1:]
		if station_pair_is_within_distance(
			station_nodes_by_anchor[first_station],
			station_nodes_by_anchor[second_station],
			MAX_STATION_PAIR_DISTANCE_M,
		)
	}

	sections = defaultdict(set)
	transition_cache = {}
	terminal_cache = {}

	def expand_state(state):
		if state in transition_cache:
			return transition_cache[state], terminal_cache[state]
		previous, current, edge_key = state
		incoming = edge_direction_from_node(
			graph[previous][current][edge_key],
			current,
		)
		if incoming is None:
			transition_cache[state] = ()
			terminal_cache[state] = ()
			return (), ()
		next_states = []
		terminal_states = []
		for neighbor, edge_keys in graph[current].items():
			for next_key, next_data in edge_keys.items():
				next_state = (current, neighbor, next_key)
				outgoing = edge_direction_from_node(
					next_data,
					current,
				)
				if outgoing is None:
					continue
				angle = angle_between_vectors(
					(0, 0), incoming, outgoing
				)
				if angle <= math.radians(90):
					continue
				neighbor_stations = station_nodes.get(neighbor, set())
				if neighbor in anchors:
					for target_station in (
						neighbor_stations
					):
						terminal_states.append((
							next_state, target_station
						))
					continue
				next_states.append(next_state)
		transition_cache[state] = tuple(next_states)
		terminal_cache[state] = tuple(terminal_states)
		return transition_cache[state], terminal_cache[state]

	for first, second, edge_key in graph.edges(keys=True):
		if first not in anchors or second not in anchors:
			continue
		first_stations = station_nodes.get(first, set())
		second_stations = station_nodes.get(second, set())
		for first_station in first_stations:
			for second_station in second_stations:
				pair = tuple(sorted((first_station, second_station)))
				if first_station != second_station and pair in allowed_pairs:
					sections[pair].add((first, second, edge_key))
	for start in sorted(anchors):
		start_stations = station_nodes.get(start, set())
		if not start_stations:
			continue
		if not any(
			tuple(sorted((start_station, target_station)))
			in allowed_pairs
			for start_station in start_stations
			for target_station in station_names
			if target_station != start_station
		):
			continue
		start_states = {
			(start, neighbor, edge_key)
			for neighbor, edge_keys in graph[start].items()
			if neighbor not in anchors
			for edge_key in edge_keys
		}
		reachable = set(start_states)
		queue = deque(start_states)
		terminal_states = []
		transitions = defaultdict(list)
		while queue:
			state = queue.popleft()
			next_states, state_terminals = expand_state(state)
			for next_state, target_station in state_terminals:
				if target_station in start_stations:
					continue
				pairs = {
					tuple(sorted((start_station, target_station)))
					for start_station in start_stations
				}
				if pairs & allowed_pairs:
					terminal_states.append((
						state, next_state, target_station
					))
			transitions[state].extend(next_states)
			for next_state in next_states:
				if next_state not in reachable:
					reachable.add(next_state)
					queue.append(next_state)

		reverse = defaultdict(list)
		for state, next_states in transitions.items():
			for next_state in next_states:
				reverse[next_state].append(state)
		reachable_reverse = {
			state: [
				previous for previous in previous_states
				if previous in reachable
			]
			for state, previous_states in reverse.items()
		}
		for state, next_state, target_station in terminal_states:
			valid = {state, next_state}
			queue = deque([state])
			while queue:
				current = queue.popleft()
				for previous in reachable_reverse.get(current, []):
					if previous not in valid:
						valid.add(previous)
						queue.append(previous)
			for start_station in start_stations:
				if start_station == target_station:
					continue
				pair = tuple(sorted((start_station, target_station)))
				if pair not in allowed_pairs:
					continue
				for valid_state in valid:
					sections[pair].add((
						valid_state[0],
						valid_state[1],
						valid_state[2],
					))
	return dict(sections)


def station_pair_is_within_distance(first_nodes, second_nodes, maximum_distance):
	"""Return whether two station node sets are within a distance limit."""
	maximum_distance_squared = maximum_distance ** 2
	for first in first_nodes:
		for second in second_nodes:
			delta_x = first[0] - second[0]
			delta_y = first[1] - second[1]
			if delta_x * delta_x + delta_y * delta_y <= (
				maximum_distance_squared
			):
				return True
	return False


def trim_overdegree_station_ends(graph, station_nodes):
	"""Move station boundaries away from station-end nodes with degree greater than two."""
	station_names = sorted({
		station_name
		for memberships in station_nodes.values()
		for station_name in memberships
	})
	print(
		f"[Progress] Trimming over-degree ends for "
		f"{len(station_names):,} stations..."
	)
	for station_number, station_name in enumerate(station_names, start=1):
		print(
			f"[Progress] Trimming station ends: "
			f"{station_number:,}/{len(station_names):,} ({station_name})"
		)
		queue = [
		node for node, memberships in station_nodes.items()
		if station_name in memberships
		and any(not station_nodes[neighbor] for neighbor in graph.neighbors(node))
		and graph.degree(node) > 2
		]
		checked = set()
		while queue:
			node = queue.pop(0)
			if node in checked or station_name not in station_nodes[node]:
				continue
			checked.add(node)
			if graph.degree(node) <= 2:
				continue

			station_nodes[node].remove(station_name)
			for neighbor in graph.neighbors(node):
				if (
					station_name in station_nodes[neighbor]
					and graph.degree(neighbor) > 2
				):
					queue.append(neighbor)
	print("[Progress] Finished trimming over-degree station ends.")


def angle_between_vectors(center, first, second):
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


def next_path_nodes(graph, current_node, previous_node):
	"""Return forward neighbors, using the closest-angle pair at a junction."""
	neighbors = [neighbor for neighbor in graph.neighbors(current_node) if neighbor != previous_node]
	if len(neighbors) <= 2:
		return neighbors

	angle_pairs = [
		(
			angle_between_vectors(current_node, first, second),
			first,
			second,
		)
		for index, first in enumerate(neighbors)
		for second in neighbors[index + 1:]
	]
	_, first, second = min(angle_pairs, key=lambda item: item[0])
	return [first, second]


def append_known_unexplored(known_unexplored, seen_known_unexplored, state):
	if state not in seen_known_unexplored:
		seen_known_unexplored.add(state)
		known_unexplored.append(state)
	return known_unexplored


def safe_filename(value):
	"""Return a station name that is safe to use as a filename."""
	part = re.sub(r'[<>:"/\\|?*]+', "_", str(value))
	part = "_".join(part.split()).strip(" .")
	return part or "unknown"


def geojson_attribute_properties(attributes):
	"""Convert retained source attributes into a compact JSON property."""
	return {
		"source_attributes": json.dumps(
			attributes, ensure_ascii=False, default=str
		)
	}


def clear_output_directory(output_folder):
	"""Clear all generated files from an output directory."""
	clear_generated_output_directory(output_folder)


def write_geojson_with_fallback(data, output_file):
	"""Write GeoJSON atomically, using a fallback if the target is locked."""
	output_file = ensure_parent_directory(output_file)
	output_path = os.path.abspath(output_file)
	output_directory = os.path.dirname(output_path) or os.curdir
	file_descriptor, temporary_file = tempfile.mkstemp(
		prefix=".geojson_",
		suffix=".tmp",
		dir=output_directory,
	)
	os.close(file_descriptor)
	try:
		data.to_file(temporary_file, driver="GeoJSON")
		try:
			os.replace(temporary_file, output_path)
			return output_file
		except PermissionError:
			fallback_path = os.path.splitext(output_path)[0] + "_new.geojson"
			fallback_number = 2
			while os.path.exists(fallback_path):
				fallback_path = (
					f"{os.path.splitext(output_path)[0]}_new_"
					f"{fallback_number}.geojson"
				)
				fallback_number += 1
			os.replace(temporary_file, fallback_path)
			print(
				f"Could not replace locked file {output_file!r}; "
				f"wrote the new output to {fallback_path!r}."
			)
			return fallback_path
	finally:
		if os.path.exists(temporary_file):
			os.remove(temporary_file)


def write_platform_endpoint_diagnostic_map(
	graph,
	data,
	platform_station_names_by_index,
	output_file=OUTPUT_PLATFORM_ENDPOINT_DIAGNOSTIC_MAP,
):
	"""Write platform outlines, detected corners, track snaps, and links."""
	rejection_notes = graph.graph.get(
		"platform_endpoint_rejections",
		{},
	)
	selected_end_by_corner = {}
	end_corners_by_node = defaultdict(set)
	for node, attributes in graph.nodes(data=True):
		for platform_id, corner_index in attributes.get(
			"platform_end_corners", set()
		):
			key = (str(platform_id), int(corner_index))
			selected_end_by_corner[key] = node
			end_corners_by_node[node].add(key)

	platform_records = []
	track_records = []
	corner_records = []
	link_records = []
	end_records = []
	platform_geometries = []
	platforms = data[data["railway"].eq("platform")]
	endpoints_by_platform = platform_endpoints_by_index(
		data,
		platform_station_names_by_index,
	)
	for platform_index, platform in platforms.iterrows():
		platform_id = str(platform_index)
		geometry = platform.geometry
		if geometry is None or geometry.is_empty:
			continue
		platform_number = "unlabelled"
		for column in ("local_ref", "ref", "name"):
			value = platform.get(column)
			if (
				value is not None
				and str(value).strip().casefold() not in {"", "nan", "none"}
			):
				platform_number = str(value).strip()
				break
		station = platform_station_names_by_index.get(
			platform_index,
			"unassigned",
		)
		platform_records.append({
			"geometry": geometry,
			"platform_id": platform_id,
			"platform_number": platform_number,
			"station": station,
		})
		platform_geometries.append(geometry)

		for corner_index, corner in enumerate(
			endpoints_by_platform.get(platform_index, [])
		):
			key = (platform_id, corner_index)
			end_node = selected_end_by_corner.get(key)
			rejection = rejection_notes.get(key)
			if end_node is not None:
				status_note = (
					f"Matched to platform-end node {end_node}."
				)
			elif rejection and rejection.get("reason") == (
				"platform_intersection"
			):
				status_note = (
					"No node: this corner intersects another platform and "
					"is not at a rail-rail junction, so it is intentionally "
					"omitted."
				)
			else:
				status_note = "No track end selected."
			corner_records.append({
				"geometry": corner,
				"platform_id": platform_id,
				"platform_number": platform_number,
				"station": station,
				"corner_index": corner_index,
				"matched": end_node is not None,
				"selected_end": str(end_node) if end_node is not None else "none",
				"status_note": status_note,
			})
			if end_node is not None:
				end_point = Point(end_node)
				link_records.append({
					"geometry": LineString([
						corner.coords[0][:2],
						(end_point.x, end_point.y),
					]),
					"platform_id": platform_id,
					"platform_number": platform_number,
					"station": station,
					"corner_index": corner_index,
					"distance_m": corner.distance(end_point),
				})

	for node, corner_keys in end_corners_by_node.items():
		end_records.append({
			"geometry": Point(node),
			"platform_corners": ", ".join(
				f"{platform_id}:{corner_index}"
				for platform_id, corner_index in sorted(corner_keys)
			),
		})
	for track_index, track in data[
		data["railway"].eq("rail")
	].iterrows():
		if track.geometry is None or track.geometry.is_empty:
			continue
		track_records.append({
			"geometry": track.geometry,
			"track_ref": track.get("railway:track_ref"),
			"ref": track.get("ref"),
			"source_index": int(track_index),
		})

	def to_map_data(records):
		if not records:
			return None
		return gpd.GeoDataFrame(
			records,
			geometry="geometry",
			crs=PROJECTED_CRS,
		).to_crs("EPSG:4326")

	platform_map_data = to_map_data(platform_records)
	track_map_data = to_map_data(track_records)
	corner_map_data = to_map_data(corner_records)
	link_map_data = to_map_data(link_records)
	end_map_data = to_map_data(end_records)

	if platform_map_data is None or platform_map_data.empty:
		raise ValueError("Cannot create endpoint map without platform geometries")
	bounds = platform_map_data.geometry.total_bounds
	network_map = folium.Map(
		location=[
			(bounds[1] + bounds[3]) / 2,
			(bounds[0] + bounds[2]) / 2,
		],
		zoom_start=8,
		tiles="OpenStreetMap",
	)
	if track_map_data is not None:
		folium.GeoJson(
			track_map_data.to_json(),
			name="Filtered rail tracks",
			style_function=lambda feature: {
				"color": "#666666",
				"weight": 1,
				"opacity": 0.6,
			},
			tooltip=folium.GeoJsonTooltip(
				fields=["track_ref", "ref", "source_index"],
				aliases=["Track number", "Track ref", "Source index"],
			),
		).add_to(network_map)
	folium.GeoJson(
		platform_map_data.to_json(),
		name="Platform outlines",
		style_function=lambda feature: {
			"color": "#2864a5",
			"weight": 2,
			"fillColor": "#4c9be8",
			"fillOpacity": 0.15,
		},
		tooltip=folium.GeoJsonTooltip(
			fields=["platform_id", "platform_number", "station"],
			aliases=["Platform ID", "Number", "Station"],
		),
	).add_to(network_map)

	if corner_map_data is not None:
		corner_layer = folium.FeatureGroup(
			name="Calculated exterior corners",
			show=True,
		).add_to(network_map)
		intersection_corners = corner_map_data[
			corner_map_data["status_note"].str.startswith(
				"No node: this corner intersects another platform"
			)
		]
		if not intersection_corners.empty:
			intersection_count = len(intersection_corners)
			network_map.get_root().html.add_child(Element(
				'<div style="position:fixed;bottom:40px;left:10px;'
				'z-index:9999;max-width:430px;padding:8px 10px;'
				'background:rgba(255,255,255,0.94);border:1px solid #888;'
				'border-radius:4px;font:13px Arial,sans-serif">'
				'<b>Platform-end note:</b> '
				f'{intersection_count} corner(s) have no node because they '
				'intersect another platform away from a rail-rail junction. '
				'These endpoints are intentionally omitted; hover a red '
				'corner for details.</div>'
			))
		for _, row in corner_map_data.iterrows():
			status = row["status_note"]
			color = "#00a650" if row["matched"] else "#e31a1c"
			folium.CircleMarker(
				location=[row.geometry.y, row.geometry.x],
				radius=4,
				color=color,
				weight=1,
				fill=True,
				fill_color=color,
				fill_opacity=0.9,
				tooltip=(
					f"{row['station']} platform {row['platform_number']} "
					f"[{row['platform_id']}] corner {row['corner_index']}: "
					f"{status}; selected end {row['selected_end']}"
				),
			).add_to(corner_layer)

	if link_map_data is not None:
		folium.GeoJson(
			link_map_data.to_json(),
			name="Corner-to-selected-end links",
			style_function=lambda feature: {
				"color": "#ff8c00",
				"weight": 2,
				"opacity": 0.85,
			},
			tooltip=folium.GeoJsonTooltip(
				fields=[
					"station", "platform_number", "platform_id",
					"corner_index", "distance_m",
				],
				aliases=[
					"Station", "Platform number", "Platform ID",
					"Corner", "Link distance (m)",
				],
			),
		).add_to(network_map)
	if end_map_data is not None:
		end_layer = folium.FeatureGroup(
			name="Selected platform-end nodes",
			show=True,
		).add_to(network_map)
		for _, row in end_map_data.iterrows():
			folium.CircleMarker(
				location=[row.geometry.y, row.geometry.x],
				radius=5,
				color="#17365d",
				weight=1,
				fill=True,
				fill_color="#17365d",
				fill_opacity=0.9,
				tooltip=f"Platform-end node; corners {row['platform_corners']}",
			).add_to(end_layer)

	folium.LayerControl().add_to(network_map)
	network_map.fit_bounds([
		[bounds[1], bounds[0]],
		[bounds[3], bounds[2]],
	])
	network_map.save(ensure_parent_directory(output_file))
	print(f"[Progress] Wrote platform endpoint diagnostic map to {output_file}.")


def write_station_boundary_origin_diagnostic_map(
	graph,
	boundary_diagnostics,
	output_file=OUTPUT_STATION_BOUNDARY_ORIGIN_DIAGNOSTIC_MAP,
):
	"""Map platform ends, their boundary candidates, and pruning outcomes."""
	boundary_records = boundary_diagnostics["boundary_records"]
	search_line_records = boundary_diagnostics["search_lines"]
	intersecting_edge_records = boundary_diagnostics[
		"intersecting_edges"
	]
	nearest_geometry_point_records = boundary_diagnostics[
		"nearest_geometry_points"
	]
	near_line_node_records = boundary_diagnostics["near_line_nodes"]
	candidate_counts_by_endpoint = defaultdict(Counter)
	for record in boundary_records:
		candidate_counts_by_endpoint[
			tuple(record["platform_end_node"])
		][record["status"]] += 1

	endpoint_records = []
	for node, attributes in graph.nodes(data=True):
		if "platform_end" not in attributes.get("retained_for", set()):
			continue
		origins = attributes.get("platform_end_origins", [])
		candidate_counts = candidate_counts_by_endpoint.get(node, Counter())
		endpoint_records.append({
			"geometry": Point(node),
			"station": ", ".join(sorted({
				str(origin["station"]) for origin in origins
			})),
			"platform_ids": ", ".join(sorted({
				str(origin["platform_id"]) for origin in origins
			})),
			"retained_candidates": candidate_counts["retained"],
			"removed_candidates": (
				candidate_counts["removed_anchor_path"]
				+ candidate_counts["pruned_degree_two_chain"]
			),
		})
	if not endpoint_records:
		raise ValueError("Cannot create boundary diagnostic map without platform ends")

	candidate_groups = {}
	link_records = []
	for record in boundary_records:
		source = tuple(record["platform_end_node"])
		boundary = tuple(record["boundary_node"])
		status = record["status"]
		platform_id = str(record["platform_id"])
		corner = tuple(record["corner"])
		key = (boundary, record["station"], status)
		group = candidate_groups.setdefault(key, {
			"geometry": Point(boundary),
			"station": record["station"],
			"status": status,
			"source_platforms": set(),
		})
		group["source_platforms"].add(
			f"{platform_id} at {corner}"
		)
		if source != boundary:
			link_records.append({
				"geometry": LineString([source, boundary]),
				"station": record["station"],
				"platform_id": platform_id,
				"corner": str(corner),
				"status": status,
			})

	candidate_records = []
	for group in candidate_groups.values():
		group["source_platforms"] = ", ".join(
			sorted(group["source_platforms"])
		)
		candidate_records.append(group)

	def to_map_data(records):
		if not records:
			return None
		return gpd.GeoDataFrame(
			records,
			geometry="geometry",
			crs=PROJECTED_CRS,
		).to_crs("EPSG:4326")

	endpoint_map_data = gpd.GeoDataFrame(
		endpoint_records,
		geometry="geometry",
		crs=PROJECTED_CRS,
	).to_crs("EPSG:4326")
	candidate_map_data = to_map_data(candidate_records)
	link_map_data = to_map_data(link_records)
	search_line_map_data = to_map_data(search_line_records)
	intersecting_edge_map_data = to_map_data(
		intersecting_edge_records
	)
	nearest_geometry_point_map_data = to_map_data(
		nearest_geometry_point_records
	)
	near_line_node_map_data = to_map_data(near_line_node_records)
	bounds = endpoint_map_data.geometry.total_bounds
	for map_data in (
		candidate_map_data,
		search_line_map_data,
		intersecting_edge_map_data,
		nearest_geometry_point_map_data,
		near_line_node_map_data,
	):
		if map_data is None:
			continue
		candidate_bounds = map_data.geometry.total_bounds
		bounds = (
			min(bounds[0], candidate_bounds[0]),
			min(bounds[1], candidate_bounds[1]),
			max(bounds[2], candidate_bounds[2]),
			max(bounds[3], candidate_bounds[3]),
		)
	network_map = folium.Map(
		location=[
			(bounds[1] + bounds[3]) / 2,
			(bounds[0] + bounds[2]) / 2,
		],
		zoom_start=8,
		tiles="OpenStreetMap",
	)

	endpoint_layer = folium.FeatureGroup(
		name="Platform endpoints",
		show=True,
	).add_to(network_map)
	for _, row in endpoint_map_data.iterrows():
		folium.CircleMarker(
			location=[row.geometry.y, row.geometry.x],
			radius=5,
			color="#17365d",
			weight=1,
			fill=True,
			fill_color="#17365d",
			fill_opacity=0.9,
			tooltip=(
				f"Platform end; station(s): {row['station']}; "
				f"platform ID(s): {row['platform_ids']}; "
				f"retained boundary candidates: "
				f"{row['retained_candidates']}; removed candidates: "
				f"{row['removed_candidates']}"
			),
		).add_to(endpoint_layer)

	if search_line_map_data is not None:
		search_line_layer = folium.FeatureGroup(
			name="Boundary search lines (+/-100m from platform corner)",
			show=True,
		).add_to(network_map)
		for _, row in search_line_map_data.iterrows():
			coordinates = list(row.geometry.coords)
			folium.PolyLine(
				locations=[
					[coordinate[1], coordinate[0]]
					for coordinate in coordinates
				],
				color="#6a3d9a",
				weight=2,
				opacity=0.8,
				tooltip=(
					f"{row['station']} platform {row['platform_id']}; "
					f"corner {row['corner']}; source end "
					f"{row['platform_end_node']}"
				),
			).add_to(search_line_layer)

	if intersecting_edge_map_data is not None:
		edge_layer = folium.FeatureGroup(
			name="All edges intersecting boundary search lines",
			show=True,
		).add_to(network_map)
		for _, row in intersecting_edge_map_data.iterrows():
			coordinates = list(row.geometry.coords)
			folium.PolyLine(
				locations=[
					[coordinate[1], coordinate[0]]
					for coordinate in coordinates
				],
				color="#fdb863",
				weight=2,
				opacity=0.8,
				tooltip=(
					f"Edge {row['edge_id']}; intersects search line(s): "
					f"{row['search_lines']}"
				),
			).add_to(edge_layer)

	if nearest_geometry_point_map_data is not None:
		nearest_geometry_point_layer = folium.FeatureGroup(
			name=(
				"Unfiltered nearest points (split into graph nodes)"
			),
			show=True,
		).add_to(network_map)
		for _, row in nearest_geometry_point_map_data.iterrows():
			folium.CircleMarker(
				location=[row.geometry.y, row.geometry.x],
				radius=4,
				color="#ff00ff",
				weight=1,
				fill=True,
				fill_color="#ff00ff",
				fill_opacity=0.9,
				tooltip=(
					f"Edge {row['edge_id']} nearest geometry point; "
					f"{row['distance_m']:.2f}m from search line; "
					f"{row['search_line']}; graph node: "
					f"{row.get('is_graph_node', False)}; outcome: "
					f"{row.get('candidate_status', 'not evaluated')}; "
					f"reason: {row.get('filter_reason', '') or 'None'}"
				),
			).add_to(nearest_geometry_point_layer)

	if near_line_node_map_data is not None:
		node_layer = folium.FeatureGroup(
			name="All nodes on or within 1m of boundary search lines",
			show=True,
		).add_to(network_map)
		for _, row in near_line_node_map_data.iterrows():
			folium.CircleMarker(
				location=[row.geometry.y, row.geometry.x],
				radius=4,
				color="#00bcd4",
				weight=1,
				fill=True,
				fill_color="#00bcd4",
				fill_opacity=0.9,
				tooltip=(
					f"Node {row['node_id']}; distance "
					f"{row['distance_m']:.2f}m; near line(s): "
					f"{row['search_lines']}"
				),
			).add_to(node_layer)

	if link_map_data is not None:
		for status, color, name, dash_array, show in (
			(
				"retained",
				"#00a650",
				"Links to retained boundaries",
				None,
				True,
			),
			(
				"removed_anchor_path",
				"#e31a1c",
				"Links to candidates removed by anchor path",
				"5, 5",
				False,
			),
			(
				"pruned_degree_two_chain",
				"#ff7f00",
				"Links to boundaries pruned on degree-2 paths",
				"3, 3",
				False,
			),
		):
			layer = folium.FeatureGroup(name=name, show=show).add_to(
				network_map
			)
			for _, row in link_map_data[
				link_map_data["status"].eq(status)
			].iterrows():
				folium.PolyLine(
					locations=[
						[row.geometry.coords[0][1], row.geometry.coords[0][0]],
						[row.geometry.coords[-1][1], row.geometry.coords[-1][0]],
					],
					color=color,
					weight=2,
					opacity=0.8,
					dash_array=dash_array,
					tooltip=(
						f"{row['station']}; platform {row['platform_id']}; "
						f"corner {row['corner']}; status: {status}"
					),
				).add_to(layer)

	for status, color, name, show in (
		("retained", "#00a650", "Retained station boundaries", True),
		(
			"removed_anchor_path",
			"#e31a1c",
			"Candidates removed by anchor path",
			False,
		),
		(
			"pruned_degree_two_chain",
			"#ff7f00",
			"Boundaries pruned on degree-2 paths",
			False,
		),
	):
		layer = folium.FeatureGroup(name=name, show=show).add_to(
			network_map
		)
		if candidate_map_data is not None:
			for _, row in candidate_map_data[
				candidate_map_data["status"].eq(status)
			].iterrows():
				folium.CircleMarker(
					location=[row.geometry.y, row.geometry.x],
					radius=6,
					color=color,
					weight=2,
					fill=True,
					fill_color=color,
					fill_opacity=0.9,
					tooltip=(
						f"{row['station']} boundary candidate; {status}; "
						f"source platform(s): {row['source_platforms']}"
					),
				).add_to(layer)

	folium.LayerControl().add_to(network_map)
	network_map.fit_bounds([
		[bounds[1], bounds[0]],
		[bounds[3], bounds[2]],
	])
	network_map.save(ensure_parent_directory(output_file))
	print(
		"[Progress] Wrote station boundary origin diagnostic map to "
		f"{output_file}."
	)


def write_redefined_network_map(graph, output_file=OUTPUT_NETWORK_MAP):
	"""Write the redefined network with retained nodes prominently marked."""
	if not graph.nodes:
		raise ValueError("Cannot create a map for an empty graph")

	edge_records = [
		{
			"geometry": LineString(edge_attributes["geometry"]),
			"edge_id": edge_attributes["edge_id"],
			"source_node_id": graph.nodes[first]["node_id"],
			"target_node_id": graph.nodes[second]["node_id"],
		}
		for first, second, _edge_key, edge_attributes in graph.edges(
			keys=True, data=True
		)
		if edge_attributes.get("geometry")
	]
	edge_data = gpd.GeoDataFrame(
		edge_records,
		geometry="geometry",
		crs=PROJECTED_CRS,
	).to_crs("EPSG:4326")

	node_records = []
	for node, attributes in graph.nodes(data=True):
		retained_for = sorted(attributes.get("retained_for", set()))
		node_records.append({
			"node": node,
			"node_id": attributes["node_id"],
			"geometry": Point(node),
			"retained_for": retained_for,
			"station_anchor": attributes.get(
				"is_station_anchor",
				"station_boundary" in retained_for
				or "platform_end" in retained_for,
			),
			"signal_directions": sorted(
				attributes.get("signal_directions", set())
			),
			"station": attributes.get("station", "None"),
			"nearest_station": attributes.get("nearest_station"),
			"nearest_station_distance_m": attributes.get(
				"nearest_station_distance_m"
			),
			"nearest_platform": attributes.get("nearest_platform"),
			"nearest_platform_distance_m": attributes.get(
				"nearest_platform_distance_m"
			),
		})
	node_data = gpd.GeoDataFrame(
		node_records,
		geometry="geometry",
		crs=PROJECTED_CRS,
	).to_crs("EPSG:4326")

	centroid = node_data.geometry.union_all().centroid
	network_map = folium.Map(
		location=[centroid.y, centroid.x],
		zoom_start=8,
		tiles="OpenStreetMap",
	)
	folium.GeoJson(
		edge_data.to_json(),
		name="Redefined rail network",
		style_function=lambda feature: {
			"color": "#222222",
			"weight": 3,
			"opacity": 0.9,
		},
		tooltip=folium.GeoJsonTooltip(
			fields=["edge_id", "source_node_id", "target_node_id"],
			aliases=["Edge ID", "From node ID", "To node ID"],
		),
	).add_to(network_map)

	cause_colors = {
		"platform_end": "#e31a1c",
		"station_boundary": "#33a02c",
		"end_of_line": "#1f78b4",
		"switch": "#ff7f00",
		"signal": "#ffd92f",
		"rail_rail_crossing": "#6a3d9a",
	}
	for _, row in node_data.iterrows():
		causes = row["retained_for"]
		color = next(
			(
				color
				for cause, color in cause_colors.items()
				if cause in causes
			),
			"#808080",
		)
		popup = (
			f"Node ID: {row['node_id']}<br>"
			f"Coordinates: {row['node']}<br>"
			f"Retained for: {', '.join(causes)}<br>"
			f"Station anchor: {row['station_anchor']}<br>"
			f"Signal directions: "
			f"{', '.join(row['signal_directions'])}<br>"
			f"Station: {row['station']}<br>"
			f"Nearest station: {row['nearest_station']} "
			f"({row['nearest_station_distance_m']} m)<br>"
			f"Nearest platform: {row['nearest_platform']} "
			f"({row['nearest_platform_distance_m']} m)"
		)
		folium.CircleMarker(
			location=[row.geometry.y, row.geometry.x],
			radius=7 if causes else 3,
			color="#000000",
			weight=1 if causes else 0,
			fill=True,
			fill_color=color,
			fill_opacity=0.9 if causes else 0.65,
			tooltip=f"Node ID {row['node_id']}",
			popup=folium.Popup(popup, max_width=350),
		).add_to(network_map)

	folium.LayerControl().add_to(network_map)
	bounds = node_data.geometry.total_bounds
	network_map.fit_bounds([
		[bounds[1], bounds[0]],
		[bounds[3], bounds[2]],
	])
	network_map.save(ensure_parent_directory(output_file))
	return output_file


def write_station_outputs(graph, station_nodes, output_folder=OUTPUT_STATION_FOLDER):
	"""Write one GeoJSON containing the nodes and edges assigned to each station."""
	clear_output_directory(output_folder)
	station_names = sorted({
		station_name
		for memberships in station_nodes.values()
		for station_name in memberships
	})
	nodes_by_station = {station_name: set() for station_name in station_names}
	for node, memberships in station_nodes.items():
		if len(memberships) != 1:
			continue
		station_name = next(iter(memberships))
		nodes_by_station[station_name].add(node)
	non_station_graph = nx.MultiGraph()
	for first, second, edge_key, edge_data in graph.edges(
		keys=True, data=True
	):
		if edge_data.get("station", "None") == "None":
			non_station_graph.add_edge(
				first, second, key=edge_key, **edge_data
			)
	station_only_components = {}
	for component in nx.connected_components(non_station_graph):
		component_stations = connected_station_names(
			graph, component, station_nodes
		)
		if len(component_stations) == 1:
			station_only_components.setdefault(
				component_stations[0], []
			).append(component)

	for station_number, station_name in enumerate(station_names, start=1):
		print(
			f"[Progress] Writing station GeoJSON: "
			f"{station_number:,}/{len(station_names):,} ({station_name})"
		)
		nodes = nodes_by_station[station_name]
		station_graph_nodes = set(nodes)
		for first, second, edge_key, edge_data in graph.edges(
			keys=True, data=True
		):
			if edge_data.get("station") == station_name and (
				first in station_graph_nodes or second in station_graph_nodes
			):
				nodes.update((first, second))
		extra_components = station_only_components.get(station_name, [])
		extra_nodes = set().union(*extra_components) if extra_components else set()
		nodes.update(extra_nodes)
		records = [
			{
				"feature_type": "node",
				"station": (
					station_name if node not in extra_nodes else "None"
				),
				"geometry": Point(node),
				"retained_for": ", ".join(sorted(
					graph.nodes[node].get("retained_for", set())
				)),
				"signal_directions": sorted(
					graph.nodes[node].get("signal_directions", set())
				),
				"nearest_station": graph.nodes[node].get("nearest_station"),
				"nearest_station_distance_m": graph.nodes[node].get(
					"nearest_station_distance_m"
				),
				"nearest_platform": graph.nodes[node].get("nearest_platform"),
				"nearest_platform_distance_m": graph.nodes[node].get(
					"nearest_platform_distance_m"
				),
				**geojson_attribute_properties(
					graph.nodes[node].get("attributes", {})
				),
				"source_index": graph.nodes[node].get("source_index"),
			}
			for node in nodes
		]
		seen_edges = set()
		for node in nodes:
			for neighbor, edge_keys in graph[node].items():
				if (
					node not in station_graph_nodes
					or neighbor not in station_graph_nodes
				):
					continue
				for edge_key, edge_data in edge_keys.items():
					identifier = (node, neighbor, edge_key)
					reverse_identifier = (neighbor, node, edge_key)
					if identifier in seen_edges or reverse_identifier in seen_edges:
						continue
					if edge_data.get("station") != station_name:
						continue
					seen_edges.add(identifier)
					geometry = edge_data.get("geometry")
					if geometry:
						edge_attributes = dict(edge_data.get("attributes", {}))
						records.append({
							"feature_type": "track",
							"station": station_name,
							**({
								"platform_number": edge_data[
									"platform_number"
								]
							} if edge_data.get("platform_number") is not None
							else {}),
							"geometry": LineString(geometry),
							**geojson_attribute_properties(edge_attributes),
							"source_index": edge_data.get("source_index"),
							"length_m": edge_data.get("length_m"),
						})
		for component in extra_components:
			for first, second, edge_key in non_station_graph.edges(
				component, keys=True
			):
				edge_data = non_station_graph[first][second][edge_key]
				geometry = edge_data.get("geometry")
				if not geometry:
					continue
				records.append({
					"feature_type": "track",
					"station": "None",
					**({
						"platform_number": edge_data["platform_number"]
					} if edge_data.get("platform_number") is not None else {}),
					"geometry": LineString(geometry),
					**geojson_attribute_properties(
						edge_data.get("attributes", {})
					),
					"source_index": edge_data.get("source_index"),
					"length_m": edge_data.get("length_m"),
				})
		track_endpoints = {
			tuple(coordinate)
			for record in records
			if record["feature_type"] == "track"
			for coordinate in (
				list(record["geometry"].coords)[0],
				list(record["geometry"].coords)[-1],
			)
		}
		records = [
			record for record in records
			if record["feature_type"] == "track"
			or any(
				tuple(coordinate) in track_endpoints
				for coordinate in (
					record["geometry"].coords[0],
					record["geometry"].coords[-1],
				)
			)
		]
		if not records:
			print(
				f"[Progress] Skipping empty station GeoJSON for "
				f"{station_name}."
			)
			continue
		output_path = os.path.join(
			output_folder,
			f"{safe_filename(station_name)}.geojson",
		)
		write_geojson_with_fallback(
			gpd.GeoDataFrame(
			records,
			geometry="geometry",
			crs=PROJECTED_CRS,
			).to_crs("EPSG:4326"),
			output_path,
		)
	print(
		f"[Progress] Wrote {len(station_names):,} station GeoJSON files "
		f"to {output_folder}."
	)


def write_between_station_outputs(graph, station_nodes, output_folder=OUTPUT_COMPONENT_FOLDER):
	"""Write only angle-valid paths between each pair of stations."""
	clear_output_directory(output_folder)

	station_names = sorted({
		station_name
		for memberships in station_nodes.values()
		for station_name in memberships
	})
	sections_by_pair = build_station_sections(graph, station_nodes)
	written = 0

	for (first_station, second_station), valid_edges in sections_by_pair.items():
		unique_edges = {
			(
				min(first, second),
				max(first, second),
				edge_key,
			)
			for first, second, edge_key in valid_edges
		}
		section_nodes = {
			node
			for first, second, edge_key in unique_edges
			for node in (first, second)
		}
		unique_edges = {
			(first, second, edge_key)
			for first, second, edge_key in unique_edges
			if (
				graph[first][second][edge_key].get("station", "None")
				== "None"
				or graph[first][second][edge_key].get("station", "None")
				in {first_station, second_station}
			)
		}
		section_nodes = {
			node
			for first, second, edge_key in unique_edges
			for node in (first, second)
		}

		features = []
		for node in section_nodes:
			node_stations = station_nodes.get(node, set())
			station_label = next(
				(
					station for station in (first_station, second_station)
					if station in node_stations
				),
				"None",
			)
			features.append({
				"feature_type": "node",
				"station": station_label,
				"geometry": Point(node),
				"retained_for": ", ".join(sorted(
					graph.nodes[node].get("retained_for", set())
				)),
				"nearest_station": graph.nodes[node].get("nearest_station"),
				"nearest_station_distance_m": graph.nodes[node].get(
					"nearest_station_distance_m"
				),
				"nearest_platform": graph.nodes[node].get("nearest_platform"),
				"nearest_platform_distance_m": graph.nodes[node].get(
					"nearest_platform_distance_m"
				),
				**geojson_attribute_properties(
					graph.nodes[node].get("attributes", {})
				),
				"source_index": graph.nodes[node].get("source_index"),
			})
		for first, second, edge_key in unique_edges:
			edge_data = graph[first][second][edge_key]
			geometry = edge_data.get("geometry")
			if not geometry:
				continue
			features.append({
				"feature_type": "track",
				"station": edge_data.get("station", "None"),
				**({
					"platform_number": edge_data["platform_number"]
				} if edge_data.get("platform_number") is not None else {}),
				"geometry": LineString(geometry),
				**geojson_attribute_properties(
					edge_data.get("attributes", {})
				),
				"source_index": edge_data.get("source_index"),
				"length_m": edge_data.get("length_m"),
			})

		if not features:
			continue
		name = "__".join((
			safe_filename(first_station),
			safe_filename(second_station),
		))
		output_path = os.path.join(output_folder, f"{name}.geojson")
		write_geojson_with_fallback(
			gpd.GeoDataFrame(
			features,
			geometry="geometry",
			crs=PROJECTED_CRS,
			).to_crs("EPSG:4326"),
			output_path,
		)
		written += 1
	print(
		f"[Progress] Wrote {written:,} between-station GeoJSON files "
		f"to {output_folder}."
	)


def build_graph(
	input_file=INPUT_FILE,
	speed_limit_source_file=SPEED_LIMIT_SOURCE_FILE,
):
	cleanup_stale_output_files(
		(
			(OUTPUT_NETWORK_SPLIT_DIR, "third_try_filtered_data*.geojson"),
			(OUTPUT_NETWORK_SPLIT_DIR, "third_try_non_track_data*.geojson"),
			(MAPS_DIR, "redefined_network_map*.html"),
			(MAPS_DIR, "platform_endpoint_diagnostic_map*.html"),
			(MAPS_DIR, "station_boundary_origin_diagnostic_map*.html"),
			(MAPS_DIR, "station_boundary_geometry_points_map*.html"),
		)
	)
	clear_output_directory(OUTPUT_COMPONENT_FOLDER)
	clear_output_directory(OUTPUT_STATION_FOLDER)
	"""Run the complete filtering, graph-building, and GeoJSON export pipeline."""
	print(f"[Progress] Reading input data from {input_file}...")
	data = gpd.read_file(input_file)
	if data.empty:
		raise ValueError(f"No features found in {input_file}")
	if data.crs is None:
		raise ValueError("Input GeoJSON has no CRS")
	print(f"[Progress] Loaded {len(data):,} input features.")
	if speed_limit_source_file is not None:
		print(
			f"[Progress] Loading supplemental platform and speed-limit data "
			f"from "
			f"{speed_limit_source_file}..."
		)
		speed_limit_source = gpd.read_file(speed_limit_source_file)
		if speed_limit_source.empty:
			raise ValueError(
				f"No features found in {speed_limit_source_file}"
			)
		data, updated_platforms, added_platforms = (
			supplement_platform_features(
				data,
				speed_limit_source,
				source_name=speed_limit_source_file,
			)
		)
		print(
			f"[Progress] Used fallback geometry for "
			f"{updated_platforms:,} matching platforms and added "
			f"{added_platforms:,} fallback-only platforms."
		)
		data = supplement_missing_speed_limits(
			data,
			speed_limit_source,
			source_name=speed_limit_source_file,
		)
		supplemented_count = int(
			data["maxspeed_source_dataset"]
			.eq(str(speed_limit_source_file))
			.sum()
		)
		print(
			f"[Progress] Added {supplemented_count:,} missing speed-limit "
			"tags by matching source feature IDs."
		)

	filtered_data = filter_input_features(data)
	_, platform_station_names_by_index = station_platform_names(filtered_data)
	filtered_data = remove_utrecht_platform_source_row(
		filtered_data,
		platform_station_names_by_index,
	)
	platform_station_names_by_index.pop(19, None)
	filtered_data = remove_custom_platform_components(
		filtered_data,
		platform_station_names_by_index,
	)
	station_centers = {
		name: geometry.centroid
		for name, geometry in train_station_geometries_by_name(
			filtered_data
		).items()
	}
	platform_corners_by_platform = platform_endpoints_by_index(
		filtered_data,
		platform_station_names_by_index,
	)
	write_geojson_with_fallback(
		filtered_data.to_crs("EPSG:4326"),
		OUTPUT_FILTERED_DATA,
	)
	print(f"[Progress] Wrote filtered data to {OUTPUT_FILTERED_DATA}.")
	non_track_data = filtered_data[
		~filtered_data["railway"].eq("rail")
	].copy()
	write_geojson_with_fallback(
		non_track_data.to_crs("EPSG:4326"),
		OUTPUT_NON_TRACK_DATA,
	)
	print(
		f"[Progress] Wrote {len(non_track_data):,} non-track features to "
		f"{OUTPUT_NON_TRACK_DATA}."
	)

	graph = nx.MultiGraph()
	add_track_edges(graph, filtered_data)
	print(
		f"[Progress] Built graph with {graph.number_of_nodes():,} nodes and "
		f"{graph.number_of_edges():,} edges."
	)
	# Temporarily omit signal nodes; restore the full call to re-enable them.
	# add_dataset_location_nodes(graph, filtered_data)
	add_dataset_location_nodes(
		graph,
		filtered_data[filtered_data["railway"].eq("switch")],
	)
	remove_degree_two_switch_nodes(graph)

	# Redefine the graph immediately after loading the filtered rail network.
	mark_platform_end_nodes(
		graph,
		filtered_data,
		platform_station_names_by_index,
		platform_corners_by_platform,
	)
	classify_junction_locations(graph)
	reduce_graph_to_locations(graph)
	print(
		f"[Progress] Reduced graph to {graph.number_of_nodes():,} location "
		f"nodes and {graph.number_of_edges():,} edges."
	)
	boundary_diagnostics = add_station_boundaries_from_platform_end_lines(
		graph,
		station_centers,
	)
	removed_untyped_nodes = contract_untyped_degree_two_nodes(graph)
	for point_record in boundary_diagnostics["nearest_geometry_points"]:
		if point_record.get("graph_node") in removed_untyped_nodes:
			point_record["is_graph_node"] = False
			reason = point_record.get("filter_reason", "").strip()
			point_record["filter_reason"] = " ".join(
				part
				for part in (
					reason,
					"Its untyped node was contracted into edge geometry "
					"before station-section splitting.",
				)
				if part
			)
	station_nodes = station_nodes_from_retained_platforms(
		graph,
		diagnostic_context="Final membership after station-boundary assignment",
	)
	write_platform_endpoint_diagnostic_map(
		graph,
		filtered_data,
		platform_station_names_by_index,
	)
	write_station_boundary_origin_diagnostic_map(
		graph,
		boundary_diagnostics,
	)
	write_station_boundary_geometry_points_map(
		boundary_diagnostics,
	)
	assign_station_edges(
		graph,
		station_nodes,
		filtered_data,
		platform_station_names_by_index,
	)
	for node, memberships in station_nodes.items():
		graph.nodes[node]["station"] = ", ".join(sorted(memberships)) or "None"
	write_redefined_network_map(graph)
	write_between_station_outputs(graph, station_nodes)
	write_station_outputs(graph, station_nodes)
	print("[Progress] Processing complete.")
	return graph


if __name__ == "__main__":
	build_graph()
