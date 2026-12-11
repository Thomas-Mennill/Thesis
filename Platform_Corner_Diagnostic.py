"""Generate a vertex-level platform-corner diagnostic map.

Example:
    python Platform_Corner_Diagnostic.py --network third_try_filtered_data.geojson \
        --platform-index 97 --platform-index 695 \
        --output platform_3a_3b_nijmegen_corner_diagnostic.html
"""

import argparse
import html
import math
from collections import Counter
from pathlib import Path

import folium
import geopandas as gpd
from branca.element import Element
from shapely.geometry import Point
from shapely.ops import nearest_points
from shapely.strtree import STRtree

from project_paths import SPECIFIC_MAPS_DIR

from Split_Network_Into_Sections_Experimental import (
    MAX_PLATFORM_END_CORNER_DISTANCE_M,
    PLATFORM_CORNER_FALLBACK_MAX_ANGLE_DEGREES,
    PROJECTED_CRS,
    platform_corner_count_for,
    platform_endpoints,
    platform_track_geometry_index,
    polygon_exterior_vertices,
    polygon_parts,
    station_platform_names,
)


STATUS_COLORS = {
    "chosen": "#008f5a",
    "eligible": "#2878b5",
    "competitor-blocked": "#df8b00",
    "too-far": "#c62828",
    "angle-excluded": "#737373",
}


def exterior_coordinates(polygon):
    coordinates = []
    for coordinate in polygon.exterior.coords:
        if not coordinates or coordinate != coordinates[-1]:
            coordinates.append(coordinate)
    if len(coordinates) > 1 and coordinates[0] == coordinates[-1]:
        coordinates.pop()
    return coordinates


def build_competitor_index(data):
    """Build the same global exterior-vertex competition index as production."""
    records = []
    for platform_index, platform in data[
        data["railway"].eq("platform")
    ].iterrows():
        geometry = platform.geometry
        if geometry is None or geometry.is_empty:
            continue
        for component_index, component in enumerate(
            polygon_parts(geometry), start=1
        ):
            for vertex_index, point, has_long_width, _preferred in (
                polygon_exterior_vertices(component)
            ):
                records.append({
                    "point": point,
                    "has_long_width": has_long_width,
                    "platform_index": platform_index,
                    "component_index": component_index,
                    "vertex_index": vertex_index,
                })
    geometries = [record["point"] for record in records]
    return (
        STRtree(geometries) if geometries else None,
        geometries,
        [record["has_long_width"] for record in records],
        records,
    )


def interior_angle_degrees(coordinates, vertex_index):
    current = coordinates[vertex_index]
    previous = coordinates[vertex_index - 1]
    following = coordinates[(vertex_index + 1) % len(coordinates)]
    incoming = (
        current[0] - previous[0],
        current[1] - previous[1],
    )
    outgoing = (
        following[0] - current[0],
        following[1] - current[1],
    )
    turn = math.degrees(math.atan2(
        incoming[0] * outgoing[1] - incoming[1] * outgoing[0],
        incoming[0] * outgoing[0] + incoming[1] * outgoing[1],
    ))
    signed_area_twice = sum(
        coordinates[index][0]
        * coordinates[(index + 1) % len(coordinates)][1]
        - coordinates[(index + 1) % len(coordinates)][0]
        * coordinates[index][1]
        for index in range(len(coordinates))
    )
    orientation = 1 if signed_area_twice > 0 else -1
    return 180.0 - orientation * turn


def competitor_blocking_vertex(
    snapped_point,
    distance,
    has_long_width,
    competitor_tree,
    competitor_vertices,
    competitor_priorities,
):
    if competitor_tree is None:
        return None
    nearby_indexes = competitor_tree.query(
        snapped_point.buffer(distance).envelope
    )
    blocking = [
        int(index)
        for index in nearby_indexes
        if (
            (not has_long_width or competitor_priorities[int(index)])
            and snapped_point.distance(
                competitor_vertices[int(index)]
            ) < distance
        )
    ]
    if not blocking:
        return None
    return min(
        blocking,
        key=lambda index: snapped_point.distance(
            competitor_vertices[index]
        ),
    )


def platform_label(platform, platform_index):
    for column in ("local_ref", "ref", "name"):
        value = platform.get(column)
        if value is not None and str(value).strip().casefold() not in {
            "", "nan", "none"
        }:
            return str(value).strip()
    return str(platform_index)


def analyze_platform(
    data,
    platform_index,
    station_name,
    track_tree,
    track_geometries,
    competitor_tree,
    competitor_vertices,
    competitor_priorities,
    competitor_records,
):
    platform = data.loc[platform_index]
    geometry = platform.geometry
    if geometry is None or geometry.is_empty:
        raise ValueError(f"Platform {platform_index} has no geometry.")
    components = list(polygon_parts(geometry))
    if not components:
        raise ValueError(
            f"Platform {platform_index} is not a polygon or multipolygon."
        )

    requested_count = platform_corner_count_for(station_name, platform)
    selected_points = platform_endpoints(
        geometry,
        track_tree,
        track_geometries,
        competitor_tree,
        competitor_vertices,
        competitor_priorities,
        requested_count,
    )
    chosen_coordinates = {
        tuple(point.coords[0][:2]) for point in selected_points
    }

    output = []
    for component_index, component in enumerate(components, start=1):
        coordinates = exterior_coordinates(component)
        if len(coordinates) < 3:
            continue
        candidate_metadata = {
            vertex_index: (has_long_width, preferred)
            for (
                vertex_index,
                _point,
                has_long_width,
                preferred,
            ) in polygon_exterior_vertices(component)
        }
        for vertex_index, coordinate in enumerate(coordinates):
            point = Point(coordinate)
            angle = interior_angle_degrees(coordinates, vertex_index)
            long_width = None
            preferred_angle = False
            blocker = None
            track_index = int(track_tree.nearest(point))
            snapped_point = nearest_points(
                point, track_geometries[track_index]
            )[1]
            track_gap = point.distance(snapped_point)

            if not (
                0.0 < angle
                <= PLATFORM_CORNER_FALLBACK_MAX_ANGLE_DEGREES + 1e-9
            ):
                status = "angle-excluded"
            else:
                long_width, preferred_angle = candidate_metadata[
                    vertex_index
                ]
                if track_gap > MAX_PLATFORM_END_CORNER_DISTANCE_M:
                    status = "too-far"
                else:
                    blocker = competitor_blocking_vertex(
                        snapped_point,
                        track_gap,
                        long_width,
                        competitor_tree,
                        competitor_vertices,
                        competitor_priorities,
                    )
                    status = (
                        "competitor-blocked"
                        if blocker is not None
                        else "eligible"
                    )

            chosen = tuple(point.coords[0][:2]) in chosen_coordinates
            if chosen:
                status = "chosen"

            output.append({
                "platform_index": platform_index,
                "platform_label": platform_label(platform, platform_index),
                "station": station_name,
                "component_index": component_index,
                "vertex_index": vertex_index + 1,
                "vertex_label": f"P{component_index}-V{vertex_index + 1}",
                "point": point,
                "snapped_point": snapped_point,
                "track_geometry": track_geometries[track_index],
                "angle": angle,
                "track_gap": track_gap,
                "long_width": long_width,
                "status": status,
                "chosen": chosen,
                "requested_count": requested_count,
                "preferred_angle": preferred_angle,
                "blocker": (
                    competitor_records[blocker]
                    if blocker is not None else None
                ),
            })

    for record in output:
        if record["status"] == "chosen":
            record["decision"] = "Selected by the production ranking."
        elif record["status"] == "angle-excluded":
            record["decision"] = (
                f"Interior angle {record['angle']:.1f} degrees exceeds "
                f"the {PLATFORM_CORNER_FALLBACK_MAX_ANGLE_DEGREES:g} degree "
                "corner limit."
            )
        elif record["status"] == "too-far":
            record["decision"] = (
                f"Nearest rail is {record['track_gap']:.2f} m away; "
                f"the limit is {MAX_PLATFORM_END_CORNER_DISTANCE_M:g} m."
            )
        elif record["status"] == "competitor-blocked":
            blocker = record["blocker"]
            blocker_platform = data.loc[blocker["platform_index"]]
            blocker_name = platform_label(
                blocker_platform, blocker["platform_index"]
            )
            blocker_point = blocker["point"]
            record["decision"] = (
                f"Platform {blocker_name} vertex "
                f"P{blocker['component_index']}-V"
                f"{blocker['vertex_index'] + 1} is closer to the rail snap."
            )
        else:
            record["decision"] = (
                f"Eligible but not selected; "
                f"{record['requested_count']} ends requested."
            )
    return output


def resolve_platform_indexes(data, requested_indexes, requested_ids):
    platforms = data[data["railway"].eq("platform")]
    if not requested_indexes and not requested_ids:
        raise ValueError(
            "Select at least one platform with --platform-index or "
            "--platform-id."
        )

    selected = set()
    for index in requested_indexes:
        if index not in platforms.index:
            raise ValueError(f"No railway platform has source index {index}.")
        selected.add(index)
    for requested_id in requested_ids:
        matches = [
            index
            for index, platform in platforms.iterrows()
            if str(platform.get("@id", platform.get("id", "")))
            == requested_id
        ]
        if not matches:
            raise ValueError(f"No railway platform has ID {requested_id!r}.")
        selected.update(matches)
    return sorted(selected)


def nearby_track_data(data, platform_indexes, buffer_m):
    selected_geometries = [
        data.loc[index].geometry
        for index in platform_indexes
        if data.loc[index].geometry is not None
        and not data.loc[index].geometry.is_empty
    ]
    context = selected_geometries[0].buffer(buffer_m)
    for geometry in selected_geometries[1:]:
        context = context.union(geometry.buffer(buffer_m))
    tracks = data[data["railway"].eq("rail")].copy()
    tracks = tracks.loc[tracks.geometry.intersects(context)].copy()
    tracks.geometry = tracks.geometry.intersection(context)
    return tracks.loc[~tracks.geometry.is_empty]


def add_diagnostic_panel(network_map, records, title):
    status_counts = Counter(record["status"] for record in records)
    chosen = [
        f"{record['platform_label']} {record['vertex_label']}"
        for record in records
        if record["chosen"]
    ]
    counts_text = ", ".join(
        f"{status}: {status_counts[status]}"
        for status in STATUS_COLORS
        if status_counts[status]
    )
    requested_by_platform = {}
    for record in records:
        key = (record["platform_index"], record["platform_label"])
        requested_by_platform[key] = record["requested_count"]
    requested_text = ", ".join(
        f"{label}: {count} ends requested"
        for (_index, label), count in requested_by_platform.items()
    )
    legend = " ".join(
        f'<span style="color:{color};font-weight:bold">{html.escape(status)}</span>'
        for status, color in STATUS_COLORS.items()
    )

    rows = []
    for record in records:
        color = STATUS_COLORS[record["status"]]
        angle_text = f"{record['angle']:.1f} deg"
        gap_text = f"{record['track_gap']:.2f} m"
        width_text = (
            "-"
            if record["long_width"] is None
            else str(bool(record["long_width"]))
        )
        rows.append(
            "<tr>"
            f"<td>{html.escape(record['platform_label'])}</td>"
            f"<td>{html.escape(record['vertex_label'])}</td>"
            f"<td>{angle_text}</td>"
            f"<td>{gap_text}</td>"
            f'<td style="color:{color};font-weight:bold">'
            f"{html.escape(record['status'])}</td>"
            f"<td>{width_text}</td>"
            f"<td>{html.escape(record['decision'])}</td>"
            "</tr>"
        )
    panel = f"""
    <div id="corner-diagnostic-panel">
      <h3>{html.escape(title)}</h3>
      <div>{len(records)} exterior vertices; {html.escape(requested_text)}.</div>
      <div><b>Chosen:</b> {html.escape(', '.join(chosen) or 'none')}</div>
      <div><b>Status counts:</b> {html.escape(counts_text or 'none')}</div>
      <div style="margin:5px 0"><b>Legend:</b> {legend}</div>
      <table>
        <thead><tr>
          <th>Platform</th><th>Vertex</th><th>Angle</th><th>Rail gap</th>
          <th>Status</th><th>Long width</th><th>Decision</th>
        </tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    <style>
      #corner-diagnostic-panel {{
        position: fixed; top: 10px; left: 70px; z-index: 9999;
        width: 700px; max-width: calc(100vw - 100px);
        max-height: calc(100vh - 38px); overflow: auto;
        padding: 10px 12px; box-sizing: border-box;
        background: rgba(255,255,255,0.94);
        border: 1px solid #888; border-radius: 4px;
        box-shadow: 0 1px 5px rgba(0,0,0,0.4);
        font: 13px Arial, sans-serif; color: #222;
      }}
      #corner-diagnostic-panel h3 {{ margin: 0 0 7px; font-size: 19px; }}
      #corner-diagnostic-panel table {{
        width: 100%; border-collapse: collapse; table-layout: fixed;
        margin-top: 6px;
      }}
      #corner-diagnostic-panel th {{
        position: sticky; top: 0; background: #f3f3f3; text-align: left;
      }}
      #corner-diagnostic-panel th, #corner-diagnostic-panel td {{
        padding: 3px 4px; vertical-align: top; border-bottom: 1px solid #ddd;
      }}
      #corner-diagnostic-panel td:nth-child(2),
      #corner-diagnostic-panel td:nth-child(3),
      #corner-diagnostic-panel td:nth-child(4),
      #corner-diagnostic-panel td:nth-child(6) {{ white-space: nowrap; }}
      #corner-diagnostic-panel td:last-child {{ overflow-wrap: anywhere; }}
    </style>
    """
    network_map.get_root().html.add_child(Element(panel))


def write_diagnostic_map(
    data,
    platform_indexes,
    station_names,
    records,
    output_path,
    context_buffer_m,
):
    platforms = data.loc[platform_indexes].copy()
    platform_records = []
    for index, platform in platforms.iterrows():
        platform_records.append({
            "geometry": platform.geometry,
            "platform": platform_label(platform, index),
            "source_index": int(index),
            "station": station_names.get(index, ""),
        })
    platform_map_data = gpd.GeoDataFrame(
        platform_records, geometry="geometry", crs=PROJECTED_CRS
    ).to_crs("EPSG:4326")

    tracks = nearby_track_data(data, platform_indexes, context_buffer_m)
    if tracks.empty:
        raise ValueError(
            "No rail tracks intersect the requested platforms' map context."
        )
    track_records = [
        {
            "geometry": row.geometry,
            "source_index": int(index),
            "ref": str(row.get("ref") or ""),
            "track_ref": str(row.get("railway:track_ref") or ""),
        }
        for index, row in tracks.iterrows()
    ]
    track_map_data = gpd.GeoDataFrame(
        track_records, geometry="geometry", crs=PROJECTED_CRS
    ).to_crs("EPSG:4326")

    bounds = platform_map_data.geometry.total_bounds
    network_map = folium.Map(
        location=[
            (bounds[1] + bounds[3]) / 2,
            (bounds[0] + bounds[2]) / 2,
        ],
        zoom_start=17,
        tiles="OpenStreetMap",
    )
    folium.GeoJson(
        track_map_data.to_json(),
        name="Nearby rail tracks",
        style_function=lambda _feature: {
            "color": "#666666",
            "weight": 2,
            "opacity": 0.75,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["source_index", "ref", "track_ref"],
            aliases=["Source feature", "Track ref", "Track number"],
        ),
    ).add_to(network_map)
    folium.GeoJson(
        platform_map_data.to_json(),
        name="Selected platforms",
        style_function=lambda _feature: {
            "color": "#2864a5",
            "weight": 2,
            "fillColor": "#4c9be8",
            "fillOpacity": 0.15,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["platform", "station", "source_index"],
            aliases=["Platform", "Station", "Source feature"],
        ),
    ).add_to(network_map)

    for record in records:
        vertex = record["point"]
        snap = record["snapped_point"]
        vertex_wgs = gpd.GeoSeries(
            [vertex], crs=PROJECTED_CRS
        ).to_crs("EPSG:4326").iloc[0]
        snap_wgs = gpd.GeoSeries(
            [snap], crs=PROJECTED_CRS
        ).to_crs("EPSG:4326").iloc[0]
        color = STATUS_COLORS[record["status"]]
        tooltip = (
            f"{record['platform_label']} {record['vertex_label']}: "
            f"{record['status']}; {record['angle']:.1f} deg; "
            f"rail gap {record['track_gap']:.2f} m; "
            f"{record['decision']}"
        )
        folium.PolyLine(
            [(vertex_wgs.y, vertex_wgs.x), (snap_wgs.y, snap_wgs.x)],
            color=color,
            weight=1,
            opacity=0.8,
            dash_array="4, 5",
            tooltip=tooltip,
        ).add_to(network_map)
        folium.CircleMarker(
            [vertex_wgs.y, vertex_wgs.x],
            radius=5 if record["chosen"] else 4,
            color=color,
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.95,
            tooltip=tooltip,
        ).add_to(network_map)
        label = folium.DivIcon(
            html=(
                '<div style="color:#111;font:bold 10px Arial;'
                'white-space:nowrap;text-shadow:1px 1px #fff">'
                f"{html.escape(record['vertex_label'])}</div>"
            ),
            icon_size=(55, 14),
            icon_anchor=(-4, 5),
        )
        folium.Marker(
            [vertex_wgs.y, vertex_wgs.x],
            icon=label,
            tooltip=tooltip,
        ).add_to(network_map)

    folium.LayerControl().add_to(network_map)
    bounds = [
        min(
            track_map_data.geometry.total_bounds[0],
            platform_map_data.geometry.total_bounds[0],
        ),
        min(
            track_map_data.geometry.total_bounds[1],
            platform_map_data.geometry.total_bounds[1],
        ),
        max(
            track_map_data.geometry.total_bounds[2],
            platform_map_data.geometry.total_bounds[2],
        ),
        max(
            track_map_data.geometry.total_bounds[3],
            platform_map_data.geometry.total_bounds[3],
        ),
    ]
    network_map.fit_bounds(
        [
            [bounds[1], bounds[0]],
            [bounds[3], bounds[2]],
        ],
        padding=(25, 25),
    )
    title = " / ".join(
        dict.fromkeys(
            f"{record['station']} - platform {record['platform_label']}"
            if record["station"]
            else f"Platform {record['platform_label']}"
            for record in records
        )
    )
    add_diagnostic_panel(network_map, records, title)
    network_map.save(str(output_path))


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Create a detailed map of platform exterior vertices, their "
            "nearest rail, and production corner-selection decisions."
        )
    )
    parser.add_argument(
        "--network",
        required=True,
        help="Rail network GeoJSON or other GeoPandas-readable vector file.",
    )
    parser.add_argument(
        "--platform-index",
        type=int,
        action="append",
        default=[],
        help="Platform row/source index; may be supplied more than once.",
    )
    parser.add_argument(
        "--platform-id",
        action="append",
        default=[],
        help="Platform @id or id property; may be supplied more than once.",
    )
    parser.add_argument(
        "--output",
        default=SPECIFIC_MAPS_DIR / "platform_corner_diagnostic.html",
        help=(
            "Output HTML path "
            "(default: maps/specific/platform_corner_diagnostic.html)."
        ),
    )
    parser.add_argument(
        "--context-buffer-m",
        type=float,
        default=40.0,
        help="Map track context around selected platforms in metres.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.context_buffer_m < 0:
        raise ValueError("--context-buffer-m must be non-negative.")
    data = gpd.read_file(args.network)
    if data.crs is None:
        raise ValueError(
            f"The input network {args.network!r} has no CRS metadata."
        )
    data = data.to_crs(PROJECTED_CRS)
    platform_indexes = resolve_platform_indexes(
        data, args.platform_index, args.platform_id
    )

    train_station_mask = (
        data["train"].map(
            lambda value: str(value).strip().casefold() == "yes"
        )
        if "train" in data.columns
        else False
    )
    association_mask = data["railway"].eq("station") & train_station_mask
    association_data = data.loc[
        association_mask | data.index.isin(platform_indexes)
    ]
    _, station_names = station_platform_names(association_data)

    track_tree, track_geometries = platform_track_geometry_index(data)
    if track_tree is None or not track_geometries:
        raise ValueError("The input network contains no railway tracks.")
    (
        competitor_tree,
        competitor_vertices,
        competitor_priorities,
        competitor_records,
    ) = build_competitor_index(data)

    records = []
    for platform_index in platform_indexes:
        records.extend(analyze_platform(
            data,
            platform_index,
            station_names.get(platform_index),
            track_tree,
            track_geometries,
            competitor_tree,
            competitor_vertices,
            competitor_priorities,
            competitor_records,
        ))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_diagnostic_map(
        data,
        platform_indexes,
        station_names,
        records,
        output_path,
        args.context_buffer_m,
    )
    print(f"Wrote {len(records)} vertex records to {output_path.resolve()}")


if __name__ == "__main__":
    main()
