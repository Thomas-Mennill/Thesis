"""Create a speed-limit diagnostic map from a saved infrastructure graph."""

import argparse
import html
import math
import pickle
import re
from pathlib import Path

import folium
import networkx as nx

from project_paths import (
    INTERNAL_NETWORK_DIR,
    OUTPUT_RUNNING_TIME_DIR,
    ensure_parent_directory,
)


DEFAULT_GRAPH_FILE = INTERNAL_NETWORK_DIR / "case_study_network.gpickle"
DEFAULT_OUTPUT_FILE = (
    OUTPUT_RUNNING_TIME_DIR / "speed_limit_assignment_diagnostic.html"
)


def _speed_limit_kmh(attributes):
    """Return a conventional speed limit from stored value or source tags."""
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
        candidates = value if isinstance(value, (list, tuple, set)) else [value]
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
            if math.isfinite(speed) and speed >= 0:
                speeds.append(speed)
        if speeds:
            return min(speeds)
    return None


def _edge_rows(graph):
    if graph.is_multigraph():
        yield from graph.edges(keys=True, data=True)
    else:
        for first, second, attributes in graph.edges(data=True):
            yield first, second, None, attributes


def _edge_geometry(first, second, attributes):
    geometry = attributes.get("geometry")
    if geometry is None:
        geometry = [first, second]
    elif hasattr(geometry, "coords"):
        geometry = list(geometry.coords)
    else:
        geometry = list(geometry)
    if len(geometry) < 2:
        raise ValueError(
            f"Edge {attributes.get('edge_id')!r} has fewer than two "
            "geometry points"
        )
    return [(float(point[0]), float(point[1])) for point in geometry]


def create_speed_limit_diagnostic_map(graph_file, output_file):
    """Create the map without running any route or running-time calculations."""
    graph_file = Path(graph_file)
    with graph_file.open("rb") as handle:
        graph = pickle.load(handle)
    if not isinstance(graph, (nx.Graph, nx.MultiGraph)):
        raise TypeError(
            f"Expected a NetworkX graph in {graph_file}, got "
            f"{type(graph).__name__}"
        )

    records = []
    coordinates = []
    missing_count = 0
    for first, second, key, attributes in _edge_rows(graph):
        geometry = _edge_geometry(first, second, attributes)
        coordinates.extend(geometry)
        conventional = _speed_limit_kmh(attributes)
        maglev = attributes.get("speed_limit_maglev_kmh")
        try:
            maglev = None if maglev is None else float(maglev)
        except (TypeError, ValueError):
            maglev = None
        missing = conventional is None
        missing_count += int(missing)
        records.append((missing, attributes, geometry, conventional, maglev))

    if not records:
        raise ValueError(f"Infrastructure graph {graph_file} has no edges")

    center = [
        sum(point[1] for point in coordinates) / len(coordinates),
        sum(point[0] for point in coordinates) / len(coordinates),
    ]
    speed_map = folium.Map(
        location=center,
        zoom_start=8,
        control_scale=True,
    )
    for missing, attributes, geometry, conventional, maglev in records:
        edge_id = html.escape(str(attributes.get("edge_id", "unknown")))
        conventional_text = (
            "None" if conventional is None else f"{conventional:g} km/h"
        )
        maglev_text = "None" if maglev is None else f"{maglev:g} km/h"
        tooltip = (
            f"Edge {edge_id} | "
            f"Conventional: {html.escape(conventional_text)} | "
            f"Maglev: {html.escape(maglev_text)}"
        )
        folium.PolyLine(
            locations=[
                [latitude, longitude]
                for longitude, latitude in geometry
            ],
            color="red" if missing else "black",
            weight=3,
            opacity=0.9,
            tooltip=tooltip,
        ).add_to(speed_map)

    legend = f"""
    <div style="position: fixed; bottom: 30px; left: 30px;
                z-index: 9999; background: white; border: 1px solid #777;
                padding: 8px;">
      <span style="color: red;">&#9632;</span>
      No conventional speed limit ({missing_count:,} edges)<br>
      <span style="color: black;">&#9632;</span>
      Conventional speed limit available<br>
      Hover over an edge for conventional and maglev speed limits.
    </div>
    """
    speed_map.get_root().html.add_child(folium.Element(legend))
    speed_map.fit_bounds([
        [min(point[1] for point in coordinates),
         min(point[0] for point in coordinates)],
        [max(point[1] for point in coordinates),
         max(point[0] for point in coordinates)],
    ])
    output_file = ensure_parent_directory(output_file)
    speed_map.save(output_file)
    return len(records), missing_count, output_file


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Map infrastructure edges with missing conventional speed "
            "limits. This reads the saved graph and does not run the "
            "running-time calculator."
        )
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=DEFAULT_GRAPH_FILE,
        help=f"saved infrastructure graph (default: {DEFAULT_GRAPH_FILE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"HTML map output (default: {DEFAULT_OUTPUT_FILE})",
    )
    arguments = parser.parse_args()
    edge_count, missing_count, output_file = create_speed_limit_diagnostic_map(
        arguments.graph,
        arguments.output,
    )
    print(
        f"Mapped {edge_count:,} infrastructure edges; "
        f"{missing_count:,} have no conventional speed limit."
    )
    print(f"Map saved to {output_file}")


if __name__ == "__main__":
    main()
