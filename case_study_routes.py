import re
from pathlib import Path


TRAIN_COUNT_SELECTIONS = ("none", "odd", "all")

# Routine runs calculate only the maximum Maglev/freight fleet with the
# standard Arnhem layout. Uncomment entries below to enable other scenarios.
ACTIVE_CASE_STUDY_SCENARIOS = (
    ("all", "all", False),
    # ("none", "all", False),
    # ("odd", "all", False),
    # ("all", "none", False),
    # ("all", "odd", False),
    # ("none", "none", False),
    # ("none", "odd", False),
    # ("odd", "none", False),
    # ("odd", "odd", False),
    # ("all", "all", True),
    # ("none", "all", True),
    # ("odd", "all", True),
    # ("all", "none", True),
    # ("all", "odd", True),
    # ("none", "none", True),
    # ("none", "odd", True),
    # ("odd", "none", True),
    # ("odd", "odd", True),
)


def case_study_route_graph_path(
    base_route_graph_file,
    maglev_selection,
    freight_selection,
    time_window_suffix,
    alternate_arnhem=False,
):
    if maglev_selection not in TRAIN_COUNT_SELECTIONS:
        raise ValueError(f"Unknown Maglev selection {maglev_selection!r}")
    if freight_selection not in TRAIN_COUNT_SELECTIONS:
        raise ValueError(f"Unknown freight selection {freight_selection!r}")
    if not time_window_suffix:
        raise ValueError("A time-window suffix is required")

    base_route_graph_file = Path(base_route_graph_file)
    suffix_parts = [
        f"maglev_{maglev_selection}",
        f"freight_{freight_selection}",
        str(time_window_suffix),
    ]
    if alternate_arnhem:
        suffix_parts.append("arnhem_alternate")
    return base_route_graph_file.with_name(
        f"{base_route_graph_file.stem}_{'_'.join(suffix_parts)}"
        f"{base_route_graph_file.suffix}"
    )


def filter_route_graphs_by_train_count(
    route_graphs,
    maglev_selection,
    freight_selection,
):
    if maglev_selection not in TRAIN_COUNT_SELECTIONS:
        raise ValueError(f"Unknown Maglev selection {maglev_selection!r}")
    if freight_selection not in TRAIN_COUNT_SELECTIONS:
        raise ValueError(f"Unknown freight selection {freight_selection!r}")

    selected_route_graphs = {}
    for route_id, route_graph in route_graphs.items():
        source_id = route_graph.graph.get(
            "source_train_id",
            route_graph.graph.get("train_id", route_id),
        )
        identifier = str(source_id).strip()
        match = re.fullmatch(r"([MF])(\d+)(?:__\d+)?", identifier, re.I)
        if match is None:
            if identifier[:1].casefold() not in {"m", "f"}:
                selected_route_graphs[route_id] = route_graph
                continue
            raise ValueError(
                f"Cannot determine the number for Maglev/freight route "
                f"{identifier!r}"
            )

        category = "maglev" if match.group(1).casefold() == "m" else "freight"
        selection = (
            maglev_selection if category == "maglev" else freight_selection
        )
        if selection == "none":
            continue
        if selection == "odd" and int(match.group(2)) % 2 == 0:
            continue
        selected_route_graphs[route_id] = route_graph

    return selected_route_graphs
