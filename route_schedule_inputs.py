import re


def parse_full_route_blocks(rows, source="<route CSV>"):
    """Parse repeated event blocks from the full-route schedule format.

    Return ``None`` for other supported timetable formats. Each route maps to
    ordered event dictionaries containing the time window and platform/edge
    value from the input. A stationless pass-through with a numeric edge value
    is represented as a required edge, not as a station event.
    """
    if not rows:
        raise ValueError(f"Route file {source!r} is empty")

    headers = [str(value).strip().casefold() for value in rows[0]]
    time_columns = [
        index
        for index, value in enumerate(headers)
        if value == "earliest time"
    ]
    blocks = []
    for earliest_column in time_columns:
        latest_column = earliest_column + 1
        platform_column = earliest_column + 2
        event_column = earliest_column - 2
        station_column = earliest_column - 1
        if (
            event_column < 0
            or platform_column >= len(headers)
            or headers[latest_column] != "latest time"
            or re.sub(r"\s+", "", headers[platform_column])
            not in {"[platform]/edge", "platform/edge"}
        ):
            continue
        train_id = str(rows[0][station_column]).strip()
        if not train_id:
            raise ValueError(
                f"Missing train ID before time columns in {source!r}"
            )
        blocks.append((
            train_id,
            event_column,
            station_column,
            earliest_column,
            latest_column,
            platform_column,
        ))

    if not blocks:
        return None

    routes = {}
    for (
        train_id,
        event_column,
        station_column,
        earliest_column,
        latest_column,
        platform_column,
    ) in blocks:
        if train_id in routes:
            raise ValueError(
                f"Train ID {train_id!r} appears more than once in "
                f"{source!r}"
            )
        events = []
        for row_number, row in enumerate(rows[1:], start=2):
            values = [
                str(row[index]).strip() if index < len(row) else ""
                for index in (
                    event_column,
                    station_column,
                    earliest_column,
                    latest_column,
                    platform_column,
                )
            ]
            event, station, earliest, latest, platform_or_edge = values
            if not any(values):
                continue
            if not event:
                raise ValueError(
                    f"Incomplete event for train {train_id!r} at row "
                    f"{row_number} in {source!r}"
                )
            event_key = " ".join(event.casefold().replace("-", " ").split())
            if event_key not in {"arrive", "arrival", "depart", "departure", "pass through"}:
                raise ValueError(
                    f"Unknown event {event!r} for train {train_id!r} "
                    f"at row {row_number} in {source!r}"
                )
            stationless_required_edge = (
                event_key == "pass through"
                and not station
                and platform_or_edge.isdecimal()
            )
            if not station and not stationless_required_edge:
                raise ValueError(
                    f"Pass-through for train {train_id!r} at row "
                    f"{row_number} in {source!r} has no station; expected "
                    "a numeric edge ID in the platform/edge column"
                )
            if event_key != "pass through" and (not earliest or not latest):
                raise ValueError(
                    f"Arrival/departure time window is incomplete for train "
                    f"{train_id!r} at row {row_number} in {source!r}"
                )
            events.append({
                "event": event,
                "station": station,
                "earliest_time": earliest or None,
                "latest_time": latest or None,
                "platform_or_edge": platform_or_edge or None,
                "required_edge_id": (
                    platform_or_edge if stationless_required_edge else None
                ),
                "row_number": row_number,
            })
        if not events:
            raise ValueError(
                f"Train {train_id!r} has no events in {source!r}"
            )
        routes[train_id] = events
    return routes
