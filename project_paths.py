"""Shared locations for thesis pipeline inputs, outputs, and artifacts."""

import shutil
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent

INPUTS_DIR = ROOT_DIR / "inputs"
INPUT_NETWORK_DIR = INPUTS_DIR / "network"
INPUT_ROLLING_STOCK_DIR = INPUTS_DIR / "rolling_stock"
INPUT_ROUTING_DIR = INPUTS_DIR / "routing"
INPUT_SCHEDULES_DIR = INPUTS_DIR / "schedules"
INPUT_STATIONS_DIR = INPUTS_DIR / "stations"

OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUT_NETWORK_SPLIT_DIR = OUTPUTS_DIR / "network_split"
OUTPUT_NETWORK_REASSEMBLY_DIR = OUTPUTS_DIR / "network_reassembly"
OUTPUT_NETWORK_PREPROCESSING_DIR = OUTPUTS_DIR / "network_preprocessing"
OUTPUT_ROUTE_CONSTRUCTION_DIR = OUTPUTS_DIR / "route_construction"
OUTPUT_ROUTE_DIAGNOSTICS_DIR = OUTPUTS_DIR / "route_diagnostics"
OUTPUT_ROUTE_ASSIGNMENT_DIR = OUTPUTS_DIR / "route_assignment"
OUTPUT_SCHEDULE_EXPORT_DIR = OUTPUTS_DIR / "schedule_export"
OUTPUT_SCHEDULE_IMPORT_DIR = OUTPUTS_DIR / "schedule_import"
OUTPUT_RUNNING_TIME_DIR = OUTPUTS_DIR / "running_time"
OUTPUT_OPTIMIZATION_DIR = OUTPUTS_DIR / "optimization"

INTERNAL_DIR = ROOT_DIR / "internal"
INTERNAL_NETWORK_DIR = INTERNAL_DIR / "network"
INTERNAL_NETWORK_SPLIT_DIR = INTERNAL_DIR / "network_split"
INTERNAL_ROUTES_DIR = INTERNAL_DIR / "routes"
INTERNAL_SCHEDULES_DIR = INTERNAL_DIR / "schedules"
INTERNAL_RUNNING_TIME_DIR = INTERNAL_DIR / "running_time"
INTERNAL_OPTIMIZATION_DIR = INTERNAL_DIR / "optimization"

MAPS_DIR = ROOT_DIR / "maps"
SPECIFIC_MAPS_DIR = MAPS_DIR / "specific"
IMAGES_DIR = ROOT_DIR / "images"
STALE_FILES_DIR = ROOT_DIR / "Stale files"


def ensure_parent_directory(path: str | Path) -> Path:
    """Create the containing folder for an output path and return the path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def cleanup_stale_output_files(output_patterns, keep_paths=()) -> None:
    """Remove files matching stage-owned patterns except current-run targets."""
    keep = {Path(path).resolve() for path in keep_paths if path is not None}
    for output_directory, pattern in output_patterns:
        output_directory = Path(output_directory)
        if not output_directory.exists():
            continue
        for output_path in output_directory.glob(pattern):
            if (
                (output_path.is_file() or output_path.is_symlink())
                and output_path.resolve() not in keep
            ):
                output_path.unlink()


def clear_generated_output_directory(output_directory) -> None:
    """Clear contents of a directory dedicated to generated outputs."""
    output_directory = Path(output_directory)
    if output_directory.is_symlink():
        output_directory.unlink()
    output_directory.mkdir(parents=True, exist_ok=True)
    for output_path in output_directory.iterdir():
        if output_path.is_symlink() or output_path.is_file():
            output_path.unlink()
        elif output_path.is_dir():
            shutil.rmtree(output_path)
