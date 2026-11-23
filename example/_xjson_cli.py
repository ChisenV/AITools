"""Command-line defaults shared by the x-json examples."""

import argparse
import sys
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
# Allow direct execution from a checkout before an editable install.
sys.path.insert(0, str(EXAMPLE_DIR.parent))

from AITools.comp import convert


def conversion_parser(
    description: str, output_name: str, output_flag: str = "--output-dir",
    default_task: str = "detect",
) -> argparse.ArgumentParser:
    """Build an argument parser with paths relative to the example directory."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input-dir", type=Path, default=EXAMPLE_DIR / "data-json",
        help="x-json directory (default: example/data-json)",
    )
    parser.add_argument(
        output_flag, type=Path, default=EXAMPLE_DIR / output_name,
        help=f"output path (default: example/{output_name})",
    )
    parser.add_argument(
        "--task", type=convert._xjson_task, choices=("detect", "class", "segment", "obb"),
        default=default_task, help=f"annotation task (aliases: det, cls, seg; default: {default_task})",
    )
    return parser
