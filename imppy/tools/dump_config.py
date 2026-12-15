#!/usr/bin/env python3
"""Dump resolved Config as JSON without running the driver or meshing.

The output is the resolved configuration: authored JSON, environment
overrides and derived values, computed by the configuration code the driver
uses. It uses internal normalized names, not the public input layout.
"""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imppy.config import build_config, resolved_config_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", help="standard case JSON; omit both input paths to inspect defaults"
    )
    parser.add_argument("--advanced-config", help="advanced case JSON; required with --config")
    args = parser.parse_args()
    if bool(args.config) != bool(args.advanced_config):
        parser.error("provide both --config and --advanced-config, or neither to inspect defaults")
    try:
        with redirect_stdout(sys.stderr):
            data = resolved_config_dict(
                build_config(args.config, advanced_json=args.advanced_config)
            )
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"configuration rejected: {error}\n")


if __name__ == "__main__":
    main()
