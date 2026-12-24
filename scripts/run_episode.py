"""Plan a benchmark route offline or run one episode in Isaac Sim 5.1."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from workstation_assistant.episode_runner import LAYOUTS, run_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str.upper, choices=LAYOUTS, required=True)
    parser.add_argument(
        "--scene",
        required=True,
        help="L01, L02, L03 or the corresponding camera USDA file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check recorded decisions and grid routes without Isaac Sim",
    )
    parser.add_argument("--output", type=Path, help="New directory for a live run")
    args = parser.parse_args()
    try:
        result = run_episode(**vars(args))
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if args.dry_run or result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
