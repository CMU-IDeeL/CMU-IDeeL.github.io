"""Backwards-compatible entrypoint for CI and staff workflows.

Delegates to `S27/build/cli.py` so invoking either
`python pages/tables_data/generate_table.py` (inside S27/) or
`python S27/pages/tables_data/generate_table.py` (from repo root)
rebuilds both standalone table fragments and the full static S27 pages.
"""

from pathlib import Path
import sys

S27_ROOT = Path(__file__).resolve().parents[2]
if str(S27_ROOT) not in sys.path:
    sys.path.insert(0, str(S27_ROOT))

from build.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
