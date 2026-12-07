"""CLI entrypoint for building and validating the S27 static site."""

import argparse
import sys

from .config import DATA_DIR, REPO_ROOT, S27_ROOT, TABLE_SPECS
from .loaders import load_all_table_data
from .renderer import build_all
from .validators import validate_all_data, validate_html_links


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and validate the S27 static course website.")
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Only regenerate standalone table fragments under pages/tables/.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate YAML schemas without writing HTML outputs.",
    )
    parser.add_argument(
        "--strict-docs",
        action="store_true",
        help="Treat missing template links under S27/documents/ as errors instead of warnings.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = load_all_table_data(DATA_DIR, TABLE_SPECS)

    schema_errors = validate_all_data(datasets)
    if schema_errors:
        for err in schema_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    if args.check_only:
        print("YAML schema validation passed.")
        return 0

    rendered_pages = build_all(datasets, tables_only=args.tables_only)

    link_errors: list[str] = []
    link_warnings: list[str] = []
    for page_path, html_text in rendered_pages:
        report = validate_html_links(
            html_text=html_text,
            html_path=page_path,
            s27_root=S27_ROOT,
            repo_root=REPO_ROOT,
            strict_docs=args.strict_docs,
        )
        link_errors.extend(report.errors)
        link_warnings.extend(report.warnings)

    for warning in link_warnings:
        print(f"[WARN] {warning}")
    if link_errors:
        for err in link_errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    print(
        f"S27 build completed cleanly ({len(rendered_pages)} pages, "
        f"{len(TABLE_SPECS)} tables, {len(link_warnings)} doc placeholder warnings)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
