"""Jinja2 rendering engine for S27 table fragments and full static pages."""

import html
from pathlib import Path
from typing import Any
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import NAV_ITEMS, PAGE_SPECS, S27_ROOT, SEMESTER_LINKS, TABLE_SPECS, TEMPLATES_DIR, PageSpec, TableSpec
from .validators import validate_target_blank_rel


def _clean_url(value: Any) -> str:
    """Decode pre-escaped HTML entities in YAML URLs before Jinja autoescaping."""
    if not value:
        return ""
    return html.unescape(str(value))


def create_jinja_env(templates_dir: Path = TEMPLATES_DIR) -> Environment:
    """Create a configured Jinja2 environment with autoescaping enabled."""
    env = Environment(
        loader=FileSystemLoader(templates_dir),
        autoescape=select_autoescape(enabled_extensions=("html", "xml"), default_for_string=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["clean_url"] = _clean_url
    return env


def render_standalone_table(
    env: Environment,
    spec: TableSpec,
    data: dict[str, Any],
    output_root: Path = S27_ROOT,
) -> Path:
    """Render a standalone backward-compatible HTML fragment under pages/tables/."""
    table_html = env.get_template(spec.template_name).render(data=data)
    wrapped_html = env.get_template("layouts/table_standalone.html").render(
        title=spec.name.title(),
        table_html=table_html,
    )
    validate_target_blank_rel(wrapped_html, spec.standalone_output)

    output_path = output_root / spec.standalone_output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(wrapped_html, encoding="utf-8")
    return output_path


def render_page(
    env: Environment,
    spec: PageSpec,
    datasets: dict[str, dict[str, Any]],
    output_root: Path = S27_ROOT,
) -> tuple[Path, str]:
    """Render a full static HTML page from its Jinja2 template."""
    rendered = env.get_template(spec.template_name).render(
        root_prefix=spec.root_prefix,
        active_nav=spec.active_nav,
        nav_items=NAV_ITEMS,
        semester_links=SEMESTER_LINKS,
        lectures_data=datasets.get("lectures", {}),
        recitations_data=datasets.get("recitations", {}),
        assignments_data=datasets.get("assignments", {}),
    )
    validate_target_blank_rel(rendered, spec.output_relpath)

    output_path = output_root / spec.output_relpath
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    return output_path, rendered


def build_all(
    datasets: dict[str, dict[str, Any]],
    tables_only: bool = False,
    output_root: Path = S27_ROOT,
) -> list[tuple[Path, str]]:
    """Build standalone table fragments and (unless tables_only) all full static pages."""
    env = create_jinja_env()
    rendered_pages: list[tuple[Path, str]] = []

    for spec in TABLE_SPECS:
        table_path = render_standalone_table(env, spec, datasets[spec.name], output_root=output_root)
        print(f"Generated table fragment: {table_path.relative_to(output_root)}")

    if not tables_only:
        for page_spec in PAGE_SPECS:
            page_path, html_text = render_page(env, page_spec, datasets, output_root=output_root)
            rendered_pages.append((page_path, html_text))
            print(f"Generated static page: {page_path.relative_to(output_root)}")

    return rendered_pages
