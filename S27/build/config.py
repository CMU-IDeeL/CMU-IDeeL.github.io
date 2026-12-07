"""Path and build configuration for the S27 static site generator."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TableSpec:
    """Mapping from a YAML data file to standalone and inline table templates."""

    name: str
    yaml_filename: str
    template_name: str
    standalone_output: str


@dataclass(frozen=True)
class PageSpec:
    """Mapping from a page template to its generated HTML destination."""

    name: str
    template_name: str
    output_relpath: str
    root_prefix: str
    active_nav: str


S27_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = S27_ROOT.parent
TEMPLATES_DIR = S27_ROOT / "templates"
DATA_DIR = S27_ROOT / "pages" / "tables_data"
PAGES_DIR = S27_ROOT / "pages"

TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec(
        name="recitations",
        yaml_filename="recitations.yaml",
        template_name="tables/recitations_table.html",
        standalone_output="pages/tables/recitations.html",
    ),
    TableSpec(
        name="lectures",
        yaml_filename="lectures.yaml",
        template_name="tables/lectures_table.html",
        standalone_output="pages/tables/lectures_table.html",
    ),
    TableSpec(
        name="assignments",
        yaml_filename="assignments.yaml",
        template_name="tables/assignments_table.html",
        standalone_output="pages/tables/assignments_table.html",
    ),
)

PAGE_SPECS: tuple[PageSpec, ...] = (
    PageSpec(
        name="home",
        template_name="pages/home.html",
        output_relpath="index.html",
        root_prefix=".",
        active_nav="#title",
    ),
    PageSpec(
        name="etiquette",
        template_name="pages/etiquette.html",
        output_relpath="pages/etiquette.html",
        root_prefix="..",
        active_nav="",
    ),
    PageSpec(
        name="resources",
        template_name="pages/resources.html",
        output_relpath="pages/resources.html",
        root_prefix="..",
        active_nav="",
    ),
)

NAV_ITEMS: tuple[dict[str, str], ...] = (
    {"label": "About", "target": "#title"},
    {"label": "Events", "target": "#events"},
    {"label": "OH", "target": "#oh"},
    {"label": "Syllabus", "target": "#syllabus"},
    {"label": "Lectures", "target": "#lectures"},
    {"label": "Recitations & Bootcamps", "target": "#recitations"},
    {"label": "Assignments", "target": "#homework"},
    {"label": "Projects Page", "href": "../shared/project.html"},
)

SEMESTER_LINKS: tuple[dict[str, str | bool], ...] = (
    {"label": "S27", "current": True},
    {"label": "F26", "href": "../F26/index.html", "current": False},
    {"label": "S26", "href": "../S26/index.html", "current": False},
)
