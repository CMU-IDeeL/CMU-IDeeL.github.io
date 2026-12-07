"""HTML security and local link/anchor validators for generated S27 pages."""

from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote


TARGET_BLANK_RE = re.compile(r"<a\b[^>]*>", re.IGNORECASE)
HAS_TARGET_BLANK_RE = re.compile(r'\btarget\s*=\s*["\']_blank["\']', re.IGNORECASE)
HAS_SAFE_REL_RE = re.compile(
    r'\brel\s*=\s*["\'][^"\']*\bnoopener\b[^"\']*\bnoreferrer\b[^"\']*["\']',
    re.IGNORECASE,
)


@dataclass
class ValidationReport:
    """Aggregated errors and non-fatal template warnings."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


class _LinkAndAnchorParser(HTMLParser):
    """Collect element IDs and local href/src references from an HTML document."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        element_id = attr_map.get("id")
        if element_id:
            self.ids.add(element_id)

        if tag in {"a", "link"} and attr_map.get("href"):
            self.links.append((tag, attr_map["href"] or ""))
        if tag in {"script", "img", "iframe"} and attr_map.get("src"):
            self.links.append((tag, attr_map["src"] or ""))


def validate_target_blank_rel(html_text: str, label: str) -> None:
    """Ensure every target=_blank anchor includes rel='noopener noreferrer'."""
    for link in TARGET_BLANK_RE.findall(html_text):
        if HAS_TARGET_BLANK_RE.search(link) and not HAS_SAFE_REL_RE.search(link):
            raise ValueError(f'{label} contains a target="_blank" link without rel="noopener noreferrer": {link}')


def validate_html_links(
    html_text: str,
    html_path: Path,
    s27_root: Path,
    repo_root: Path,
    strict_docs: bool = False,
) -> ValidationReport:
    """Check local file targets and intra-page #anchors in a rendered HTML file."""
    report = ValidationReport()
    parser = _LinkAndAnchorParser()
    parser.feed(html_text)

    for tag, raw_target in parser.links:
        target = raw_target.strip()
        if not target or target == "#" or target.startswith(("http://", "https://", "mailto:", "tel:")):
            continue

        if target.startswith("#"):
            anchor = target[1:]
            if anchor not in parser.ids:
                report.errors.append(f"{html_path.relative_to(repo_root)}: missing anchor #{anchor} referenced by <{tag}>")
            continue

        path_part, _, _fragment = target.partition("#")
        path_part = path_part.split("?", 1)[0]
        if not path_part:
            continue

        resolved = (html_path.parent / unquote(path_part)).resolve()
        if not resolved.exists():
            is_template_doc = resolved.is_relative_to((s27_root / "documents").resolve())
            msg = f"{html_path.relative_to(repo_root)}: missing target '{target}' (resolved: {resolved})"
            if is_template_doc and not strict_docs:
                report.warnings.append(msg)
            else:
                report.errors.append(msg)

    return report
