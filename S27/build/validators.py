"""Schema, security, and local-link validators for S27 data and generated HTML."""

from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Any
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


def _validate_link_items(items: Any, context: str, errors: list[str]) -> None:
    if items is None:
        return
    if not isinstance(items, list):
        errors.append(f"{context}: expected list, got {type(items).__name__}")
        return
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"{context}[{idx}]: expected mapping, got {type(item).__name__}")
            continue
        if "text" not in item or "url" not in item:
            errors.append(f"{context}[{idx}]: missing required 'text' or 'url' key")


def validate_lectures_data(data: dict[str, Any]) -> list[str]:
    """Validate structure of lectures.yaml."""
    errors: list[str] = []
    lectures = data.get("lectures")
    if not isinstance(lectures, list):
        return ["lectures.yaml: top-level 'lectures' must be a list"]

    for idx, lec in enumerate(lectures):
        ctx = f"lectures.yaml:lectures[{idx}]"
        if not isinstance(lec, dict):
            errors.append(f"{ctx}: expected mapping")
            continue
        if "number" not in lec:
            errors.append(f"{ctx}: missing 'number'")
        topics = lec.get("topics")
        if not isinstance(topics, list):
            errors.append(f"{ctx}.topics: expected list")
        else:
            for t_idx, topic in enumerate(topics):
                if isinstance(topic, dict) and "main" not in topic:
                    errors.append(f"{ctx}.topics[{t_idx}]: dict topic missing 'main'")
                elif not isinstance(topic, (str, dict)):
                    errors.append(f"{ctx}.topics[{t_idx}]: invalid topic type {type(topic).__name__}")
        _validate_link_items(lec.get("slides_videos"), f"{ctx}.slides_videos", errors)
        _validate_link_items(lec.get("additional_materials"), f"{ctx}.additional_materials", errors)
        quiz = lec.get("quiz")
        if quiz is not None and not isinstance(quiz, dict):
            errors.append(f"{ctx}.quiz: expected mapping")
    return errors


def validate_recitations_data(data: dict[str, Any]) -> list[str]:
    """Validate structure of recitations.yaml."""
    errors: list[str] = []
    rec0 = data.get("recitations_0")
    if not isinstance(rec0, list):
        errors.append("recitations.yaml: 'recitations_0' must be a list")
    else:
        for idx, day in enumerate(rec0):
            if not isinstance(day, dict) or not isinstance(day.get("groups"), list):
                errors.append(f"recitations.yaml:recitations_0[{idx}] missing 'groups' list")
                continue
            for g_idx, group in enumerate(day["groups"]):
                if not isinstance(group, dict) or not isinstance(group.get("topics"), list):
                    errors.append(f"recitations.yaml:recitations_0[{idx}].groups[{g_idx}] missing 'topics' list")
                    continue
                for t_idx, topic in enumerate(group["topics"]):
                    t_ctx = f"recitations.yaml:recitations_0[{idx}].groups[{g_idx}].topics[{t_idx}]"
                    if not isinstance(topic, dict):
                        errors.append(f"{t_ctx}: expected mapping")
                        continue
                    _validate_link_items(topic.get("materials"), f"{t_ctx}.materials", errors)
                    _validate_link_items(topic.get("videos"), f"{t_ctx}.videos", errors)

    if not isinstance(data.get("recitations", []), list):
        errors.append("recitations.yaml: 'recitations' must be a list")
    return errors


def validate_assignments_data(data: dict[str, Any]) -> list[str]:
    """Validate structure of assignments.yaml."""
    errors: list[str] = []
    groups = data.get("assignment_groups")
    if not isinstance(groups, list):
        return ["assignments.yaml: 'assignment_groups' must be a list"]

    for idx, group in enumerate(groups):
        ctx = f"assignments.yaml:assignment_groups[{idx}]"
        if not isinstance(group, dict) or not isinstance(group.get("assignments"), list):
            errors.append(f"{ctx}: missing 'assignments' list")
            continue
        for a_idx, assignment in enumerate(group["assignments"]):
            a_ctx = f"{ctx}.assignments[{a_idx}]"
            if not isinstance(assignment, dict) or "name" not in assignment:
                errors.append(f"{a_ctx}: missing 'name'")
                continue
            _validate_link_items(assignment.get("materials"), f"{a_ctx}.materials", errors)
    return errors


def validate_all_data(datasets: dict[str, dict[str, Any]]) -> list[str]:
    """Run all YAML schema validators."""
    errors: list[str] = []
    if "lectures" in datasets:
        errors.extend(validate_lectures_data(datasets["lectures"]))
    if "recitations" in datasets:
        errors.extend(validate_recitations_data(datasets["recitations"]))
    if "assignments" in datasets:
        errors.extend(validate_assignments_data(datasets["assignments"]))
    return errors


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
