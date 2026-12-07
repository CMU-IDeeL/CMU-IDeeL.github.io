"""Unit and integration tests for S27 loaders, validators, and rendering."""

from pathlib import Path
import tempfile
import unittest

from build.config import DATA_DIR, PAGE_SPECS, REPO_ROOT, S27_ROOT, TABLE_SPECS
from build.loaders import load_all_table_data
from build.renderer import build_all, create_jinja_env
from build.validators import (
    validate_all_data,
    validate_html_links,
    validate_lectures_data,
    validate_target_blank_rel,
)


class TestS27Build(unittest.TestCase):
    def test_real_yaml_datasets_load_and_validate(self) -> None:
        datasets = load_all_table_data(DATA_DIR, TABLE_SPECS)
        self.assertIn("lectures", datasets)
        self.assertIn("recitations", datasets)
        self.assertIn("assignments", datasets)
        errors = validate_all_data(datasets)
        self.assertEqual(errors, [])

    def test_invalid_lectures_schema_is_rejected(self) -> None:
        errors = validate_lectures_data({"lectures": [{"topics": "not-a-list"}]})
        self.assertTrue(any("missing 'number'" in err for err in errors))
        self.assertTrue(any("topics: expected list" in err for err in errors))

    def test_target_blank_without_noopener_raises(self) -> None:
        with self.assertRaises(ValueError):
            validate_target_blank_rel('<a href="https://example.com" target="_blank">Bad</a>', "test")

    def test_target_blank_with_noopener_noreferrer_passes(self) -> None:
        validate_target_blank_rel(
            '<a href="https://example.com" target="_blank" rel="noopener noreferrer">Good</a>',
            "test",
        )

    def test_clean_url_prevents_double_escaping(self) -> None:
        env = create_jinja_env()
        template = env.get_template("tables/lectures_table.html")
        rendered = template.render(
            data={
                "lectures": [
                    {
                        "number": 7,
                        "date": "",
                        "topics": ["Optimization"],
                        "slides_videos": [{"text": "Slides", "url": "https://example.com/slides.pdf"}],
                        "additional_materials": [
                            {
                                "text": "Nesterov",
                                "url": "http://www.mathnet.ru/php/archive.phtml?wshow=paper&amp;jrnid=dan",
                            }
                        ],
                    }
                ]
            }
        )
        self.assertIn("wshow=paper&amp;jrnid=dan", rendered)
        self.assertNotIn("&amp;amp;", rendered)

    def test_recitations_rowspan_persists_across_loop_iterations(self) -> None:
        env = create_jinja_env()
        template = env.get_template("tables/recitations_table.html")
        rendered = template.render(
            data={
                "recitations_0": [],
                "recitations": [
                    {
                        "title": "Lab 1a",
                        "date": "Friday<br>Jan 22",
                        "date_rowspan": 2,
                        "topics": ["Intro"],
                        "materials": [],
                        "videos": [],
                        "authors": "TA A",
                    },
                    {
                        "title": "Lab 1b",
                        "topics": ["Follow-up"],
                        "materials": [],
                        "videos": [],
                        "authors": "TA B",
                    },
                ],
            }
        )
        self.assertEqual(rendered.count("Friday<br>Jan 22"), 1)
        self.assertIn('rowspan="2"', rendered)

    def test_full_build_into_temp_dir_and_validate_links(self) -> None:
        datasets = load_all_table_data(DATA_DIR, TABLE_SPECS)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # Symlink/copy isn't needed for link check if we validate against S27_ROOT paths;
            # verify rendered pages write cleanly and contain zero legacy runtime bloat.
            rendered = build_all(datasets, output_root=tmp_root)
            self.assertEqual(len(rendered), len(PAGE_SPECS))

            home_html = (tmp_root / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("jquery", home_html.lower())
            self.assertNotIn("bootstrap", home_html.lower())
            self.assertNotIn("vue@", home_html.lower())
            self.assertNotIn("fontawesome", home_html.lower())
            self.assertIn("https://calendar.google.com/calendar/embed", home_html)

            # Validate links as if placed at their real S27 output paths.
            for page_spec, (_, html_text) in zip(PAGE_SPECS, rendered, strict=True):
                real_target = S27_ROOT / page_spec.output_relpath
                report = validate_html_links(
                    html_text=html_text,
                    html_path=real_target,
                    s27_root=S27_ROOT,
                    repo_root=REPO_ROOT,
                    strict_docs=False,
                )
                self.assertEqual(report.errors, [], f"Link errors in {page_spec.output_relpath}: {report.errors}")


if __name__ == "__main__":
    unittest.main()
