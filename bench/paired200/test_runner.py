"""Structural and integrity tests for bench/paired200/."""

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


class Paired200IntegrityTest(unittest.TestCase):
    def test_manifest_and_folders(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())
        self.assertEqual(len(manifest), 200)
        names = [e["name"] for e in manifest]
        self.assertEqual(len(set(names)), 200)

        for entry in manifest:
            name = entry["name"]
            folder = ROOT / name
            self.assertTrue(folder.is_dir(), f"Missing folder {name}")
            self.assertTrue((folder / "main.rs").is_file(), f"Missing main.rs in {name}")
            self.assertTrue((folder / "package.blood").is_file(), f"Missing package.blood in {name}")
            self.assertTrue(
                (folder / "src" / f"{name}.blood").is_file(),
                f"Missing src/{name}.blood in {name}",
            )
            self.assertTrue((folder / "README.md").is_file(), f"Missing README.md in {name}")
            self.assertIn(f"case_{name}", (folder / "main.rs").read_text())
            self.assertIn(f"case_{name}", (folder / "src" / f"{name}.blood").read_text())

    def test_no_csv_files(self):
        csvs = list(ROOT.rglob("*.csv"))
        self.assertEqual(csvs, [], f"Unexpected CSV files found: {csvs}")

    def test_readme_table_and_links(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())
        readme = (ROOT / "README.md").read_text()
        self.assertIn("| Name | Rust time | Blood time | Whizzler time |", readme)
        self.assertNotIn("overfitting", readme.lower())
        self.assertNotIn("validation", readme.lower())
        self.assertNotIn("tuning", readme.lower())
        for entry in manifest:
            self.assertIn(f"]({entry['name']}/)", readme)


if __name__ == "__main__":
    unittest.main()
