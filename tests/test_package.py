from __future__ import annotations

import re
import unittest
from importlib import metadata
from pathlib import Path

import quantrisk
from tests.cli_harness import run_cli

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


class VersionTests(unittest.TestCase):
    def test_the_package_states_the_version_of_the_code(self) -> None:
        self.assertEqual(metadata.version("quant-risk-engine"), quantrisk.__version__)

    def test_the_last_release_in_the_changelog_is_the_version_of_the_code(self) -> None:
        text = CHANGELOG.read_text(encoding="utf-8")
        releases = re.findall(r"^## \[(\d[^\]]*)\] - \d{4}-\d{2}-\d{2}$", text, re.MULTILINE)
        self.assertEqual(releases[:1], [quantrisk.__version__])

    def test_the_command_says_the_version_of_the_code(self) -> None:
        self.assertEqual(run_cli(["--version"]), (0, f"quantrisk {quantrisk.__version__}\n"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
