"""Check notebook packaging without installing packages or using a cloud GPU."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.build_kaggle_notebook import PROJECT_ROOT, build_notebook


class KaggleNotebookTests(unittest.TestCase):
    def test_embedded_worker_matches_the_tested_source_and_cells_are_unexecuted(self):
        notebook = build_notebook()
        cells = notebook["cells"]
        worker_cells = [
            "".join(cell["source"]) for cell in cells
            if cell["cell_type"] == "code"
            and "".join(cell["source"]).startswith("%%writefile ")
        ]
        self.assertEqual(len(worker_cells), 1)
        self.assertEqual(
            worker_cells[0].split("\n", 1)[1],
            (PROJECT_ROOT / "features" / "clip_cache.py").read_text(encoding="utf-8"),
        )
        self.assertEqual(len({cell["id"] for cell in cells}), len(cells))
        for index, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                source = "".join(cell["source"])
                if source.startswith("%%writefile "):
                    source = source.split("\n", 1)[1]
                compile(source, f"kaggle_cell_{index}", "exec")

    def test_default_configuration_is_a_separate_small_preview(self):
        cells = build_notebook()["cells"]
        source = next(
            "".join(cell["source"]) for cell in cells
            if cell["cell_type"] == "code" and 'MODE = "preview"' in "".join(cell["source"])
        )
        namespace = {}
        exec(source, namespace)
        self.assertEqual(namespace["MODE"], "preview")
        self.assertEqual(namespace["PREVIEW_ITEMS"], 500)
        self.assertIsNone(namespace["RESUME_ROOT"])
        self.assertIsNone(namespace["MAX_NEW_CHUNKS"])

    def test_install_cell_preserves_gpu_package_builds_with_valid_constraints(self):
        cells = build_notebook()["cells"]
        source = next(
            "".join(cell["source"]) for cell in cells
            if cell["cell_type"] == "code" and "clip_constraints.txt" in "".join(cell["source"])
        )
        versions = {"torch": "2.15.0+cu126", "torchvision": "0.30.0+cu126", "open_clip_torch": "4.2.1"}
        with tempfile.TemporaryDirectory() as temporary:
            constraints_path = Path(temporary) / "constraints.txt"
            # Redirect the cloud file to a local temporary path. pip remains mocked.
            source = source.replace(
                'Path("/kaggle/working/clip_constraints.txt")', "Path(constraints_path)",
            )
            with patch("importlib.metadata.version", side_effect=versions.__getitem__), patch(
                "subprocess.check_call"
            ) as install, redirect_stdout(io.StringIO()):
                exec(source, {"Path": Path, "constraints_path": constraints_path})
            self.assertEqual(constraints_path.read_text().splitlines(), [
                "torch==2.15.0+cu126", "torchvision==0.30.0+cu126",
            ])
            arguments = install.call_args.args[0]
            self.assertIn("open_clip_torch==4.2.1", arguments)
            self.assertIn(str(constraints_path), arguments)


if __name__ == "__main__":
    unittest.main()
