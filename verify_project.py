"""Run course checks in a clean Python 3.12 environment and retain evidence."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
NOTEBOOK = ROOT / "notebooks/HPV.ipynb"


def extract_cells() -> str:
    """Type-check the report's executable cells together, in execution order."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = [
        f"# Notebook cell {index}\n" + "".join(cell["source"])
        for index, cell in enumerate(cells, 1)
        if cell["cell_type"] == "code"
    ]
    return "\n\n".join(code) + "\n"


def run_check(command: list[str]) -> tuple[bool, str]:
    """Treat missing dependencies, failed checks and skipped tests as incomplete."""
    environment = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    run = subprocess.run(
        [sys.executable, "-m", *command],
        check=False,
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    passed = run.returncode == 0
    if command[0] == "unittest":
        passed = passed and "skipped=" not in run.stdout and "Ran 0 tests" not in run.stdout
    return passed, run.stdout


def check_notebook() -> None:
    """Require saved execution, fresh replication evidence and three embedded figures."""
    import nbformat

    notebook = nbformat.read(str(RESULTS / "HPV_checked.ipynb"), as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not cells or any(cell.execution_count is None or not cell.outputs for cell in cells):
        raise ValueError("Missing notebook outputs")
    outputs = [output for cell in cells for output in cell.outputs]
    if any(output.output_type == "error" for output in outputs):
        raise ValueError("Notebook execution failed")
    if sum("image/png" in output.get("data", {}) for output in outputs) < 3:
        raise ValueError("Missing figures")
    if not any("PyTorch least squares" in output.get("text", "") for output in outputs):
        raise ValueError("Missing fresh PyTorch verification")


def main() -> int:
    """Collect all failures so a lint issue does not hide independent test results."""
    failures: list[str] = []
    with (
        tempfile.TemporaryDirectory(dir=RESULTS) as folder,
        (RESULTS / "checks.txt").open("w", encoding="utf-8") as log,
    ):
        # Archive the previous reports to prevent a failed run showing an old success.
        for name in (
            "torch_surface.json",
            "challenger_check.json",
            "torch_trials.csv",
            "challenger.onnx",
            "HPV_checked.ipynb",
        ):
            path = RESULTS / name
            if path.exists():
                previous = RESULTS / "previous"
                previous.mkdir(exist_ok=True)
                path.replace(previous / name)
        extracted = Path(folder) / "report_cells.py"
        extracted.write_text(extract_cells(), encoding="utf-8")
        checks = [
            ["ruff", "check", "hpvstudy", "tests", "notebooks", "verify_project.py"],
            ["mypy", "hpvstudy", "tests", "verify_project.py", str(extracted.relative_to(ROOT))],
            ["hpvstudy.torch_surface"],
            ["hpvstudy.torch_trial"],
            ["unittest", "discover", "-s", "tests", "-v"],
            [
                "nbconvert",
                "--execute",
                "--to",
                "notebook",
                "--output-dir",
                str(RESULTS),
                "--output",
                "HPV_checked",
                "--ExecutePreprocessor.timeout=180",
                "notebooks/HPV.ipynb",
            ],
        ]
        for command in checks:
            passed, output = run_check(command)
            if passed and command[0] == "nbconvert":
                try:
                    check_notebook()
                except (ImportError, ValueError, OSError) as error:
                    passed = False
                    output += str(error)
            label = "PASS" if passed else "INCOMPLETE"
            print(label, command[0], flush=True)
            print(label, command[0], output, file=log, flush=True)
            if not passed:
                failures.append(command[0])
    if failures:
        print("Review results/checks.txt for", ", ".join(failures))
        return 1
    print("Checks passed. Review results/HPV_checked.ipynb and add your own interpretation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
