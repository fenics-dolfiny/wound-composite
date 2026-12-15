import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

demo_dir = Path(__file__).parents[2] / "demo"
demo_files = sorted((demo_dir / "core").rglob("*.py"))


@pytest.mark.parametrize("demo", demo_files, ids=lambda demo: str(demo.relative_to(demo_dir)))
def test_demo(demo: Path, tmp_path: Path) -> None:
    # Some demos write figures next to the script.
    script = shutil.copyfile(demo, tmp_path / demo.name)
    result = subprocess.run(
        [sys.executable, "-P", script],
        cwd=tmp_path,
        env={**os.environ, "CI": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert result.returncode == 0, result.stdout
