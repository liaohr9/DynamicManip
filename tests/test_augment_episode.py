from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/augment_episode.sh"


def test_dynamicaug_child_uses_requested_python(tmp_path: Path) -> None:
    source_h5 = tmp_path / "episode0.hdf5"
    with h5py.File(source_h5, "w") as root:
        root.create_dataset("joint_action/vector", data=np.zeros((2, 1)))
        root.create_dataset("pointcloud", data=np.zeros((2, 1, 3)))

    dynamicaug_root = tmp_path / "augmentation"
    child_script = dynamicaug_root / "scripts_sh/dynamicaug.sh"
    child_script.parent.mkdir(parents=True)
    child_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'printf "%s\\n" "${DYNAMICAUG_NO_CONDA_RUN:-}" > "${CAPTURE_PATH}"\n'
        "python3 -c 'import sys; print(sys.executable)' >> \"${CAPTURE_PATH}\"\n",
        encoding="utf-8",
    )
    child_script.chmod(0o755)

    capture_path = tmp_path / "child-runtime.txt"
    environment = os.environ.copy()
    environment.update(
        {
            "CAPTURE_PATH": str(capture_path),
            "PYTHON_BIN": sys.executable,
        }
    )
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--source-h5",
            str(source_h5),
            "--demogen-task",
            "test_task",
            "--dynamicaug-root",
            str(dynamicaug_root),
            "--stage",
            "extract",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    no_conda_run, child_python = capture_path.read_text().splitlines()
    assert no_conda_run == "1"
    assert Path(child_python).resolve() == Path(sys.executable).resolve()
