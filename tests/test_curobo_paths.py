from pathlib import Path

import pytest


pytest.importorskip("sapien")
pytest.importorskip("curobo")

from envs.robot.planner import _materialize_curobo_asset_paths


def test_materialize_curobo_paths_recovers_stale_checkout(tmp_path: Path):
    yml_path = tmp_path / "curobo.yml"
    urdf_path = tmp_path / "robot.urdf"
    spheres_path = tmp_path / "collision.yml"
    yml_path.write_text("robot_cfg: {}\n", encoding="utf-8")
    urdf_path.write_text("<robot name='test'/>\n", encoding="utf-8")
    spheres_path.write_text("robot_collision_spheres: {}\n", encoding="utf-8")

    config = {
        "robot_cfg": {
            "kinematics": {
                "urdf_path": "/nonexistent/old-checkout/robot.urdf",
                "collision_spheres": "/nonexistent/old-checkout/collision.yml",
            }
        }
    }
    resolved = _materialize_curobo_asset_paths(config, yml_path)
    kinematics = resolved["robot_cfg"]["kinematics"]

    assert kinematics["urdf_path"] == str(urdf_path.resolve())
    assert kinematics["collision_spheres"] == str(spheres_path.resolve())
    assert kinematics["asset_root_path"] == str(tmp_path.resolve())
