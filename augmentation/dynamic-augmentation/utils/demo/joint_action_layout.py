from __future__ import annotations

from typing import Any, Mapping

import numpy as np


ARM_DOF = 6


def normalize_active_arm(active_arm: str | None) -> str:
    arm = str(active_arm or 'right').strip().lower()
    return arm if arm in {'left', 'right'} else 'right'


def active_gripper_part_name(active_arm: str | None) -> str:
    return f"{normalize_active_arm(active_arm)}_gripper"


def split_joint_action_vector(vector: np.ndarray, *, arm_dof: int = ARM_DOF) -> dict[str, np.ndarray]:
    arr = np.asarray(vector, dtype=np.float32)
    squeeze = False
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
        squeeze = True
    if arr.ndim != 2:
        raise ValueError(f'joint_action vector 必须是 1D/2D，当前 shape={arr.shape}')
    if arr.shape[1] < int(arm_dof) * 2 + 2:
        raise ValueError(f'joint_action vector 维度不足以拆分双臂动作：{arr.shape}')
    left_arm = arr[:, :arm_dof]
    left_gripper = arr[:, arm_dof]
    right_offset = int(arm_dof) + 1
    right_arm = arr[:, right_offset:right_offset + int(arm_dof)]
    right_gripper = arr[:, int(arm_dof) * 2 + 1]
    parts = {
        'left_arm': left_arm[0] if squeeze else left_arm,
        'left_gripper': np.asarray(left_gripper[0] if squeeze else left_gripper, dtype=np.float32),
        'right_arm': right_arm[0] if squeeze else right_arm,
        'right_gripper': np.asarray(right_gripper[0] if squeeze else right_gripper, dtype=np.float32),
    }
    return parts


def assemble_joint_action_parts(parts: Mapping[str, Any], *, arm_dof: int = ARM_DOF) -> np.ndarray:
    left_arm = np.asarray(parts['left_arm'], dtype=np.float32)
    right_arm = np.asarray(parts['right_arm'], dtype=np.float32)
    left_gripper = np.asarray(parts['left_gripper'], dtype=np.float32)
    right_gripper = np.asarray(parts['right_gripper'], dtype=np.float32)
    if left_arm.ndim == 1:
        left_arm = left_arm.reshape(1, -1)
    if right_arm.ndim == 1:
        right_arm = right_arm.reshape(1, -1)
    left_gripper = left_gripper.reshape(-1, 1)
    right_gripper = right_gripper.reshape(-1, 1)
    frame_count = int(left_arm.shape[0])
    if left_arm.shape != (frame_count, int(arm_dof)) or right_arm.shape != (frame_count, int(arm_dof)):
        raise ValueError(f'arm part shape 非法: left={left_arm.shape}, right={right_arm.shape}')
    if left_gripper.shape[0] != frame_count or right_gripper.shape[0] != frame_count:
        raise ValueError(f'gripper part 长度不一致: left={left_gripper.shape}, right={right_gripper.shape}, frame_count={frame_count}')
    return np.concatenate([left_arm, left_gripper, right_arm, right_gripper], axis=1).astype(np.float32)


def replace_active_gripper_schedule_in_parts(parts: Mapping[str, Any], active_arm: str | None, schedule: np.ndarray) -> dict[str, np.ndarray]:
    out = {str(k): np.asarray(v, dtype=np.float32).copy() for k, v in dict(parts).items()}
    key = active_gripper_part_name(active_arm)
    sched = np.asarray(schedule, dtype=np.float32).reshape(-1)
    if key not in out:
        raise KeyError(f'joint_action parts 缺少 active gripper: {key}')
    if out[key].reshape(-1).shape[0] != sched.shape[0]:
        raise ValueError(f'{key} 长度与 gripper schedule 不一致: part={out[key].shape}, schedule={sched.shape}')
    out[key] = sched.astype(np.float32)
    return out


def replace_active_gripper_schedule_in_vector(vector: np.ndarray, active_arm: str | None, schedule: np.ndarray, *, arm_dof: int = ARM_DOF) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).copy()
    squeeze = False
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
        squeeze = True
    if arr.ndim != 2:
        raise ValueError(f'joint_action vector shape 非法：{arr.shape}')
    sched = np.asarray(schedule, dtype=np.float32).reshape(-1)
    if arr.shape[0] != sched.shape[0]:
        raise ValueError(f'joint_action vector 长度与 gripper schedule 不一致: vector={arr.shape}, schedule={sched.shape}')

    # 兼容两种布局：
    # - 单臂: [arm(6), gripper] -> 7 维
    # - 双臂: [left_arm(6), left_gripper, right_arm(6), right_gripper] -> 14 维
    if arr.shape[1] == int(arm_dof) + 1:
        arr[:, int(arm_dof)] = sched
    elif arr.shape[1] >= int(arm_dof) * 2 + 2:
        if normalize_active_arm(active_arm) == 'left':
            arr[:, int(arm_dof)] = sched
        else:
            arr[:, int(arm_dof) * 2 + 1] = sched
    else:
        raise ValueError(f'joint_action vector shape 非法：{arr.shape}')
    return arr[0] if squeeze else arr.astype(np.float32)


def extract_active_gripper_schedule_from_parts(parts: Mapping[str, Any], active_arm: str | None) -> np.ndarray | None:
    key = active_gripper_part_name(active_arm)
    if key not in parts:
        return None
    return np.asarray(parts[key], dtype=np.float32).reshape(-1)


def extract_active_gripper_schedule_from_vector(vector: np.ndarray, active_arm: str | None, *, arm_dof: int = ARM_DOF) -> np.ndarray | None:
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        return None
    if arr.shape[1] == int(arm_dof) + 1:
        return arr[:, int(arm_dof)].astype(np.float32)
    if arr.shape[1] < int(arm_dof) * 2 + 2:
        return None
    return arr[:, int(arm_dof) if normalize_active_arm(active_arm) == 'left' else int(arm_dof) * 2 + 1].astype(np.float32)
