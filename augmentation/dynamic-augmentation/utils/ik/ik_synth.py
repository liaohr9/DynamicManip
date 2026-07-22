"""IK synthesis helpers extracted from demogen.py."""
from __future__ import annotations

import math
import os
from typing import Tuple

import numpy as np
import transforms3d as t3d

from . import ik_utils


def _resolve_ik_active_arm(ctx, active_arm: str | None = None) -> str:
    side = active_arm
    if side is None:
        side = getattr(ctx, '_runtime_active_arm', None)
    if side is None:
        side = getattr(ctx, 'active_arm', None)
    side = str(side or 'auto').strip().lower()
    if side in {'left', 'right'}:
        return side
    try:
        return 'right' if int(getattr(ctx, '_ee_xyz_start', 0) or 0) == 7 else 'left'
    except Exception:
        return 'right'


def _ik_chain_cache_key(ctx, active_arm: str) -> tuple:
    urdf = os.path.expanduser(str(ik_utils.resolve_ctx_urdf_path(ctx, active_arm)))
    if not os.path.isabs(urdf):
        urdf = os.path.join(ctx.data_root, urdf)
    return (
        str(active_arm),
        os.path.realpath(urdf),
        str(getattr(ctx, 'ik_end_link_name', '') or ''),
        tuple(str(x) for x in (getattr(ctx, 'ik_revolute_joint_names', None) or ())),
        tuple(str(x) for x in (getattr(ctx, 'ik_base_elements', None) or ())),
    )


def _store_active_ik_chain_metadata(ctx, entry: dict):
    ctx._ik_chain = entry['chain']
    ctx._ik_rev_idxs = list(entry['rev_idxs'])
    ctx._ik_rev_bounds = list(entry['rev_bounds'])
    ctx._ik_world_from_base_R = None
    ctx._ik_world_from_base_t = None
    ctx._ik_world_from_base_rms = None


def get_ik_chain(ctx, active_arm: str | None = None):
    resolved_active_arm = _resolve_ik_active_arm(ctx, active_arm)
    cache = getattr(ctx, '_ik_chain_cache', None)
    if cache is None or not isinstance(cache, dict):
        cache = {}
        setattr(ctx, '_ik_chain_cache', cache)
    key = _ik_chain_cache_key(ctx, resolved_active_arm)
    cached = cache.get(key, None)
    if cached is not None:
        _store_active_ik_chain_metadata(ctx, cached)
        return cached['chain']
    try:
        from ikpy.chain import Chain  # type: ignore
    except Exception as e:
        raise RuntimeError(
            'synth_joint_action_from_endpose=True 需要 ikpy，但当前环境未安装。'
            '请在 demogen 环境中执行: pip install ikpy'
        ) from e

    urdf = key[1]
    if not os.path.exists(urdf):
        raise FileNotFoundError(f"未找到 IK URDF: {urdf}")

    base_elements = None
    try:
        if getattr(ctx, 'ik_base_elements', None):
            base_elements = list(getattr(ctx, 'ik_base_elements'))
        elif getattr(ctx, 'ik_end_link_name', None):
            base_elements = ik_utils.infer_urdf_base_elements_for_end_link(urdf, str(ctx.ik_end_link_name))
    except Exception as e:
        from termcolor import cprint

        cprint(f"[WARN] 从 URDF 推断 ik_base_elements 失败：{e}。回退为完整链。", 'yellow')
        base_elements = None

    if base_elements is not None and len(base_elements) >= 2:
        chain = Chain.from_urdf_file(urdf, base_elements=base_elements, base_element_type='link')
    else:
        chain = Chain.from_urdf_file(urdf)

    # 兜底：即使 base_elements 未生效，也强制截断到指定末端链接
    end_link_name = getattr(ctx, 'ik_end_link_name', None)
    if end_link_name:
        try:
            end_link_name = str(end_link_name)
            link_names = [str(getattr(lk, 'name', '')) for lk in chain.links]

            def _map_end_name(name: str) -> str | None:
                if name in link_names:
                    return name
                # 常见 URDF 约定：link6 vs joint6
                if name.startswith('link'):
                    alt = 'joint' + name[len('link'):]
                    if alt in link_names:
                        return alt
                if name.startswith('joint'):
                    alt = 'link' + name[len('joint'):]
                    if alt in link_names:
                        return alt
                # 末尾数字兜底匹配
                import re
                m = re.search(r'(\d+)$', name)
                if m:
                    suf = m.group(1)
                    for ln in link_names:
                        if ln.endswith(suf):
                            return ln
                return None

            mapped = _map_end_name(end_link_name)
            if mapped is not None:
                end_idx = link_names.index(mapped)
                chain = Chain(
                    links=chain.links[:end_idx + 1],
                    active_links_mask=chain.active_links_mask[:end_idx + 1],
                    name=chain.name,
                )
            else:
                from termcolor import cprint
                cprint(f"[WARN] ik_end_link_name='{end_link_name}' 不在链中，未截断。", 'yellow')
        except Exception as e:
            from termcolor import cprint
            cprint(f"[WARN] 截断 IK 链失败：{e}", 'yellow')

    rev_all = [i for i, lk in enumerate(chain.links) if getattr(lk, 'joint_type', None) == 'revolute']
    dof = int(getattr(ctx, 'ik_arm_dof', 6) or 6)
    fallback_rev_idxs = rev_all[:dof] if (dof > 0 and len(rev_all) > dof) else rev_all
    if getattr(ctx, 'ik_revolute_joint_names', None):
        name_set = set([str(x) for x in ctx.ik_revolute_joint_names])
        rev_idxs = [i for i in rev_all if str(getattr(chain.links[i], 'name', '')) in name_set]
        if not rev_idxs and fallback_rev_idxs:
            from termcolor import cprint
            cprint(
                f"[WARN] ik_revolute_joint_names 未匹配到任何关节，回退到自动检测的 revolute joints。"
                f" requested={sorted(name_set)} rev_all={len(rev_all)} dof={dof}",
                'yellow',
            )
            rev_idxs = list(fallback_rev_idxs)
    else:
        rev_idxs = list(fallback_rev_idxs)

    if not rev_idxs:
        raise RuntimeError(f"IK 链未选中任何转动关节。rev_all={len(rev_all)}")

    mask = [False] * len(chain.links)
    for i in rev_idxs:
        mask[i] = True
    chain.active_links_mask = mask

    bounds = []
    for i in rev_idxs:
        lk = chain.links[i]
        b = getattr(lk, 'bounds', None)
        if b is None:
            lo = getattr(lk, 'lower_bound', None)
            hi = getattr(lk, 'upper_bound', None)
            if lo is not None and hi is not None:
                b = (float(lo), float(hi))
        if b is not None:
            try:
                b = (float(b[0]), float(b[1]))
            except Exception:
                b = None
        bounds.append(b)

    entry = {
        'chain': chain,
        'rev_idxs': list(rev_idxs),
        'rev_bounds': list(bounds),
    }
    cache[key] = entry
    _store_active_ik_chain_metadata(ctx, entry)
    return chain


def _match_1d_length(values: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    target_len = int(target_len)
    if target_len <= 0:
        return np.zeros((0,), dtype=np.float32)
    if arr.size == target_len:
        return arr.astype(np.float32, copy=False)
    if arr.size == 0:
        return np.zeros((target_len,), dtype=np.float32)
    if arr.size == 1:
        return np.full((target_len,), float(arr[0]), dtype=np.float32)
    # 生成轨迹帧数可能因插值/规划变长；gripper 是离散状态，用最近邻保持开合段语义。
    idx = np.rint(np.linspace(0, arr.size - 1, target_len)).astype(np.int64)
    idx = np.clip(idx, 0, arr.size - 1)
    return arr[idx].astype(np.float32, copy=False)


def synth_joint_action_vector_from_endpose(ctx, ep_endpose: np.ndarray, init_qpos: np.ndarray | None = None, active_arm: str | None = None):
    ep_endpose = np.asarray(ep_endpose)
    T = int(ep_endpose.shape[0])

    left_arm = np.zeros((T, 6), dtype=np.float32)
    right_arm = np.zeros((T, 6), dtype=np.float32)
    left_grip = np.zeros((T,), dtype=np.float32)
    right_grip = np.zeros((T,), dtype=np.float32)
    source_is_single_arm = bool(ep_endpose.ndim == 2 and ep_endpose.shape[1] == 7)
    source_single_arm_gripper = None
    try:
        if source_is_single_arm and init_qpos is not None:
            init_arr_for_grip = np.asarray(init_qpos, dtype=np.float32)
            if init_arr_for_grip.ndim == 2 and init_arr_for_grip.shape[1] >= 7:
                source_single_arm_gripper = _match_1d_length(init_arr_for_grip[:, 6], T)
            elif init_arr_for_grip.ndim == 1 and init_arr_for_grip.size >= 7:
                source_single_arm_gripper = np.full((T,), float(init_arr_for_grip[6]), dtype=np.float32)
        if source_single_arm_gripper is not None and bool(getattr(ctx, 'source_single_arm_gripper_invert', False)):
            source_single_arm_gripper = 1.0 - source_single_arm_gripper
        if ep_endpose.ndim == 2 and ep_endpose.shape[1] >= 7 and not source_is_single_arm:
            if str(getattr(ctx, 'source_endpose_rotation_format', 'auto') or 'auto').strip().lower() == 'quat_wxyz':
                left_grip = np.zeros((T,), dtype=np.float32)
            else:
                left_grip = ep_endpose[:, 6].astype(np.float32).reshape(-1)
        if ep_endpose.ndim == 2 and ep_endpose.shape[1] >= 14:
            if str(getattr(ctx, 'source_endpose_rotation_format', 'auto') or 'auto').strip().lower() == 'quat_wxyz':
                right_grip = np.zeros((T,), dtype=np.float32)
            else:
                right_grip = ep_endpose[:, 13].astype(np.float32).reshape(-1)
    except Exception:
        pass

    def _get_ik_mats(side: str):
        if side == 'left':
            G = np.asarray(getattr(ctx, 'ik_global_trans_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
            D = np.asarray(getattr(ctx, 'ik_delta_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
            bias = float(getattr(ctx, 'ik_gripper_bias_left', 0.0))
            robot_pose = getattr(ctx, 'ik_robot_pose_left', None)
        else:
            G = np.asarray(getattr(ctx, 'ik_global_trans_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
            D = np.asarray(getattr(ctx, 'ik_delta_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
            bias = float(getattr(ctx, 'ik_gripper_bias_right', 0.0))
            robot_pose = getattr(ctx, 'ik_robot_pose_right', None)

        # 预计算 world_to_base 变换
        T_world_to_base = np.eye(4, dtype=np.float64)
        if robot_pose is not None:
            try:
                rp = np.asarray(robot_pose, dtype=np.float64).reshape(-1)
                # [x, y, z, qw, qx, qy, qz]
                if len(rp) >= 7:
                    t_base = rp[:3]
                    q_base = rp[3:7]  # qw, qx, qy, qz
                    R_base = ik_utils.quat2mat(q_base) # assumes qw, qx, qy, qz input

                    T_base_to_world = np.eye(4, dtype=np.float64)
                    T_base_to_world[:3, :3] = R_base
                    T_base_to_world[:3, 3] = t_base

                    T_world_to_base = np.linalg.inv(T_base_to_world)
            except Exception as e:
                from termcolor import cprint
                cprint(f"[WARN] 解析 ik_robot_pose_{side} 失败: {e}", "yellow")

        if bool(getattr(ctx, "ik_debug", False)):
            print(f"DEBUG: side={side}, robot_pose={robot_pose}, T_w2b={T_world_to_base[:3,3]}")

        return G, D, bias, T_world_to_base

    def _row_pose(row: np.ndarray, side: str):
        row = np.asarray(row, dtype=np.float64).reshape(-1)
        if row.shape[0] == 7:
            start = 0
        elif side == 'right':
            start = 7
        else:
            start = 0
        pos = row[start:start + 3].astype(np.float64)
        rotation_format = str(getattr(ctx, 'source_endpose_rotation_format', 'auto') or 'auto').strip().lower()
        if rotation_format == 'auto':
            if row.shape[0] >= start + 7:
                q = row[start + 3:start + 7].astype(np.float64)
                q_norm = float(np.linalg.norm(q))
                if 0.5 <= q_norm <= 1.5:
                    return pos, None, ik_utils.quat2mat(q / max(q_norm, 1e-12))
            if row.shape[0] >= start + 6:
                return pos, row[start + 3:start + 6].astype(np.float64), None
            return pos, None, None
        if rotation_format == 'quat_wxyz':
            q = row[start + 3:start + 7].astype(np.float64)
            q_norm = float(np.linalg.norm(q))
            if q_norm <= 1e-12:
                return pos, None, np.eye(3, dtype=np.float64)
            return pos, None, ik_utils.quat2mat(q / q_norm)
        if row.shape[0] >= start + 6:
            return pos, row[start + 3:start + 6].astype(np.float64), None
        return pos, None, None

    def _inverse_endpose(pos: np.ndarray, rpy: np.ndarray | None, side: str, rotation: np.ndarray | None = None):
        if pos is None:
            return pos, rpy
        pos = np.asarray(pos, dtype=np.float64).reshape(3)

        # 1. World -> Base 变换
        G, D, bias, T_world_to_base = _get_ik_mats(side)




        # 对位置应用逆变换
        pos_h = np.array([*pos, 1.0], dtype=np.float64)
        pos_base = (T_world_to_base @ pos_h)[:3]

        # 此时 pos_base 是相对于机器人基座的坐标
        # 下面继续应用原来的逻辑 (Global Trans, Delta, Gripper Bias)
        # 注意: 原逻辑中的 "pos" 是期望的末端位置，这里的 pos_base 就是这个值

        if rpy is None and rotation is None:
            # 没有可靠姿态时只在基座系中解位置，避免用臆造姿态约束把 Piper IK 推到错误构型。
            return pos_base, None

        if rotation is None:
            rpy = np.asarray(rpy, dtype=np.float64).reshape(3)
            R_end_world = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        else:
            R_end_world = np.asarray(rotation, dtype=np.float64).reshape(3, 3)

        # 对旋转应用逆变换 T_world_to_base
        R_world_to_base = T_world_to_base[:3, :3]
        R_end_base = R_world_to_base @ R_end_world

        try:
            R_gd = np.asarray(G @ D, dtype=np.float64).reshape(3, 3)
            # 这里的 R_ee 是指 URDF 定义下的 End-Effector 姿态
            R_ee = R_end_base @ np.linalg.inv(R_gd)
        except Exception:
            R_ee = R_end_base

        use_orientation = bool(getattr(ctx, 'ik_use_orientation', True))
        if not use_orientation:
            # Piper 跨机型重放优先保证末端轨迹；源 ARX 姿态不一定可被 Piper 原样跟踪。
            return pos_base, None

        is_endpose = bool(getattr(ctx, 'ik_is_endpose', True))
        offset = float(getattr(ctx, 'ik_gripper_offset', 0.12))
        dis = bias if is_endpose else (bias - offset)

        # 沿当前的末端方向回退一段距离 (gripper bias)
        # 注意: 这里的 R_end_base 是当前末端在基座系下的姿态
        pos_ee = pos_base - (R_end_base @ np.array([dis, 0.0, 0.0], dtype=np.float64))

        try:
            rpy_ee = np.asarray(t3d.euler.mat2euler(R_ee), dtype=np.float64)
        except Exception:
            # fallback: 如果转换失败，使用变换后的 rpy (虽然可能定义不同)
            # 这里需要 mat2euler，如果失败则返回 None 或原始值
            rpy_ee = np.asarray(t3d.euler.mat2euler(R_end_base), dtype=np.float64)

        return pos_ee, rpy_ee

    aa = str(active_arm or getattr(ctx, '_runtime_active_arm', None) or getattr(ctx, 'active_arm', 'auto')).lower()
    if aa in ['left', 'right']:
        active_side = aa
    else:
        active_side = 'right' if int(getattr(ctx, '_ee_xyz_start', 0) or 0) == 7 else 'left'

    # Handle dual-arm init_qpos
    ik_seed_q = None
    if init_qpos is not None:
        # Check if full vector (14) or single arm (6/7). Per-frame seed matrices are handled by backend-specific solvers below.
        init_arr = np.asarray(init_qpos)
        if init_arr.ndim == 2:
            ik_seed_q = init_arr
        elif len(init_arr) >= 14:
            if active_side == 'right':
                left_arm[:] = init_arr[0:6]
                ik_seed_q = init_arr[7:13]
            else:
                right_arm[:] = init_arr[7:13]
                ik_seed_q = init_arr[0:6]
        else:
            ik_seed_q = init_arr

    backend = str(getattr(ctx, 'joint_action_synth_backend', 'ik') or 'ik').strip().lower()
    if backend == 'curobo_motiongen':
        from . import curobo_motiongen_synth as curobo_backend

        q_seq = curobo_backend.solve_arm_sequence(
            ctx,
            ep_endpose,
            init_qpos=ik_seed_q if ik_seed_q is not None else init_qpos,
            active_arm=active_side,
        )
        # gripper 开合是 endpose 语义的一部分；init_qpos 在这里仅作为 CuRobo seed，
        # 不能反向覆盖当前帧的 gripper，否则逐帧合成会一直沿用上一帧开合状态。
        arm_dim = min(6, int(q_seq.shape[1]))
        if active_side == 'right':
            right_arm[:, :arm_dim] = q_seq[:, :arm_dim].astype(np.float32)
        else:
            left_arm[:, :arm_dim] = q_seq[:, :arm_dim].astype(np.float32)

        vector = np.concatenate(
            [left_arm, left_grip.reshape(T, 1), right_arm, right_grip.reshape(T, 1)],
            axis=1,
        ).astype(np.float32)
        parts = {
            'left_arm': left_arm,
            'left_gripper': left_grip,
            'right_arm': right_arm,
            'right_gripper': right_grip,
        }
        return vector, parts

    if backend in {'piper_pinocchio', 'piper_sdk_fk_ik'}:
        if backend == 'piper_pinocchio':
            from . import piper_pinocchio_synth as piper_backend
            target_cls = piper_backend.PiperIkTarget
        else:
            from . import piper_sdk_fk_ik_synth as piper_backend
            target_cls = piper_backend.PiperSdkIkTarget

        targets = []
        for t in range(T):
            pos, rpy_raw, rot_raw = _row_pose(ep_endpose[t], active_side)
            if backend == 'piper_sdk_fk_ik' and str(getattr(ctx, 'piper_sdk_fk_ik_target_pose_mode', 'demogen_endpose') or 'demogen_endpose').strip().lower() == 'piper_sdk_base_link':
                R = rot_raw
                if R is None and rpy_raw is not None:
                    R = ik_utils.euler_xyz_to_rot(float(rpy_raw[0]), float(rpy_raw[1]), float(rpy_raw[2]))
                targets.append(target_cls(position=pos, rotation=R))
                continue
            pos, rpy_ee = _inverse_endpose(pos, rpy_raw, active_side, rotation=rot_raw)
            R = None
            if rpy_ee is not None:
                R = ik_utils.euler_xyz_to_rot(float(rpy_ee[0]), float(rpy_ee[1]), float(rpy_ee[2]))
            targets.append(target_cls(position=pos, rotation=R))

        q_seq = piper_backend.solve_arm_sequence(ctx, targets, init_qpos=ik_seed_q)
        if init_qpos is not None:
            try:
                init_arr = np.asarray(init_qpos)
                if source_single_arm_gripper is not None:
                    if active_side == 'right':
                        right_grip = _match_1d_length(source_single_arm_gripper, T)
                    else:
                        left_grip = _match_1d_length(source_single_arm_gripper, T)
                elif init_arr.ndim == 2 and init_arr.shape[1] >= 14:
                    left_grip = _match_1d_length(init_arr[:, 6], T)
                    right_grip = _match_1d_length(init_arr[:, 13], T)
                elif init_arr.ndim == 1 and len(init_arr) >= 14:
                    left_grip = np.asarray(init_arr[6], dtype=np.float32).reshape(()).item() + np.zeros((T,), dtype=np.float32)
                    right_grip = np.asarray(init_arr[13], dtype=np.float32).reshape(()).item() + np.zeros((T,), dtype=np.float32)
            except Exception:
                pass
        arm_dim = min(6, int(q_seq.shape[1]))
        if active_side == 'right':
            right_arm[:, :arm_dim] = q_seq[:, :arm_dim].astype(np.float32)
        else:
            left_arm[:, :arm_dim] = q_seq[:, :arm_dim].astype(np.float32)

        vector = np.concatenate(
            [left_arm, left_grip.reshape(T, 1), right_arm, right_grip.reshape(T, 1)],
            axis=1,
        ).astype(np.float32)
        parts = {
            'left_arm': left_arm,
            'left_gripper': left_grip,
            'right_arm': right_arm,
            'right_gripper': right_grip,
        }
        return vector, parts

    chain = get_ik_chain(ctx, active_arm=active_side)
    rev_idxs = list(getattr(ctx, '_ik_rev_idxs', None) or [])
    rev_bounds = list(getattr(ctx, '_ik_rev_bounds', None) or [None] * len(rev_idxs))
    if not rev_idxs:
        rev_idxs = [i for i, lk in enumerate(chain.links) if getattr(lk, 'joint_type', None) == 'revolute']
        rev_bounds = [None] * len(rev_idxs)

    dof_expect = int(getattr(ctx, 'ik_arm_dof', 6) or 6)
    if dof_expect > 0 and len(rev_idxs) != dof_expect:
        from termcolor import cprint

        cprint(f"[WARN] IK 选中的转动关节数 = {len(rev_idxs)}（期望 {dof_expect}）。", 'yellow')

    def _make_init(q6: np.ndarray):
        def _clip_seed_q(seed_q: np.ndarray):
            seed_q = np.asarray(seed_q, dtype=np.float64).reshape(-1).copy()
            for j in range(min(len(seed_q), len(rev_bounds))):
                b = rev_bounds[j]
                if b is None:
                    continue
                lo, hi = b
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    seed_q[j] = float(np.clip(seed_q[j], lo, hi))
            return seed_q

        # 优先使用传入的 init_qpos (ik_seed_q) 作为第一帧的种子
        if ik_seed_q is not None:
             # print(f"DEBUG_IK_SEED: {ik_seed_q}")
             # 安全检查维度
             if len(ik_seed_q) == len(rev_idxs):
                  clipped_seed = _clip_seed_q(ik_seed_q)
                  # Map init_qpos (which corresponds to rev_idxs) to full chain init
                  init = np.zeros((len(chain.links),), dtype=np.float64)
                  for ii, qi in zip(rev_idxs, clipped_seed.tolist()):
                       init[ii] = float(qi)
                  return init

        init = np.zeros((len(chain.links),), dtype=np.float64)
        clipped_q6 = _clip_seed_q(q6)
        for ii, qi in zip(rev_idxs, clipped_q6.tolist()):
            init[ii] = float(qi)
        return init

    def _unwrap_to_nearest(q: np.ndarray, ref: np.ndarray):
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        ref = np.asarray(ref, dtype=np.float64).reshape(-1)
        if q.shape != ref.shape:
            return q
        two_pi = 2.0 * math.pi
        k = np.round((ref - q) / two_pi)
        return q + k * two_pi

    def _clip_limits(q: np.ndarray):
        if not bool(getattr(ctx, 'ik_clip_to_limits', True)):
            return q
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        for j in range(min(len(q), len(rev_bounds))):
            b = rev_bounds[j]
            if b is None:
                continue
            lo, hi = b
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                q[j] = float(np.clip(q[j], lo, hi))
        return q

    def _position_only_tool_point_from_solution(sol: np.ndarray, side: str) -> np.ndarray:
        tf = np.asarray(chain.forward_kinematics(np.asarray(sol, dtype=np.float64)), dtype=np.float64).reshape(4, 4)
        G, D, bias, _ = _get_ik_mats(side)
        dis = bias if bool(getattr(ctx, 'ik_is_endpose', True)) else (bias - float(getattr(ctx, 'ik_gripper_offset', 0.12)))
        R_end = np.asarray(tf[:3, :3] @ G @ D, dtype=np.float64).reshape(3, 3)
        return np.asarray(tf[:3, 3] + R_end @ np.asarray([dis, 0.0, 0.0], dtype=np.float64), dtype=np.float64)

    def _solve_position_only_ik(target_position: np.ndarray, initial_position: np.ndarray) -> np.ndarray:
        desired = np.asarray(target_position, dtype=np.float64).reshape(3)
        solve_target = desired.copy()
        iter_init = np.asarray(initial_position, dtype=np.float64).copy()
        sol = None
        iters = max(int(getattr(ctx, 'ik_position_only_tool_offset_iters', 3) or 3), 1)
        enabled = bool(getattr(ctx, 'ik_position_only_tool_offset_correction', False))
        for _ in range(iters if enabled else 1):
            sol = np.asarray(chain.inverse_kinematics(target_position=solve_target, initial_position=iter_init), dtype=np.float64)
            if not enabled:
                break
            tip_pos = _position_only_tool_point_from_solution(sol, active_side)
            err = desired - tip_pos
            if float(np.linalg.norm(err)) <= float(getattr(ctx, 'ik_position_only_tool_offset_tol', 1e-4) or 1e-4):
                break
            solve_target = solve_target + err
            iter_init = sol
        return np.asarray(sol, dtype=np.float64)

    q6 = np.zeros((len(rev_idxs),), dtype=np.float64)
    init_pos = _make_init(q6)
    prev_q6 = np.array(q6, copy=True)

    for t in range(T):
        pos, rpy_raw, rot_raw = _row_pose(ep_endpose[t], active_side)

        pos, rpy_ee = _inverse_endpose(pos, rpy_raw, active_side, rotation=rot_raw)
        # 硬编码：强制使用姿态约束 (只要源数据包含姿态信息)
        rpy = rpy_ee

        try:
            # 已经不需要下面这段逻辑了，因为我们已经在 _get_ik_mats 里通过 ik_robot_pose 处理了基座变换
            # 保持向后兼容：如果原来设定了奇怪的 _ik_world_from_base_R，可能会重复变换
            # 但鉴于 DynamicAug 原逻辑里这些通常是 None，我们可以注释掉或仅保留纯平移备用
            pass
            # Rwb = getattr(ctx, '_ik_world_from_base_R', None)
            # twb = getattr(ctx, '_ik_world_from_base_t', None)
            # if Rwb is not None and twb is not None:
            #     Rwb = np.asarray(Rwb, dtype=np.float64).reshape(3, 3)
            #     twb = np.asarray(twb, dtype=np.float64).reshape(3)
            #     pos = (Rwb.T @ (pos - twb)).astype(np.float64)
        except Exception:
            pass

        try:
            if bool(getattr(ctx, "ik_debug", False)) and (t == 0 or t == 50):
                print(f"DEBUG IK Frame {t}: pos={pos}")
                if rpy is not None:
                    R_debug = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
                    print(f"DEBUG IK Frame {t}: rot=\n{R_debug}")
                print(f"DEBUG IK Frame {t}: seed={init_pos}")
                print(f"DEBUG IK Frame {t}: chain_last={chain.links[-1].name}")

            if rpy is not None:
                R = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
                sol = chain.inverse_kinematics(
                    target_position=pos,
                    target_orientation=R,
                    orientation_mode='all',
                    initial_position=init_pos,
                )
            else:
                sol = _solve_position_only_ik(pos, init_pos)
            sol = np.asarray(sol, dtype=np.float64)
            if bool(getattr(ctx, "ik_debug", False)) and (t == 0 or t == 50):
                print(f"DEBUG IK Frame {t}: solution_full={sol}")
            q6 = sol[rev_idxs]

            if bool(getattr(ctx, 'ik_unwrap', True)):
                q6 = _unwrap_to_nearest(q6, prev_q6)

            q6 = _clip_limits(q6)

            for ii, qi in zip(rev_idxs, q6.tolist()):
                sol[ii] = float(qi)
            init_pos = sol
            prev_q6 = np.array(q6, copy=True)
        except Exception as e:
            raise RuntimeError(
                f"IK_FAIL: frame={t}, active_side={active_side}, pos={pos.tolist()}"
            ) from e

        if active_side == 'right':
            right_arm[t, :len(q6)] = q6.astype(np.float32)
        else:
            left_arm[t, :len(q6)] = q6.astype(np.float32)

    vector = np.concatenate(
        [left_arm, left_grip.reshape(T, 1), right_arm, right_grip.reshape(T, 1)],
        axis=1,
    ).astype(np.float32)
    parts = {
        'left_arm': left_arm,
        'left_gripper': left_grip,
        'right_arm': right_arm,
        'right_gripper': right_grip,
    }
    return vector, parts
