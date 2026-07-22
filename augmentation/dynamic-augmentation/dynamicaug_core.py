# from re import T
# from turtle import st
# 强制使用 Agg 后端，解决 FigureCanvasTkAgg 无 tstring_rgb 报错
import matplotlib
matplotlib.use('Agg')
from utils.optional_imports import get_replay_buffer_ctor
# from regex import I
# import pcd_visualizer
import numpy as np
import copy
import os
import random
import hashlib
from termcolor import cprint
import imageio
from tqdm import tqdm
from utils.init import init_groups
from utils.demo import demo_helpers
from utils.demo import motion_plan_adapter
from utils.ik import ik_utils, ik_synth
from utils.io import hdf5_io
from utils.pcd import pcd_pipeline, pcd_utils
from tasks import resolve_generate_demo_entrypoint


class DynamicAug:
    """
    DynamicAug 类：用于生成增强的演示数据，作为运行时壳装配公共能力并分发到任务入口。

    初始化时需要配置对象 cfg，包含数据路径、IK 参数等。
    主要方法：
    - generate_demo(): 通过中性任务入口解析器分发到具体任务实现
    """

    def __init__(self, cfg):
        """
        初始化 DynamicAug 实例。

        Args:
            cfg: 配置对象，包含所有必要参数

        Raises:
            FileNotFoundError: 如果源 HDF5 文件不存在
        """
        # 注入 replay buffer 构造函数
        self._replay_buffer_ctor = get_replay_buffer_ctor()
        # 保留原始 Hydra cfg，供任务 adapter 在本地读取少量 task-specific 字段，
        # 避免把新任务私有契约继续堆进通用 init_groups。
        self._raw_cfg = cfg

        # 初始化各模块
        init_groups.init_data_and_source(self, cfg)
        init_groups.init_masks_visibility_and_pcd(self, cfg)
        init_groups.init_geometry_enhancement(self, cfg)
        init_groups.init_generation_and_ik(self, cfg)
        self._init_seed_control()

        # 加载源数据：只支持 HDF5 格式
        source_hdf5 = self._resolve_source_path()
        self._load_from_hdf5(source_hdf5)
        self.motion_plan_warmup_meta = motion_plan_adapter.maybe_warmup_planners(self)

    def _apply_global_seed(self, seed: int) -> int:
        """Apply one seed to numpy/python/(optional) torch and return it."""
        seed = int(seed) & 0xFFFFFFFF
        np.random.seed(seed)
        random.seed(seed)

        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass

        return seed

    def _derive_deterministic_seed(self, scope: str, counter: int = 0) -> int:
        """Derive a stable 32-bit seed from base_seed + salt + scope + counter."""
        base_seed = int(getattr(self, 'base_seed', 0) or 0)
        seed_salt = str(getattr(self, 'seed_salt', '') or '')
        payload = f"{base_seed}|{seed_salt}|{scope}|{int(counter)}".encode('utf-8')
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:4], byteorder='little', signed=False)

    def _apply_deterministic_scope_seed(self, scope: str, counter: int = 0) -> int | None:
        """Apply a deterministic seed for a specific request/retry scope.

        This keeps each build request reproducible even if earlier requests consume
        random numbers due to retries, point-cloud resampling, or optional backends.
        Returns None when deterministic seed control is disabled.
        """
        if not self._uses_deterministic_seed_control():
            return None
        seed = self._derive_deterministic_seed(scope, counter)
        self._last_seed = self._apply_global_seed(seed)
        return self._last_seed

    def _uses_deterministic_seed_control(self) -> bool:
        strategy = str(getattr(self, 'seed_strategy', 'random') or 'random').strip().lower()
        return strategy in {'fixed', 'deterministic', 'sequential', 'sequence'} or getattr(self, 'base_seed', None) is not None

    def _init_seed_control(self):
        """Initialize run-level seed state before any sampling happens."""
        self._seed_reset_counter = 0
        self._last_seed = None

        if self._uses_deterministic_seed_control():
            initial_seed = self._derive_deterministic_seed('run', 0)
            self._last_seed = self._apply_global_seed(initial_seed)
        else:
            self._last_seed = None

    def _resolve_source_path(self) -> str:
        """
        解析源数据路径。

        Returns:
            str: 绝对路径的 HDF5 文件路径

        Raises:
            FileNotFoundError: 如果文件不存在
        """
        if self.source_path:
            source_hdf5 = os.path.expanduser(str(self.source_path))
            if not os.path.isabs(source_hdf5):
                source_hdf5 = os.path.join(self.data_root, source_hdf5)
        else:
            # 默认路径：data_root/datasets/source/{source_name}.hdf5
            source_dir = os.path.join(self.data_root, "datasets", "source")
            source_hdf5 = os.path.join(source_dir, f"{self.source_name}.hdf5")

        if not os.path.exists(source_hdf5):
            raise FileNotFoundError(f"源数据文件不存在: {source_hdf5}")

        return source_hdf5

    # 输入: None；输出: int（ee_xyz 起始索引）
    def _infer_ee_xyz_start(self):
        return demo_helpers.infer_ee_xyz_start(self)

    # 输入: None；输出: slice（ee_xyz 切片）
    def _ee_xyz_slice(self):
        s0 = int(getattr(self, '_ee_xyz_start', 0) or 0)
        return slice(s0, s0 + 3)

    def _resolve_effective_active_arm(self, active_arm: str | None = None) -> str:
        side = active_arm
        if side is None:
            side = getattr(self, '_runtime_active_arm', None)
        if side is None:
            side = getattr(self, 'active_arm', 'auto')
        side = str(side or 'auto').lower()
        if side in {'left', 'right'}:
            return side
        try:
            return 'right' if int(getattr(self, '_ee_xyz_start', 0) or 0) == 7 else 'left'
        except Exception:
            return 'right'

    def _resolve_arm_split_config(self, active_arm: str | None = None) -> dict:
        enabled = bool(getattr(self, 'arm_split_enabled', False))
        axis = str(getattr(self, 'arm_split_axis', 'x')).lower()
        split_value = float(getattr(self, 'arm_split_value', -0.05))
        static_is_less = bool(getattr(self, 'arm_split_left_is_less', True))
        side = self._resolve_effective_active_arm(active_arm)
        mirrored = False
        if enabled and side == 'left' and axis == 'x':
            split_value = -split_value
            static_is_less = not static_is_less
            mirrored = True
        return {
            'enabled': enabled,
            'axis': axis,
            'split_value': split_value,
            'static_is_less': static_is_less,
            'active_arm': side,
            'mirrored': mirrored,
        }

    def _reset_episode_seed(self) -> int:
        """
        重置随机种子（RoboTwin 风格）。

        Returns:
            int: 新生成的种子值
        """
        if self._uses_deterministic_seed_control():
            self._seed_reset_counter = int(getattr(self, '_seed_reset_counter', 0)) + 1
            seed = self._derive_deterministic_seed('retry', self._seed_reset_counter)
        else:
            seed = int.from_bytes(os.urandom(4), byteorder='little', signed=False)

        self._last_seed = self._apply_global_seed(seed)
        return self._last_seed

    def _ik_requires_validation(self) -> bool:
        """
        判断是否需要 IK 校验。

        Returns:
            bool: 如果 joint_action_synth_backend 为 IK 类后端，或 synth_joint_action_from_endpose 为 True，则需要校验
        """
        backend = getattr(self, 'joint_action_synth_backend', None)
        if backend is None:
            return bool(getattr(self, 'synth_joint_action_from_endpose', False))
        return str(backend).strip().lower() in {'ik', 'piper_pinocchio', 'piper_sdk_fk_ik', 'curobo_motiongen'}

    # 输入: ep_endpose(np.ndarray)；输出: None（校验失败会抛错）
    def _validate_episode_ik(self, ep_endpose: np.ndarray):
        """验证单个 episode 的 IK 合成；失败直接抛错。"""
        _ = self._synth_joint_action_vector_from_endpose(ep_endpose)

    # 输入: None；输出: IK 链对象
    def _get_ik_chain(self, active_arm: str | None = None):
        return ik_synth.get_ik_chain(self, active_arm=active_arm)

    @staticmethod
    # 输入: urdf_path(str), end_link_name(str)；输出: base 元素信息
    def _infer_urdf_base_elements_for_end_link(urdf_path: str, end_link_name: str):
        return ik_utils.infer_urdf_base_elements_for_end_link(urdf_path, end_link_name)

    @staticmethod
    # 输入: roll, pitch, yaw(float)；输出: 旋转矩阵/表示
    def _euler_xyz_to_rot(roll: float, pitch: float, yaw: float):
        return ik_utils.euler_xyz_to_rot(roll, pitch, yaw)

    # 输入: ep_endpose(np.ndarray)；输出: 合成的关节动作向量
    def _synth_joint_action_vector_from_endpose(self, ep_endpose: np.ndarray, init_qpos: np.ndarray | None = None, active_arm: str | None = None):
        return ik_synth.synth_joint_action_vector_from_endpose(self, ep_endpose, init_qpos, active_arm=active_arm)

    # 输入: hdf5_path(str)；输出: ReplayBuffer/加载结果
    def _load_from_hdf5(self, hdf5_path):
        return hdf5_io.load_from_hdf5(self, hdf5_path)

    # 输入: None；输出: 可见相机列表/集合
    def _get_visibility_cameras(self):
        return demo_helpers.get_visibility_cameras(self)

    # 输入: cam_name(str), frame_idx(int)；输出: (K, E, width, height) 或 None
    def _get_camera_params(self, cam_name: str, frame_idx: int):
        """Get (K, E, width, height) for a camera at a given frame index.

        K: (3,3) intrinsic
        E: (3,4) extrinsic (world->cam, CV convention as stored in RoboTwin)
        """
        cam = getattr(self, '_source_camera', {}).get(cam_name, None)
        if cam is None:
            return None
        K = cam.get('intrinsic_cv', None)
        E = cam.get('extrinsic_cv', None)
        if K is None or E is None:
            return None
        K = np.asarray(K)
        E = np.asarray(E)

        # Select per-frame matrices if time dimension exists
        if K.ndim == 3:
            fi = min(max(int(frame_idx), 0), K.shape[0] - 1)
            Kf = K[fi]
        else:
            Kf = K
        if E.ndim == 3:
            fi = min(max(int(frame_idx), 0), E.shape[0] - 1)
            Ef = E[fi]
        else:
            Ef = E

        width = int(cam.get('width', 320))
        height = int(cam.get('height', 240))
        return Kf.astype(np.float64), Ef.astype(np.float64), width, height

    def _split_left_static_points(self, pcd: np.ndarray, extra_movable_mask: np.ndarray | None = None, active_arm: str | None = None, frame_idx: int | None = None):
        """
        使用轴阈值将点云分割为 (left_static, movable_rest)。

        设计用于另一手臂可见且应保持静态的情况。
        当启用时，平面左侧的点被视为静态。

        Args:
            pcd: (N,6) 点云
            extra_movable_mask: 可选布尔掩码 (N,)，指示即使在左侧也必须可移动的点（例如抓取对象点）。
            frame_idx: 可选输出帧索引；Pure Edit 等任务可用它收窄特定阶段的机械臂可移动区域。

        Returns:
            tuple: (left_static, movable_rest) 点云数组
        """
        split_cfg = self._resolve_arm_split_config(active_arm=active_arm)
        movable_x_min = getattr(self, 'arm_split_movable_x_min', None)
        recover2_y_min = getattr(self, 'arm_split_recover2_movable_y_min', None)
        recover2_frame_range = getattr(self, 'arm_split_recover2_frame_range', None)
        recover2_rule_active = False
        if recover2_y_min is not None and recover2_frame_range is not None and frame_idx is not None:
            try:
                r_start, r_end = recover2_frame_range
                recover2_rule_active = int(r_start) <= int(frame_idx) < int(r_end)
            except Exception:
                recover2_rule_active = False
        if (
            bool(split_cfg['enabled'])
            and movable_x_min is not None
            and str(split_cfg['axis']).lower() == 'y'
            and pcd is not None
            and getattr(pcd, 'ndim', 0) == 2
            and pcd.shape[0] > 0
            and pcd.shape[1] > 1
        ):
            arr = np.asarray(pcd)
            y_coord = np.asarray(arr[:, 1], dtype=np.float32)
            x_coord = np.asarray(arr[:, 0], dtype=np.float32)
            y_static_mask = y_coord < float(split_cfg['split_value']) if bool(split_cfg['static_is_less']) else y_coord > float(split_cfg['split_value'])
            right_side_mask = ~y_static_mask
            if recover2_rule_active:
                # CBPP Pure Edit 的 recover2 视觉上需要更宽的右臂点云：只按 y 带宽选择，x 不再限制。
                movable_mask = right_side_mask & (y_coord >= float(recover2_y_min))
            else:
                # 其它阶段仍使用用户确认过的窄右臂规则：右臂侧且 x 足够靠前。
                movable_mask = right_side_mask & (x_coord >= float(movable_x_min))
            if extra_movable_mask is not None:
                em = np.asarray(extra_movable_mask).astype(bool)
                if em.shape[0] == movable_mask.shape[0]:
                    movable_mask |= em
            static_mask = ~movable_mask
            return arr[static_mask], arr[movable_mask]
        return pcd_utils.split_axis_static_and_movable_points(
            pcd,
            enabled=bool(split_cfg['enabled']),
            axis=str(split_cfg['axis']).lower(),
            split_value=float(split_cfg['split_value']),
            static_is_less=bool(split_cfg['static_is_less']),
            extra_movable_mask=extra_movable_mask,
        )

    @staticmethod
    # 输入: pcd, mask, K, E, width, height, z_min；输出: 过滤后的点云
    def _filter_world_pcd_by_2d_mask(
        pcd: np.ndarray,
        mask: np.ndarray,
        K: np.ndarray,
        E: np.ndarray,
        width: int,
        height: int,
        z_min: float = 1e-6,
    ):
        return pcd_utils.filter_world_pcd_by_2d_mask(pcd, mask, K, E, width, height, z_min=z_min)

    @staticmethod
    # 输入: mask(np.ndarray|None), dilate_px(int)；输出: 膨胀后的 mask 或 None
    def _dilate_bool_mask(mask: np.ndarray | None, dilate_px: int) -> np.ndarray | None:
        return pcd_utils.dilate_bool_mask(mask, dilate_px)

    @staticmethod
    # 输入: pcd_xyz, K, E, width, height, mode, z_min；输出: 可见性 mask
    def _visibility_mask_world_pcd(pcd_xyz: np.ndarray, K: np.ndarray, E: np.ndarray, width: int, height: int,
                                  mode: str = 'frustum', z_min: float = 1e-6):
        return pcd_utils.visibility_mask_world_pcd(pcd_xyz, K, E, width, height, mode=mode, z_min=z_min)

    # 输入: pcd(np.ndarray), frame_idx(int), mode(str)；输出: 裁剪后的点云
    def _clip_pcd_by_visibility(self, pcd: np.ndarray, frame_idx: int, mode: str):
        return pcd_pipeline.clip_pcd_by_visibility(
            pcd,
            frame_idx,
            get_visibility_cameras=self._get_visibility_cameras,
            get_camera_params=self._get_camera_params,
            mode=mode,
        )

    @staticmethod
    # 输入: pcd(np.ndarray), target_n(int)；输出: 重采样点云
    def _resample_pcd_random(pcd: np.ndarray, target_n: int):
        return pcd_pipeline.resample_pcd_random(pcd, target_n)

    @staticmethod
    # 输入: xyz(np.ndarray), k(int), use_cuda(bool), random_start(bool)；输出: FPS 采样索引
    def _fps_indices_torch(xyz: np.ndarray, k: int, use_cuda: bool = True, random_start: bool = True):
        return pcd_pipeline.fps_indices_torch(xyz, k, use_cuda=use_cuda, random_start=random_start)

    # 输入: pcd(np.ndarray), target_n(int)；输出: 重采样点云
    def _resample_pcd(self, pcd: np.ndarray, target_n: int, **kwargs):
        return pcd_pipeline.resample_pcd(
            pcd,
            target_n,
            mode=str(getattr(self, 'pcd_sampling', 'fps')).lower(),
            fps_use_cuda=bool(getattr(self, 'pcd_fps_use_cuda', True)),
            fps_random_start=bool(getattr(self, 'pcd_fps_random_start', True)),
            **kwargs,
        )

    # 输入: pcd(np.ndarray), frame_idx(int)；输出: 裁剪并重采样后的点云
    def _post_clip_and_resample(self, pcd: np.ndarray, frame_idx: int):
        if not getattr(self, 'enable_visibility_clipping', False):
            return pcd
        clipped = self._clip_pcd_by_visibility(pcd, frame_idx, mode='frustum')

        if bool(getattr(self, 'pcd_crop', False)) and clipped is not None and clipped.size != 0:
            try:
                bb = np.asarray(getattr(self, 'pcd_crop_bbox', None), dtype=np.float32)
                if bb is not None and bb.shape == (2, 3):
                    mn = bb[0].astype(np.float32)
                    mx = bb[1].astype(np.float32)
                    xyz = clipped[:, :3].astype(np.float32)
                    inside = np.all((xyz >= mn) & (xyz <= mx), axis=1)
                    clipped = clipped[inside]
            except Exception:
                pass

        if not bool(getattr(self, 'post_merge_resample_enabled', True)):
            return clipped

        return pcd_pipeline.resample_pcd(
            clipped,
            int(getattr(self, '_pcd_num', 2048)),
            mode=str(getattr(self, 'pcd_sampling', 'fps')).lower(),
            fps_use_cuda=bool(getattr(self, 'pcd_fps_use_cuda', True)),
            fps_random_start=bool(getattr(self, 'pcd_fps_random_start', True)),
        )

    def generate_trans_vectors(self, trans_range, n_demos, mode="random"):
        """
        生成平移向量数组。

        Args:
            trans_range: (2, 3) [[x_min, y_min, z_min], [x_max, y_max, z_max]]
            n_demos: int 生成的数量
            mode: str "random" 或 "grid"

        Returns:
            np.ndarray: (n_demos, 3) 平移向量

        Raises:
            ValueError: 如果 grid 模式下 n_demos 不是完全平方数
        """
        x_min, x_max, y_min, y_max = trans_range[0][0], trans_range[1][0], trans_range[0][1], trans_range[1][1]

        if mode == "grid":
            n_side = int(np.sqrt(n_demos))
            if n_side ** 2 != n_demos:
                raise ValueError("grid 模式下 n_demos 必须是完全平方数")
            x_values = [x_min + i / (n_side - 1) * (x_max - x_min) for i in range(n_side)]
            y_values = [y_min + i / (n_side - 1) * (y_max - y_min) for i in range(n_side)]
            xyz = [(x, y, 0) for x in x_values for y in y_values]
            return np.array(xyz)
        elif mode == "random":
            xyz = [(np.random.random() * (x_max - x_min) + x_min,
                    np.random.random() * (y_max - y_min) + y_min,
                    0) for _ in range(n_demos)]
            return np.array(xyz)
        else:
            raise NotImplementedError(f"不支持的 mode: {mode}")

    # 输入: offsets, trans_range, n_demos(int), mode(str)；输出: 平移向量数组 (n_total, 3)
    def generate_offset_trans_vectors(self, offsets, trans_range, n_demos, mode="grid"):
        """
        For each point (translation vector) generate n_demos in trans_range.
        points_pos: (2, n_points)
            [[x1, x2, ..., xn], [y1, y2, ..., yn]]
        # NOTE: Small-range offsets are used in the experiments in our paper. However, we later found it is
            in many times unnecessary, if we add random jitter augmentations to the point clouds when training the policy.
        """
        trans_vectors = []

        for x_offset, y_offset in zip(offsets[0], offsets[1]):
            trans_range_offset = copy.deepcopy(trans_range)
            trans_range_offset[0][0] += x_offset
            trans_range_offset[1][0] += x_offset
            trans_range_offset[0][1] += y_offset
            trans_range_offset[1][1] += y_offset
            trans_vector = self.generate_trans_vectors(trans_range_offset, n_demos, mode)
            trans_vectors.append(trans_vector)

        return np.concatenate(trans_vectors, axis=0)

    # 输入: pcd, demo_idx(int), object_or_target(str), frame_idx(int), cam_name(str|None)；输出: 目标点云
    def get_objects_pcd_from_sam_mask(self, pcd, demo_idx, object_or_target="object", frame_idx: int = 0, cam_name: str = None):
        return demo_helpers.get_objects_pcd_from_sam_mask(
            self, pcd, demo_idx, object_or_target=object_or_target, frame_idx=frame_idx, cam_name=cam_name
        )

    # 输入: None；输出: None（生成 demo）
    def generate_demo(self):
        entrypoint = resolve_generate_demo_entrypoint(self)
        return entrypoint(self, self.n_gen_per_source, render_video=self.render_video, gen_mode=self.gen_mode)

    # 输入: generated_episodes, save_dir(str)；输出: None/保存结果
    def save_episodes(self, generated_episodes, save_dir):
        return hdf5_io.save_episodes(self, generated_episodes, save_dir)

    @staticmethod
    # 输入: point_clouds, output_file(str), fps(int)；输出: None/视频文件
    def point_cloud_to_video(point_clouds, output_file, fps=15, *args, **kwargs):
        return pcd_utils.point_cloud_to_video(point_clouds, output_file, fps=fps, *args, **kwargs)

    @staticmethod
    # 输入: pcd, bbox_list；输出: 分割后的点云列表
    def pcd_divide(pcd, bbox_list):
        return pcd_utils.pcd_divide(pcd, bbox_list)

    @staticmethod
    # 输入: pcd, trans_vec；输出: 平移后的点云
    def pcd_translate(pcd, trans_vec):
        return pcd_utils.pcd_translate(pcd, trans_vec)

    @staticmethod
    # 输入: source_demo, trans_vec, start_frame, state_xyz_start, arm_split_*；输出: 平移后的 demo
    def translate_all_frames(
        source_demo,
        trans_vec,
        start_frame=0,
        *,
        state_xyz_start: int = 0,
        arm_split_enabled: bool = False,
        arm_split_axis: str = 'x',
        arm_split_value: float = -0.05,
        arm_split_left_is_less: bool = True,
    ):
        return pcd_utils.translate_all_frames(
            source_demo,
            trans_vec,
            start_frame=start_frame,
            state_xyz_start=state_xyz_start,
            arm_split_enabled=arm_split_enabled,
            arm_split_axis=arm_split_axis,
            arm_split_value=arm_split_value,
            arm_split_left_is_less=arm_split_left_is_less,
        )

    @staticmethod
    # 输入: pcd1, pcd2；输出: Chamfer 距离
    def chamfer_distance(pcd1, pcd2):
        return pcd_utils.chamfer_distance(pcd1, pcd2)

    @staticmethod
    # 输入: target_point, point_cloud；输出: 平均距离
    def average_distance_to_point_cloud(target_point, point_cloud):
        return pcd_utils.average_distance_to_point_cloud(target_point, point_cloud)

    @staticmethod
    # 输入: pcd, relax(bool)；输出: bbox
    def pcd_bbox(pcd, relax=True):
        return pcd_utils.pcd_bbox(pcd, relax=relax)
