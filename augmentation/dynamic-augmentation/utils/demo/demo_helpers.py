import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from termcolor import cprint


def _read_mask_image(mask_path: str):
    """读取 SAM mask 图片。

    mask 是边界输入，必须使用稳定的图像读取路径；优先用 PIL 避免某些环境里
    imageio 把 `.jpg` 误交给 pyav 插件，导致视频容器属性兼容问题。
    """
    try:
        with Image.open(mask_path) as img:
            return np.asarray(img.convert('L'))
    except Exception:
        return imageio.imread(mask_path)


def _jsonable_mask_demo_idx(value):
    try:
        return int(value)
    except Exception:
        return str(value)


def _assert_mask_role_available(ctx, role_name: str) -> str:
    role = str(role_name)
    mask_names = dict(getattr(ctx, 'mask_names', {}) or {})
    if role not in mask_names:
        known_roles = sorted(str(name) for name in mask_names.keys())
        raise AssertionError(f"Unknown mask role: {role}. Known roles: {known_roles}")
    return role


def _resolve_sam_mask_path_and_mask(ctx, demo_idx, object_or_target="object"):
    object_or_target = _assert_mask_role_available(ctx, object_or_target)
    mask_demo_idx = int(demo_idx) + int(getattr(ctx, 'mask_demo_idx_offset', 0) or 0)
    try:
        ids = getattr(ctx, 'mask_demo_ids', None)
        if ids is not None and len(ids) > int(demo_idx):
            override_mask_demo_idx = ids[int(demo_idx)]
            try:
                mask_demo_idx = int(override_mask_demo_idx)
            except Exception:
                mask_demo_idx = str(override_mask_demo_idx)
    except Exception:
        pass

    try:
        dilate_px = int(getattr(ctx, 'mask_dilate_px', {}).get(str(object_or_target), 0) or 0)
    except Exception:
        dilate_px = 0

    cache_key = (str(mask_demo_idx), str(object_or_target), int(dilate_px))
    mask = None
    if cache_key in ctx._sam_mask_cache:
        mask = ctx._sam_mask_cache[cache_key]
    else:
        mask_root = getattr(ctx, 'mask_root', None) or os.getenv('DYNAMICAUG_MASK_ROOT', None)
        if mask_root:
            mask_path = os.path.join(
                os.path.expanduser(str(mask_root)),
                str(mask_demo_idx),
                f"{ctx.mask_names[object_or_target]}.jpg",
            )
        else:
            mask_path = os.path.join(
                ctx.data_root,
                f"sam_mask/{ctx.source_name}/{mask_demo_idx}/{ctx.mask_names[object_or_target]}.jpg",
            )
        mask_img = _read_mask_image(mask_path)

        if mask_img is not None:
            mask_arr = np.asarray(mask_img)
            if mask_arr.ndim == 3:
                mask_arr = mask_arr[..., 0]
            mask = mask_arr > 128

        if mask is not None and int(dilate_px) > 0:
            mask = ctx._dilate_bool_mask(mask, int(dilate_px))
        ctx._sam_mask_cache[cache_key] = mask

    mask_root = getattr(ctx, 'mask_root', None) or os.getenv('DYNAMICAUG_MASK_ROOT', None)
    if mask_root:
        mask_path = os.path.join(
            os.path.expanduser(str(mask_root)),
            str(mask_demo_idx),
            f"{ctx.mask_names[object_or_target]}.jpg",
        )
    else:
        mask_path = os.path.join(
            ctx.data_root,
            f"sam_mask/{ctx.source_name}/{mask_demo_idx}/{ctx.mask_names[object_or_target]}.jpg",
        )

    return mask_path, mask, mask_demo_idx, int(dilate_px)


def get_sam_mask_debug_info(ctx, demo_idx, object_or_target="object"):
    mask_path, mask, mask_demo_idx, dilate_px = _resolve_sam_mask_path_and_mask(
        ctx,
        demo_idx,
        object_or_target=object_or_target,
    )
    info = {
        "mask_role": str(object_or_target),
        "mask_demo_idx": _jsonable_mask_demo_idx(mask_demo_idx),
        "mask_path": str(mask_path),
        "mask_dilate_px": int(dilate_px),
        "mask_exists": bool(mask is not None),
    }
    if mask is None:
        return info

    ys, xs = np.where(mask)
    info.update({
        "mask_shape_hw": [int(mask.shape[0]), int(mask.shape[1])],
        "mask_true_count": int(np.sum(mask)),
        "mask_xyxy": [
            int(np.min(xs)) if xs.size > 0 else None,
            int(np.min(ys)) if ys.size > 0 else None,
            int(np.max(xs)) if xs.size > 0 else None,
            int(np.max(ys)) if ys.size > 0 else None,
        ],
    })
    return info


def infer_ee_xyz_start(ctx):
    """推断 `state` 中哪一段 xyz 对应当前可控末端执行器。"""
    # 显式指定
    if getattr(ctx, 'active_arm', 'auto') == 'left':
        ctx._ee_xyz_start = 0
        return ctx._ee_xyz_start
    if getattr(ctx, 'active_arm', 'auto') == 'right':
        # 仅依赖 end_pose 维度判断
        try:
            demo0 = ctx.replay_buffer.get_episode(0)
            e = np.asarray(demo0.get('end_pose', None))
            if e is not None and e.ndim == 2 and e.shape[1] >= 10:
                ctx._ee_xyz_start = 7
            else:
                ctx._ee_xyz_start = 0
        except Exception:
            ctx._ee_xyz_start = 0
        return ctx._ee_xyz_start

    # 自动判断
    try:
        demo0 = ctx.replay_buffer.get_episode(0)
        e = np.asarray(demo0.get('end_pose', None))
    except Exception:
        e = None

    if e is None or e.ndim != 2 or e.shape[1] < 3:
        ctx._ee_xyz_start = 0
        return ctx._ee_xyz_start

    if e.shape[1] < 10:
        ctx._ee_xyz_start = 0
        return ctx._ee_xyz_start

    try:
        left_motion = float(np.mean(np.std(e[:, 0:3], axis=0)))
        right_motion = float(np.mean(np.std(e[:, 7:10], axis=0)))
        # 选择运动幅度明显更大的一侧；不明确时默认右侧
        if left_motion > right_motion * 1.2:
            ctx._ee_xyz_start = 0
        elif right_motion > left_motion * 1.2:
            ctx._ee_xyz_start = 7
        else:
            ctx._ee_xyz_start = 7
    except Exception:
        ctx._ee_xyz_start = 0
    return ctx._ee_xyz_start


def get_visibility_cameras(ctx):
    """Return a list of camera names used for visibility clipping."""
    cam = None
    try:
        cam = getattr(ctx, 'visibility_camera', None)
    except Exception:
        cam = None
    if cam is None:
        # cfg optional
        try:
            cam = getattr(ctx, 'cfg_visibility_camera', None)
        except Exception:
            cam = None
    if cam is None:
        cam = 'head_camera'

    if isinstance(cam, str) and cam.lower() in ['all', 'any']:
        cams = list(getattr(ctx, '_source_camera', {}).keys())
        return cams if cams else ['head_camera']

    return [cam] if isinstance(cam, str) else ['head_camera']


def render_point_cloud_video(ctx, point_clouds, output_path: str) -> None:
    """Render point-cloud video with the repository's common camera resolution logic."""
    cam_name = getattr(ctx, 'video_camera', None) or getattr(ctx, 'visibility_camera', None) or 'head_camera'
    if isinstance(cam_name, str) and cam_name.lower() in ['all', 'any']:
        cams = list(getattr(ctx, '_source_camera', {}).keys())
        cam_name = cams[0] if cams else 'head_camera'

    try:
        T = len(point_clouds)
        camera_params = [ctx._get_camera_params(str(cam_name), fi) for fi in range(T)]
    except Exception:
        camera_params = None
    ctx.point_cloud_to_video(point_clouds, output_path, camera_params=camera_params)


def get_objects_pcd_from_sam_mask(ctx, pcd, demo_idx, object_or_target="object", frame_idx: int = 0, cam_name: str = None):
    filtered_pcd, _keep_mask = get_objects_pcd_and_keep_mask_from_sam_mask(
        ctx,
        pcd,
        demo_idx,
        object_or_target=object_or_target,
        frame_idx=frame_idx,
        cam_name=cam_name,
    )
    return filtered_pcd


def get_objects_pcd_and_keep_mask_from_sam_mask(ctx, pcd, demo_idx, object_or_target="object", frame_idx: int = 0, cam_name: str = None):
    object_or_target = _assert_mask_role_available(ctx, object_or_target)
    mask_path, mask, mask_demo_idx, _dilate_px = _resolve_sam_mask_path_and_mask(
        ctx,
        demo_idx,
        object_or_target=object_or_target,
    )
    mask_img = None

    # Choose camera for mask projection.
    cam = cam_name
    if cam is None or str(cam).strip() == "":
        cam = getattr(ctx, 'mask_camera', None)
    if cam is None or str(cam).strip() == "":
        cam = getattr(ctx, 'visibility_camera', None) or getattr(ctx, 'video_camera', None) or 'head_camera'
    if isinstance(cam, str) and cam.lower() in ['all', 'any']:
        # mask should correspond to one specific camera; fall back to head_camera if ambiguous
        cam = 'head_camera'

    params = None
    try:
        params = ctx._get_camera_params(str(cam), int(frame_idx))
    except Exception:
        params = None

    if params is None:
        raise RuntimeError(
            f"SAM mask 投影失败：camera params 缺失。demo={demo_idx}, frame={frame_idx}, cam={cam}"
        )
    if mask is None:
        raise RuntimeError(
            f"SAM mask 缺失或读取失败。demo={demo_idx}, frame={frame_idx}, cam={cam}"
        )

    K, E, w, h = params
    filtered_pcd, keep_mask = ctx._filter_world_pcd_by_2d_mask(pcd, mask, K, E, w, h)
    # 点数占比异常时告警（帮助快速判断 mask/投影是否匹配）
    try:
        n0 = int(pcd.shape[0]) if pcd is not None else 0
        n1 = int(filtered_pcd.shape[0]) if filtered_pcd is not None else 0
        ratio = float(n1) / float(max(n0, 1))
        if ratio < 0.005 or ratio > 0.95:
            cprint(
                f"[WARN] SAM mask 过滤点数异常：{object_or_target} 保留 {n1}/{n0} ({ratio:.2%})；"
                f"demo={demo_idx}, frame={frame_idx}, cam={cam}。可能是 mask 分辨率/相机参数不匹配。",
                'yellow'
            )
    except Exception:
        pass

    # If filter removed all points, dump debug info for inspection and warn
    if filtered_pcd.size == 0:
        debug_dir = os.path.join(ctx.data_root, 'debug_masks', ctx.source_name, str(mask_demo_idx))
        os.makedirs(debug_dir, exist_ok=True)
        try:
            # save original pcd and mask for inspection
            np.save(os.path.join(debug_dir, f"{object_or_target}_pcd_original.npy"), pcd)
            # save mask image (as uint8) if available
            if mask is not None:
                imageio.imwrite(os.path.join(debug_dir, f"{object_or_target}_mask.png"), (mask.astype(np.uint8) * 255))
            else:
                # keep raw image for debugging if boolean mask missing
                imageio.imwrite(os.path.join(debug_dir, f"{object_or_target}_mask_raw.png"), mask_img)

            # save camera params used for projection
            if params is not None:
                K, E, w, h = params
                np.save(os.path.join(debug_dir, f"{object_or_target}_K.npy"), np.asarray(K))
                np.save(os.path.join(debug_dir, f"{object_or_target}_E.npy"), np.asarray(E))
                with open(os.path.join(debug_dir, f"{object_or_target}_cam_wh.txt"), 'w') as f:
                    f.write(f"cam={cam}\n")
                    f.write(f"width={w}\nheight={h}\n")
        except Exception:
            pass
        cprint(f"[WARN] Filtered {object_or_target} point cloud is empty for demo {demo_idx}. Saved debug files to {debug_dir}", 'yellow')
    return filtered_pcd, keep_mask


def parse_frames_multi_stage(ctx, pcds, demo_idx, ee_poses, distance_mode="ee2pcd", threshold_1=0.8375, threshold_2=0.3, threshold_3=0.8376):
    """
    将整段轨迹划分为以物体为中心的多个阶段，有两种方式：
      (1) 比较末端执行器与物体点云的距离
      (2) 在 `ctx.use_manual_parsing_frames = True` 时手动指定帧
    本函数实现方式 (1)。该过程是自动的，但需要调整阈值以得到干净的切分。
    由于 DynamicAug 仅需少量源演示，手动指定帧也是可行且推荐的。
    若要手动确定帧，可将平移向量置零、运行 DynamicAug 并渲染视频，查看视频左上角的 frame_idx。
    """
    assert distance_mode in ["ee2pcd", "pcd2pcd"]
    skill_1_frame = 0
    motion_2_frame = 0
    skill_2_frame = 0
    stage = 1 # 1: 到技能1，2: 到运动2，3: 到技能2
    for i in range(pcds.shape[0]):
        object_pcd = get_objects_pcd_from_sam_mask(ctx, pcds[i], demo_idx, "object", frame_idx=i)
        target_pcd = get_objects_pcd_from_sam_mask(ctx, pcds[i], demo_idx, "target", frame_idx=i)
        # [DEBUG] 输出已去除
        # ...existing code...
        if stage == 1:
            if distance_mode == "ee2pcd":
                if ctx.average_distance_to_point_cloud(ee_poses[i], object_pcd) <= threshold_1:
                    # visualizer.visualize_pointcloud(pcds[i])
                    stage = 2
                    skill_1_frame = i
                    object_origin_pcd = object_pcd
            elif distance_mode == "pcd2pcd":
                obj_bbox = ctx.pcd_bbox(object_pcd)
                tar_bbox = ctx.pcd_bbox(target_pcd)
                source_pcd = pcds[i].copy()
                _, _, ee_pcd = ctx.pcd_divide(source_pcd, [obj_bbox, tar_bbox])
                if ctx.chamfer_distance(object_pcd, ee_pcd) <= threshold_1:
                    stage = 2
                    skill_1_frame = i
                    object_origin_pcd = object_pcd

        elif stage == 2:
            if distance_mode == "ee2pcd":
                if ctx.average_distance_to_point_cloud(ee_poses[i], object_origin_pcd) >= threshold_2:
                    stage = 3
                    motion_2_frame = i
                    # visualizer.visualize_pointcloud(pcds[i])
            elif distance_mode == "pcd2pcd":
                tar_bbox = ctx.pcd_bbox(target_pcd)
                source_pcd = pcds[i].copy()
                _, ee_obj_pcd = ctx.pcd_divide(source_pcd, [tar_bbox])
                if ctx.chamfer_distance(ee_obj_pcd, object_origin_pcd) >= threshold_2:
                    stage = 3
                    motion_2_frame = i

        elif stage == 3:
            if distance_mode == "ee2pcd":
                if ctx.average_distance_to_point_cloud(ee_poses[i], target_pcd) <= threshold_3:
                    skill_2_frame = i
                    # visualizer.visualize_pointcloud(pcds[i])
                    break
            elif distance_mode == "pcd2pcd":
                tar_bbox = ctx.pcd_bbox(target_pcd)
                source_pcd = pcds[i].copy()
                _, ee_obj_pcd = ctx.pcd_divide(source_pcd, [tar_bbox])
                if ctx.chamfer_distance(ee_obj_pcd, target_pcd) <= threshold_3:
                    skill_2_frame = i
                    break
    print(f"阶段1: {skill_1_frame}，预阶段2: {motion_2_frame}，阶段2: {skill_2_frame}")
    return skill_1_frame, motion_2_frame, skill_2_frame




def parse_frames_one_stage(ctx, pcds, demo_idx, ee_poses, distance_mode="pcd2pcd", threshold_1=0.23):
    assert distance_mode in ["ee2pcd", "pcd2pcd"]
    for i in range(pcds.shape[0]):
        object_pcd = get_objects_pcd_from_sam_mask(ctx, pcds[i], demo_idx, "object", frame_idx=i)
        if distance_mode == "pcd2pcd":
            obj_bbox = ctx.pcd_bbox(object_pcd)
            source_pcd = pcds[i].copy()
            _, pcd_ee = ctx.pcd_divide(source_pcd, [obj_bbox])
            if ctx.chamfer_distance(pcd_ee, object_pcd) <= threshold_1:
                print(f"阶段开始帧: {i}")
                start_frame = i
                break
        elif distance_mode == "ee2pcd":
            if ctx.average_distance_to_point_cloud(ee_poses[i], object_pcd) <= threshold_1:
                print(f"阶段开始帧: {i}")
                start_frame = i
                break
    return start_frame


parse_frames_two_stage = parse_frames_multi_stage
