import pickle, os
import numpy as np
import pdb
from copy import deepcopy
import zarr
import shutil
import argparse
import yaml
import cv2
import h5py
import json


EXPECTED_POINTCLOUD_CHANNELS = 6


def validate_pointcloud_array(pointcloud, dataset_path, frame_idx):
    if not isinstance(pointcloud, np.ndarray):
        raise ValueError(
            f"Invalid pointcloud at {dataset_path} frame {frame_idx}: "
            f"expected numpy.ndarray, got {type(pointcloud).__name__}"
        )
    if pointcloud.ndim != 2:
        raise ValueError(
            f"Invalid pointcloud at {dataset_path} frame {frame_idx}: "
            f"expected 2D array, got shape {getattr(pointcloud, 'shape', None)}"
        )
    if pointcloud.shape[-1] != EXPECTED_POINTCLOUD_CHANNELS:
        raise ValueError(
            f"Invalid pointcloud at {dataset_path} frame {frame_idx}: "
            f"expected last dim {EXPECTED_POINTCLOUD_CHANNELS}, got shape {pointcloud.shape}"
        )
    if pointcloud.shape[0] == 0:
        raise ValueError(
            f"Invalid pointcloud at {dataset_path} frame {frame_idx}: empty pointcloud with shape {pointcloud.shape}"
        )
    if not np.issubdtype(pointcloud.dtype, np.number):
        raise ValueError(
            f"Invalid pointcloud at {dataset_path} frame {frame_idx}: "
            f"expected numeric dtype, got {pointcloud.dtype}"
        )
    return pointcloud.astype(np.float32, copy=False)


def load_pointcloud(pointcloud_node):
    if isinstance(pointcloud_node, h5py.Dataset):
        return pointcloud_node[()]
    if isinstance(pointcloud_node, h5py.Group):
        return [
            pointcloud_node[key][()]
            for key in sorted(
                pointcloud_node.keys(),
                key=lambda key: int(key) if str(key).isdigit() else key,
            )
        ]
    raise ValueError(f"Unsupported /pointcloud node type: {type(pointcloud_node).__name__}")


def load_hdf5(dataset_path):
    if not os.path.isfile(dataset_path):
        print(f"Dataset does not exist at \n{dataset_path}\n")
        exit()

    with h5py.File(dataset_path, "r") as root:
        left_gripper, left_arm = (
            root["/joint_action/left_gripper"][()],
            root["/joint_action/left_arm"][()],
        )
        right_gripper, right_arm = (
            root["/joint_action/right_gripper"][()],
            root["/joint_action/right_arm"][()],
        )
        vector = root["/joint_action/vector"][()]
        pointcloud = load_pointcloud(root["/pointcloud"])

    return left_gripper, left_arm, right_gripper, right_arm, vector, pointcloud


def main():
    parser = argparse.ArgumentParser(description="Process some episodes.")
    parser.add_argument(
        "task_name",
        type=str,
        help="The name of the task (e.g., beat_block_hammer)",
    )
    parser.add_argument("task_config", type=str)
    parser.add_argument(
        "expert_data_num",
        type=int,
        help="Number of episodes to process (e.g., 50)",
    )
    args = parser.parse_args()

    task_name = args.task_name
    num = args.expert_data_num
    task_config = args.task_config

    load_dir = "../../data/" + str(task_name) + "/" + str(task_config)

    total_count = 0

    save_dir = f"./data/{task_name}-{task_config}-{num}.zarr"

    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)

    current_ep = 0

    zarr_root = zarr.group(save_dir)
    zarr_data = zarr_root.create_group("data")
    zarr_meta = zarr_root.create_group("meta")

    point_cloud_arrays = []
    episode_ends_arrays, action_arrays, state_arrays, joint_action_arrays, instruction_arrays, loop_times_arrays = (
        [], [], [], [], [], [],
    )
    instruction_arrays = []
    is_rt = False
    skipped_episodes = []
    try:
        ############ Load loop times ############
        loop_times_path = os.path.join(load_dir, "loop_times.txt")
        with open(loop_times_path, "r") as f_loop:
            # 一行，空格分隔
            loop_times_list = f_loop.readline().strip().split(" ")

        ############ Load loop times ############
        loop_times_path = os.path.join(load_dir, "loop_times.txt")
        with open(loop_times_path, "r") as f_loop:
            # 一行，空格分隔
            loop_times_list = f_loop.readline().strip().split(" ")
    except Exception as e:
        print("No loop_times.txt found，原生RoboTwin.")
        is_rt = True

    while current_ep < num:
        print(f"processing episode: {current_ep + 1} / {num}", end="\r")

        # Load instruction data
        desc_type = "seen"
        instruction_data_path = os.path.join(load_dir, "instructions", f"episode{current_ep}.json")
        with open(instruction_data_path, "r") as f_instr:
            instruction_dict = json.load(f_instr)
        instructions = instruction_dict[desc_type]

        try:
            # read loop times
            if not is_rt:
                loop_time = int(loop_times_list[current_ep])

            load_path = os.path.join(load_dir, f"data/episode{current_ep}.hdf5")
            (
                left_gripper_all,
                left_arm_all,
                right_gripper_all,
                right_arm_all,
                vector_all,
                pointcloud_all,
            ) = load_hdf5(load_path)

            pointcloud_frame_count = len(pointcloud_all)
            if pointcloud_frame_count != left_gripper_all.shape[0]:
                raise ValueError(
                    f"Frame count mismatch in {load_path}: "
                    f"joint_action has {left_gripper_all.shape[0]} frames, "
                    f"pointcloud has {pointcloud_frame_count} frames"
                )

            expected_point_count = None
            episode_point_cloud_arrays = []
            episode_state_arrays = []
            episode_joint_action_arrays = []
            episode_instruction_arrays = []
            episode_loop_times_arrays = []

            for j in range(0, left_gripper_all.shape[0]):
                pointcloud = validate_pointcloud_array(pointcloud_all[j], load_path, j)
                if expected_point_count is None:
                    expected_point_count = pointcloud.shape[0]
                elif pointcloud.shape[0] != expected_point_count:
                    raise ValueError(
                        f"Inconsistent point count in {load_path}: frame 0 has {expected_point_count}, "
                        f"frame {j} has {pointcloud.shape[0]}"
                    )
                joint_state = vector_all[j]

                if j != left_gripper_all.shape[0] - 1:
                    episode_point_cloud_arrays.append(pointcloud)
                    episode_state_arrays.append(joint_state)
                    episode_instruction_arrays.append(instructions)
                    if not is_rt:
                        episode_loop_times_arrays.append(loop_time)
                if j != 0:
                    episode_joint_action_arrays.append(joint_state)

            point_cloud_arrays.extend(episode_point_cloud_arrays)
            state_arrays.extend(episode_state_arrays)
            joint_action_arrays.extend(episode_joint_action_arrays)
            instruction_arrays.extend(episode_instruction_arrays)
            if not is_rt:
                loop_times_arrays.extend(episode_loop_times_arrays)

            total_count += left_gripper_all.shape[0] - 1
            episode_ends_arrays.append(total_count)
        except Exception as e:
            skipped_episodes.append(current_ep)
            print(
                f"\nSkipping episode {current_ep}: {type(e).__name__}: {e}"
            )

        current_ep += 1

    print()
    print(f"Skipped {len(skipped_episodes)} episode(s): {skipped_episodes}")
    try:
        if len(point_cloud_arrays) == 0:
            raise ValueError("No valid episodes left after skipping invalid pointcloud episodes.")

        episode_ends_arrays = np.array(episode_ends_arrays)
        state_arrays = np.array(state_arrays)
        point_cloud_arrays = np.stack(point_cloud_arrays, axis=0).astype(np.float32, copy=False)
        joint_action_arrays = np.array(joint_action_arrays)
        instruction_arrays = np.array(instruction_arrays)

        compressor = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)
        state_chunk_size = (100, state_arrays.shape[1])
        joint_chunk_size = (100, joint_action_arrays.shape[1])
        point_cloud_chunk_size = (100, point_cloud_arrays.shape[1], point_cloud_arrays.shape[2])
        instruction_chunk_size = (100,)
        if not is_rt:
            loop_times_chunk_size = (100,)
        zarr_data.create_dataset(
            "point_cloud",
            data=point_cloud_arrays,
            chunks=point_cloud_chunk_size,
            overwrite=True,
            compressor=compressor,
        )
        zarr_data.create_dataset(
            "state",
            data=state_arrays,
            chunks=state_chunk_size,
            dtype="float32",
            overwrite=True,
            compressor=compressor,
        )
        zarr_data.create_dataset(
            "action",
            data=joint_action_arrays,
            chunks=joint_chunk_size,
            dtype="float32",
            overwrite=True,
            compressor=compressor,
        )
        zarr_data.create_dataset(
            "instruction",
            data=instruction_arrays,
            chunks=instruction_chunk_size,
            dtype=object,
            object_codec=zarr.codecs.JSON(),
            overwrite=True,
        )
        if not is_rt:
            loop_times_arrays = np.array(loop_times_arrays)
            zarr_data.create_dataset(
                "loop_times",
                data=loop_times_arrays,
                chunks=loop_times_chunk_size,
                dtype="int64",
                overwrite=True,
                compressor=compressor,
            )
        zarr_meta.create_dataset(
            "episode_ends",
            data=episode_ends_arrays,
            dtype="int64",
            overwrite=True,
            compressor=compressor,
        )
    except ZeroDivisionError as e:
        print("If you get a `ZeroDivisionError: division by zero`, check that `data/pointcloud` in the task config is set to true.")
        raise
    except Exception as e:
        print(f"An unexpected error occurred ({type(e).__name__}): {e}")
        raise

if __name__ == "__main__":
    main()
