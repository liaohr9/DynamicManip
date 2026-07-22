import cv2
import numpy as np
import os
import subprocess
import pickle
import pdb
import shutil
import sys


def _build_system_ffmpeg_env() -> dict:
    env = os.environ.copy()

    # Prefer system libraries for ffmpeg to avoid conda/libffi conflicts.
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)

    return env


def _resolve_ffmpeg_bin() -> str:
    env_ffmpeg = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
    if os.path.isfile(env_ffmpeg) and os.access(env_ffmpeg, os.X_OK):
        return env_ffmpeg

    for candidate in ("/usr/bin/ffmpeg", "/bin/ffmpeg"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin

    raise FileNotFoundError("ffmpeg executable not found in system paths or current Python environment.")


def images_to_video(imgs: np.ndarray, out_path: str, fps: float = 30.0, is_rgb: bool = True) -> None:
    if (not isinstance(imgs, np.ndarray) or imgs.ndim != 4 or imgs.shape[3] not in (3, 4)):
        raise ValueError("imgs must be a numpy.ndarray of shape (N, H, W, C), with C equal to 3 or 4.")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n_frames, H, W, C = imgs.shape
    ffmpeg_bin = _resolve_ffmpeg_bin()
    ffmpeg_env = _build_system_ffmpeg_env()
    if C == 3:
        pixel_format = "rgb24" if is_rgb else "bgr24"
    else:
        pixel_format = "rgba"
    ffmpeg = subprocess.Popen(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            pixel_format,
            "-video_size",
            f"{W}x{H}",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-vcodec",
            "libx264",
            "-crf",
            "23",
            f"{out_path}",
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=ffmpeg_env,
    )
    try:
        _, stderr = ffmpeg.communicate(input=imgs.tobytes())
    except BrokenPipeError:
        stderr = b""
        if ffmpeg.stderr is not None:
            try:
                stderr = ffmpeg.stderr.read()
            except Exception:
                pass
        raise IOError(
            f"ffmpeg pipe closed unexpectedly while writing video to {out_path}. "
            f"stderr: {stderr.decode('utf-8', errors='replace').strip()}"
        )

    if ffmpeg.returncode != 0:
        raise IOError(
            f"ffmpeg failed while writing video to {out_path}. "
            f"stderr: {stderr.decode('utf-8', errors='replace').strip()}"
        )

    print(
        f"🎬 Video is saved to `{out_path}`, containing [94m{n_frames}[0m frames at {W}×{H} resolution and {fps} FPS."
    )
