# Installation

The validated GPU runtime uses Ubuntu Linux, Python 3.10, an NVIDIA RTX 5090, CUDA 13.0, Torch `2.12.1+cu130`, torchvision `0.27.1+cu130`, PyTorch3D `0.7.8`, cuRobo `0.7.8.post1.dev0`, and SAPIEN `3.0.0b1`.

CUDA, Torch, PyTorch3D, and cuRobo are ABI- and GPU-architecture-sensitive. Install versions appropriate for your NVIDIA driver and GPU first; do not allow a generic requirements install to replace a working Torch build.

## 1. Create the Python environment

```bash
conda env create -f environment.yml
conda activate dynamicmanip
```

## 2. Install the GPU stack

Install a CUDA-enabled Torch build supported by your machine, followed by matching builds of:

- [PyTorch3D](https://github.com/facebookresearch/pytorch3d)
- [cuRobo](https://github.com/NVlabs/curobo)

For the validated Blackwell setup, verify:

```bash
python - <<'PY'
import torch
import pytorch3d
import curobo

print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
print("pytorch3d", pytorch3d.__version__)
print("curobo", getattr(curobo, "__version__", "unknown"))
PY
```

## 3. Install project dependencies

```bash
python -m pip install -r requirements-runtime.txt
python -m pip install -r requirements-dynamic-aware.txt
python -m pip install -e augmentation
```

## 4. Prepare external assets

Follow [ASSETS.md](ASSETS.md). Assets are deliberately not part of the public source history.

## 5. Verify

```bash
export PYTHON_BIN="$(command -v python)"
bash scripts/verify_release.sh
bash scripts/verify_integration.sh
```

`verify_release.sh` checks the source-only publication surface. `verify_integration.sh` additionally requires the locally imported assets and the full robotics runtime.
