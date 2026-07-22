# Third-party notices

DynamicManip combines code adapted from the following projects. Their original licenses and notices remain applicable to their respective portions.

## RoboTwin-compatible environment and base integration

- Source revision: `DynamicManip-Refactored-Env@2340a34794bf51421aa0c9309b2e27d30a5d2127`
- Upstream: `git@github.com:Rain-Shuoyu/DynamicManip-Refactored-Env.git`
- License: MIT, retained as the repository root `LICENSE`

## 3D Diffusion Policy (DP3)

- Upstream: <https://github.com/YanjieZe/3D-Diffusion-Policy>
- License: MIT
- Copyright: Copyright (c) 2024 Yanjie Ze
- Retained license: `policy/Dynamic_Aware_DP3/3D-Diffusion-Policy/LICENSE`

DynamicManip's stage-aware and Taylor-inference changes are project modifications layered on this implementation.

## DynamicAug

- Source revision: `DynamicAug@768066f5faa3274c07b44f1e0d4c0f2a196b9cf2`
- License: MIT
- Copyright: Copyright (c) 2025 Zhengrong Xue
- Retained license: `augmentation/LICENSE`

The public repository contains the maintained whack-a-mole augmentation path. Experimental private presets, internal notes, and machine-specific configurations are intentionally excluded.

## Binary robot/object assets

Robot meshes, object meshes, textures, URDFs, and other runtime assets are not distributed in this source repository. The root MIT license does not grant rights to third-party binary assets. Users must obtain those assets from sources they are authorized to use and import them locally with `scripts/prepare_assets.sh`. See `docs/ASSETS.md`.
