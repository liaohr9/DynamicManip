# Source provenance

This integrated tree was assembled from three local source repositories on 2026-07-13:

| Component | Source revision | Integration |
| --- | --- | --- |
| Environment and DP3 base | `DynamicManip-Refactored-Env@2340a34794bf51421aa0c9309b2e27d30a5d2127` | Repository root and canonical runtime |
| Dynamic-aware inference prototype | `LoopBreaker@ed52afe8e80fde294d42ed8dd5e113170d578fe4` | Stage/Taylor behavior reimplemented as a small opt-in DP3 extension |
| DynamicAug | `DynamicAug@768066f5faa3274c07b44f1e0d4c0f2a196b9cf2` | Maintained whack-a-mole runtime subset under `augmentation/`; private presets, internal notes, and assets are excluded |

The original three working trees were not modified by the integration. DynamicAug retains its own copyright and MIT license in `augmentation/LICENSE`. The upstream DP3 MIT license is retained beside the vendored policy source. See `THIRD_PARTY_NOTICES.md`.

Robot/object binary assets are not part of this source release. Users import authorized local copies with `scripts/prepare_assets.sh`.
