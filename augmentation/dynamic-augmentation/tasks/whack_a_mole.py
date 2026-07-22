"""Named task entrypoints for isolated WAM dynamic generation variants."""

from utils.augment.wam_modular_mesh import (
    WamModularMeshTaskAdapter,
    build_request_batch as build_modular_mesh_request_batch,
    resample_request as resample_modular_mesh_request,
)
from utils.demo import generation_orchestrator, task_adapter


MESH_MODULAR_TASK_ENTRYPOINTS = {
    "whack_a_mole_modular_mesh",
    "whack-a-mole-modular-mesh",
    "wam_modular_mesh",
    "wam-modular-mesh",
}


def whack_a_mole_modular_mesh_augment(ctx, n_demos, render_video=False, gen_mode="random"):
    del gen_mode
    adapter = WamModularMeshTaskAdapter(
        ctx,
        config=task_adapter.build_task_adapter_config(ctx),
        ops=task_adapter.build_task_adapter_ops(ctx),
    )
    handling_state = generation_orchestrator.build_handling_state(
        ctx,
        n_demos=n_demos,
    )
    generation_orchestrator.run_source_episode_requests(
        ctx,
        adapter=adapter,
        handling_state=handling_state,
        request_batch_factory=lambda parsed, source_demo_idx: build_modular_mesh_request_batch(parsed, source_demo_idx, n_demos),
        retry_request_factory=lambda base_request, source_demo_idx: resample_modular_mesh_request(ctx, source_demo_idx, base_request),
        render_video=render_video,
    )
    generation_orchestrator.persist_handling_state(
        ctx,
        handling_state=handling_state,
    )


__all__ = [
    "MESH_MODULAR_TASK_ENTRYPOINTS",
    "whack_a_mole_modular_mesh_augment",
]
