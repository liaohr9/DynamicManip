"""任务对象壳。

当前目标不是取代现有 TaskAdapter，而是先给任务语义一个正式壳：
- TaskEntity 只表达任务构成与语义对象
- 旧 adapter 仍然负责兼容现有主链
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Sequence

from .camera_entity import BaseCameraEntity
from .object_entity import BaseObjectEntity

if TYPE_CHECKING:
    from ._base_task import BaseTaskAdapter, EpisodeDraft, ValidationReport
    from .scene_controller import BaseSceneController


@dataclass(frozen=True)
class TaskStageSpec:
    name: str
    kind: str
    start_frame: int | None = None
    end_frame: int | None = None
    loop_index: int | None = None
    role_bindings: dict[str, str] | None = None
    meta: dict[str, Any] | None = None


@dataclass(frozen=True)
class TaskStageGraph:
    """任务阶段图。

    任务差异在这里表达：WAM 可以是 loop，BBHL 可以是四阶段，真机传送带可以是
    replay window chain；下游不应该再假设所有任务都是固定四阶段模板。
    """

    stages: tuple[TaskStageSpec, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [str(stage.name) for stage in self.stages]
        duplicate_names = sorted({name for name in names if names.count(name) > 1})
        if duplicate_names:
            raise ValueError(f'TaskStageGraph 阶段名必须唯一，重复项: {duplicate_names}')

    @classmethod
    def from_specs(
        cls,
        specs: Sequence[TaskStageSpec],
        *,
        meta: dict[str, Any] | None = None,
    ) -> "TaskStageGraph":
        return cls(stages=tuple(specs), meta=dict(meta or {}))

    def stage_names(self) -> tuple[str, ...]:
        return tuple(str(stage.name) for stage in self.stages)

    def stage(self, name: str) -> TaskStageSpec | None:
        resolved_name = str(name)
        for stage in self.stages:
            if str(stage.name) == resolved_name:
                return stage
        return None

    def stages_by_kind(self, kind: str) -> tuple[TaskStageSpec, ...]:
        resolved_kind = str(kind)
        return tuple(stage for stage in self.stages if str(stage.kind) == resolved_kind)

    def summary(self) -> dict[str, Any]:
        return {
            'stage_names': list(self.stage_names()),
            'stage_count': int(len(self.stages)),
            'stages': [
                {
                    'name': str(stage.name),
                    'kind': str(stage.kind),
                    'start_frame': stage.start_frame,
                    'end_frame': stage.end_frame,
                    'loop_index': stage.loop_index,
                    'role_bindings': None if stage.role_bindings is None else {str(k): str(v) for k, v in stage.role_bindings.items()},
                    'meta': dict(stage.meta or {}),
                }
                for stage in self.stages
            ],
            'meta': dict(self.meta),
        }


class BaseTaskEntity(ABC):
    @abstractmethod
    def task_name(self) -> str:
        ...

    @abstractmethod
    def build_objects(self) -> Sequence[BaseObjectEntity]:
        ...

    @abstractmethod
    def build_robots(self) -> Sequence[Any]:
        ...

    @abstractmethod
    def build_cameras(self) -> Sequence[BaseCameraEntity]:
        ...

    @abstractmethod
    def build_stage_specs(self) -> Sequence[TaskStageSpec]:
        ...

    def build_stage_graph(self) -> TaskStageGraph:
        return TaskStageGraph.from_specs(
            self.build_stage_specs(),
            meta={
                'task_name': self.task_name(),
                'source': 'BaseTaskEntity.build_stage_graph',
            },
        )

    @abstractmethod
    def bind_scene(self, scene: BaseSceneController) -> None:
        ...


@dataclass
class TaskAdapterBackedTaskEntity(BaseTaskEntity):
    """用现有 TaskAdapter 包出的第一层任务实体壳。

    这个壳不试图替换 adapter 的 build/validate 主链，只先把：
    - 任务名
    - 对象清单
    - 阶段定义
    - scene 绑定入口

    从“隐含在 adapter 周边”收成显式任务实体，方便后续把 Runner/Adapter
    真正降为兼容层。
    """

    name: str
    objects: Sequence[BaseObjectEntity] = ()
    robots: Sequence[Any] = ()
    cameras: Sequence[BaseCameraEntity] = ()
    stage_specs: Sequence[TaskStageSpec] = ()
    meta: dict[str, Any] = field(default_factory=dict)
    scene_bind_callback: Callable[[BaseSceneController], None] | None = None

    @classmethod
    def from_adapter(
        cls,
        adapter: "BaseTaskAdapter",
        *,
        name: str | None = None,
        objects: Sequence[BaseObjectEntity] = (),
        robots: Sequence[Any] = (),
        cameras: Sequence[BaseCameraEntity] = (),
        stage_specs: Sequence[TaskStageSpec] = (),
        scene_bind_callback: Callable[[BaseSceneController], None] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> "TaskAdapterBackedTaskEntity":
        resolved_name = str(name or getattr(adapter, 'task_name', type(adapter).__name__))
        return cls(
            name=resolved_name,
            objects=tuple(objects),
            robots=tuple(robots),
            cameras=tuple(cameras),
            stage_specs=tuple(stage_specs),
            scene_bind_callback=scene_bind_callback,
            meta={
                'source': 'task_adapter_backed_task_entity',
                'adapter_class': str(type(adapter).__name__),
                **dict(meta or {}),
            },
        )

    def task_name(self) -> str:
        return str(self.name)

    def build_objects(self) -> Sequence[BaseObjectEntity]:
        return tuple(self.objects)

    def build_robots(self) -> Sequence[Any]:
        return tuple(self.robots)

    def build_cameras(self) -> Sequence[BaseCameraEntity]:
        return tuple(self.cameras)

    def build_stage_specs(self) -> Sequence[TaskStageSpec]:
        return tuple(self.stage_specs)

    def bind_scene(self, scene: BaseSceneController) -> None:
        for obj in self.build_objects():
            scene.add_object(obj)
        for robot in self.build_robots():
            scene.add_robot(robot)
        for camera in self.build_cameras():
            scene.add_camera(camera)
        if self.scene_bind_callback is not None:
            self.scene_bind_callback(scene)


@dataclass
class TaskAdapterRunner:
    """把 TaskEntity 接回旧 adapter 主链的兼容 runner。

    设计目标：
    - TaskEntity 负责表达任务构成和阶段语义
    - Runner 负责把任务实体接回 parse/build/validate 的旧流程
    - 先不改 generation_orchestrator / finalization 的消费口径
    """

    adapter: "BaseTaskAdapter"
    task_entity: BaseTaskEntity | None = None

    def resolve_task_entity(self) -> BaseTaskEntity:
        if self.task_entity is None:
            builder = getattr(self.adapter, 'build_task_entity', None)
            if callable(builder):
                self.task_entity = builder()
            else:
                self.task_entity = TaskAdapterBackedTaskEntity.from_adapter(self.adapter)
        return self.task_entity

    @property
    def task_name(self) -> str:
        return self.resolve_task_entity().task_name()

    def build_stage_specs(self) -> Sequence[TaskStageSpec]:
        return self.resolve_task_entity().build_stage_specs()

    def build_stage_graph(self) -> TaskStageGraph:
        return self.resolve_task_entity().build_stage_graph()

    def bind_scene(self, scene: BaseSceneController) -> None:
        self.resolve_task_entity().bind_scene(scene)

    def prepare_scene(self, scene: BaseSceneController) -> BaseSceneController:
        self.bind_scene(scene)
        scene.build()
        return scene

    def parse_source_demo(self, demo_idx: int):
        return self.adapter.parse_source_demo(demo_idx)

    def build_episode_draft(self, parsed_source, *args, **kwargs) -> "EpisodeDraft":
        return self.adapter.build_episode_draft(parsed_source, *args, **kwargs)

    def validate_episode(self, episode_draft: "EpisodeDraft") -> "ValidationReport":
        return self.adapter.validate_episode(episode_draft)


__all__ = [
    "BaseTaskEntity",
    "TaskStageGraph",
    "TaskStageSpec",
    "TaskAdapterBackedTaskEntity",
    "TaskAdapterRunner",
]
