from omnigibson.scenes.scene_base import Scene
from omnigibson.tasks.task_base import BaseTask
from omnigibson.utils.python_utils import classproperty


class GarbagePickupTask(BaseTask):
    """
    Task where the robot picks up garbage objects and places them inside a bin.
    """

    def __init__(self, bin_name="trash_bin", garbage_names=None, objects_config=None, **kwargs):
        self._bin_name = bin_name
        self._garbage_names = garbage_names or []
        self._objects_config = objects_config or []
        super().__init__(**kwargs)

    def _load(self, env):
        pass

    def _create_termination_conditions(self):
        return dict()

    def _create_reward_functions(self):
        return dict()

    def _get_obs(self, env):
        return dict(), dict()

    def _load_non_low_dim_observation_space(self):
        return dict()

    @classproperty
    def valid_scene_types(cls):
        return {Scene}

    @classproperty
    def default_termination_config(cls):
        return {}

    @classproperty
    def default_reward_config(cls):
        return {}
