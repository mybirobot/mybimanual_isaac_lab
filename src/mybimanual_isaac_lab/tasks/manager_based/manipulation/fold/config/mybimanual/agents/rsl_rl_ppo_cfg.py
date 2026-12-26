# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from isaaclab_tasks.core.lift.config.franka_soft.agents.rsl_rl_ppo_cfg import FrankaClothPPORunnerCfg

from mybimanual_isaac_lab.tasks.manager_based.manipulation.symmetry import mirror_left_right


@configclass
class MybimanualTowelFoldPPORunnerCfg(FrankaClothPPORunnerCfg):
    """The PPO of ``Isaac-Lift-Cloth-Franka``. Every rollout also trains the policy on its left-right mirror, as in the
    other two-arm tasks."""

    experiment_name = "mybimanual_fold_towel"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=mirror_left_right
        )
