from trinity.buffer.selector.selector import BaseSelector
from trinity.utils.registry import Registry

SELECTORS = Registry(
    "selectors",
    default_mapping={
        "sequential": "trinity.buffer.selector.selector.SequentialSelector",
        "shuffle": "trinity.buffer.selector.selector.ShuffleSelector",
        "random": "trinity.buffer.selector.selector.RandomSelector",
        "offline_easy2hard": "trinity.buffer.selector.selector.OfflineEasy2HardSelector",
        "difficulty_based": "trinity.buffer.selector.selector.DifficultyBasedSelector",
        "trajval_weighted_difficulty_based": "trinity.buffer.selector.selector.TrajValWeightedDifficultyBasedSelector",
        "traj_val_weighted": "trinity.buffer.selector.selector.TrajValSelector",
        "greso": "trinity.buffer.selector.selector.GRESOSelector",
        "trajval_weighted_greso": "trinity.buffer.selector.selector.GRESOWithTrajValSelector",
        "pre_acc_weighted_difficulty_based": "trinity.buffer.selector.selector.PreAccWeightedDifficultyBasedSelector",
        "pre_acc_weighted_greso": "trinity.buffer.selector.selector.GRESOWithPreAccValSelector",
    },
)

__all__ = [
    "BaseSelector",
    "SELECTORS",
]
