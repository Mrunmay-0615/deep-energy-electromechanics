from dem_electromech.problems.analytical import (
    gent_cube_stretch,
    gent_cube_voltage,
    neohookean_pull_in_critical,
    neohookean_slab_stretch,
    neohookean_slab_voltage,
)
from dem_electromech.problems.registry import (
    EvaluationOutput,
    build_trial_function,
    default_config,
    evaluate_solution,
    list_problems,
)

__all__ = [
    "gent_cube_voltage",
    "gent_cube_stretch",
    "neohookean_slab_voltage",
    "neohookean_slab_stretch",
    "neohookean_pull_in_critical",
    "EvaluationOutput",
    "build_trial_function",
    "default_config",
    "evaluate_solution",
    "list_problems",
]
