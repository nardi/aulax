"""Constrained nonlinear optimization in JAX with the augmented Lagrangian method.

The conventional import style is `import aulax as alx`.
"""

import importlib.metadata

from ._bounds import Bounds as Bounds
from ._hessian import (
    AutoHessian as AutoHessian,
    DenseHessian as DenseHessian,
    HessianStrategy as HessianStrategy,
    IdentityPreconditioner as IdentityPreconditioner,
    JacobiPreconditioner as JacobiPreconditioner,
    MatrixFreeHessian as MatrixFreeHessian,
    Preconditioner as Preconditioner,
    ProblemSparsity as ProblemSparsity,
    SparseHessian as SparseHessian,
)
from ._inner import (
    GradientStopping as GradientStopping,
    InnerStateAccess as InnerStateAccess,
    InnerStoppingRule as InnerStoppingRule,
    MinimiserStopping as MinimiserStopping,
    OptimistixStateAccess as OptimistixStateAccess,
)
from ._lbfgs import LBFGS as LBFGS
from ._minimise import minimise as minimise
from ._newton import Newton as Newton
from ._problem import (
    Constraints as Constraints,
    Evaluation as Evaluation,
    ProblemFunction as ProblemFunction,
)
from ._scaling import (
    GradientScaling as GradientScaling,
    ProblemScaling as ProblemScaling,
    Scaling as Scaling,
)
from ._solution import (
    RESULTS as RESULTS,
    Solution as Solution,
    Statistics as Statistics,
)
from ._solver import AugmentedLagrangian as AugmentedLagrangian
from ._updates import (
    AlgencanPenaltyUpdate as AlgencanPenaltyUpdate,
    GeometricToleranceSchedule as GeometricToleranceSchedule,
    MultiplierUpdate as MultiplierUpdate,
    PenaltyUpdate as PenaltyUpdate,
    SafeguardedMultiplierUpdate as SafeguardedMultiplierUpdate,
    ToleranceSchedule as ToleranceSchedule,
)


__all__ = [
    "LBFGS",
    "RESULTS",
    "AlgencanPenaltyUpdate",
    "AugmentedLagrangian",
    "AutoHessian",
    "Bounds",
    "Constraints",
    "DenseHessian",
    "Evaluation",
    "GeometricToleranceSchedule",
    "GradientScaling",
    "GradientStopping",
    "HessianStrategy",
    "IdentityPreconditioner",
    "InnerStateAccess",
    "InnerStoppingRule",
    "JacobiPreconditioner",
    "MatrixFreeHessian",
    "MinimiserStopping",
    "MultiplierUpdate",
    "Newton",
    "OptimistixStateAccess",
    "PenaltyUpdate",
    "Preconditioner",
    "ProblemFunction",
    "ProblemScaling",
    "ProblemSparsity",
    "SafeguardedMultiplierUpdate",
    "Scaling",
    "Solution",
    "SparseHessian",
    "Statistics",
    "ToleranceSchedule",
    "minimise",
]

__version__ = importlib.metadata.version("aulax")
