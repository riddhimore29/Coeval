from .datasets import synthetic as synthetic
from .estimate import Fit as Fit
from .estimate import fit as fit
from .exceptions import CoevalError as CoevalError
from .exceptions import ConvergenceError as ConvergenceError
from .exceptions import DuplicateDateError as DuplicateDateError
from .exceptions import InsufficientOverlapError as InsufficientOverlapError
from .exceptions import InvalidPanelError as InvalidPanelError
from .exceptions import NonMonotonePatternError as NonMonotonePatternError
from .exceptions import NoOverlapError as NoOverlapError
from .exceptions import NumericalStabilityError as NumericalStabilityError
from .panel import Audit as Audit
from .panel import audit as audit

__version__ = "0.1.0.dev0"
from ._core.complete import Completion as Completion
from .compare import compare as compare
from .exceptions import InvalidWeightsError as InvalidWeightsError
from .risk import Risk as Risk
