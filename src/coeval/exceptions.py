"""Domain errors and warning categories."""


class CoevalError(ValueError): ...


class InvalidPanelError(CoevalError): ...


class DuplicateDateError(InvalidPanelError): ...


class NoOverlapError(InvalidPanelError):
    def __init__(self, pairs: tuple[tuple[str, str], ...]):
        self.pairs = pairs
        super().__init__(f"No observations in common for {pairs}")


class InsufficientOverlapError(InvalidPanelError):
    def __init__(self, required: int, available: int):
        self.required, self.available = required, available
        super().__init__(
            f"Need at least {required} overlapping observations, found {available}"
        )


class NonMonotonePatternError(InvalidPanelError): ...


class ConvergenceError(CoevalError): ...


class NumericalStabilityError(CoevalError): ...


class CoevalWarning(UserWarning): ...


class ShortHistoryWarning(CoevalWarning): ...


class StaleReturnsWarning(CoevalWarning): ...


class IllConditionedCovarianceWarning(CoevalWarning): ...


class MissingDataAssumptionWarning(CoevalWarning): ...


class InvalidWeightsError(CoevalError): ...
