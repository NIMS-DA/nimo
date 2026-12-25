"""Update candidate properties by the action IDs returned by selection."""

from numbers import Integral

import numpy as np

from ._objective_io import ObjectiveWriter


class Update(ObjectiveWriter):
    """Match measurements to existing candidates by zero-based action ID."""
    def __init__(self, input_file, output_file, num_objectives, objective_values,
                 objective_indices=None, overwrite=True):
        super().__init__(input_file, output_file, num_objectives, objective_indices, overwrite)
        self.objs = objective_values

    def measurements(self, source, candidates, start):
        """Match one measurement row to each proposal, in proposal order."""
        sequences = (list, tuple, np.ndarray)
        if not isinstance(self.objs, sequences) or (
            isinstance(self.objs, np.ndarray) and self.objs.ndim not in (1, 2)
        ):
            raise ValueError("objective_values must be a sequence of measurements.")
        values = self.objs
        if not any(isinstance(v, sequences) for v in values):
            # A flat list is one experiment or a batch with one property each.
            values = [values] if len(source) == 2 else [[v] for v in values]
        if len(values) != len(source) - 1:
            raise ValueError("Provide one row of objective_values per proposal.")
        for proposal, measurements in zip(source[1:], values):
            if not isinstance(measurements, sequences) or (
                isinstance(measurements, np.ndarray) and measurements.ndim != 1
            ):
                raise ValueError("Each proposal needs a row of objective_values.")
            action = proposal[0]
            if isinstance(action, str):
                action = int(action)
            if isinstance(action, bool) or not isinstance(action, Integral):
                raise ValueError("Each action must be an integer candidate ID.")
            yield int(action), measurements
