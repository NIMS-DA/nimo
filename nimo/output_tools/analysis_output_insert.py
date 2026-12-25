"""Insert measured properties by matching the descriptors of existing candidates."""

from math import isfinite
from numbers import Integral

from ._objective_io import ObjectiveWriter


class Insert(ObjectiveWriter):
    """Match measurements to existing candidates by rounded numeric descriptors."""
    def __init__(self, input_file, output_file, num_objectives, ndigits=None,
                 objective_indices=None, overwrite=True):
        super().__init__(input_file, output_file, num_objectives, objective_indices, overwrite)
        self.ndigits = 5 if ndigits is None else ndigits
        if isinstance(self.ndigits, bool) or not isinstance(self.ndigits, Integral):
            raise ValueError("ndigits must be an integer.")

    def _key(self, descriptors):
        try:
            values = tuple(float(v) for v in descriptors)
        except (ValueError, TypeError) as exc:
            raise ValueError("Matching requires numeric descriptors.") from exc
        if not all(map(isfinite, values)):
            raise ValueError("Matching requires finite descriptors.")
        return tuple(round(v, self.ndigits) for v in values)

    def measurements(self, source, candidates, start):
        """Use rounding for lookup only, preserving original descriptor precision."""
        if len(source[0]) != start + len(self.indices):
            raise ValueError(f"Expected {start} descriptors and {len(self.indices)} measurements.")
        lookup = {}
        for action, row in enumerate(candidates[1:]):
            key = self._key(row[:start])
            lookup[key] = action if key not in lookup else None
        for row in source[1:]:
            key = self._key(row[:start])
            if key not in lookup:
                raise ValueError(f"No candidate matches descriptors {row[:start]}.")
            if lookup[key] is None:
                raise ValueError(f"Multiple candidates match {key}. Increase ndigits or use output_update.")
            yield lookup[key], row[start:]
