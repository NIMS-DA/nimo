"""Shared rules for writing experimental measurements to candidate tables."""

import csv
import os
from math import isinf, isnan
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..ai_tools._selection_io import (
    candidate_reader, check_paths, positive_count, validate_candidates, validate_objective_indices,
)


def _read(source, name):
    if isinstance(source, list):
        if not all(isinstance(row, list) for row in source):
            raise ValueError(f"{name} must be a list of rows including a header.")
        return source
    if not isinstance(source, (str, os.PathLike)):
        raise ValueError(f"{name} must be an existing CSV path or a list of rows.")
    with candidate_reader(source) as reader:
        return list(reader)


def _save(destination, rows):
    if isinstance(destination, list):
        destination[:] = rows
        return destination

    path = Path(destination).resolve()
    with path.open("rb") as stream:
        encoding = "utf-8-sig" if stream.read(3) == b"\xef\xbb\xbf" else "utf-8"
    # Write beside the original so a failed conversion cannot truncate the pool.
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, newline="", encoding=encoding, delete=False)
    try:
        with tmp:
            csv.writer(tmp).writerows(rows)
        os.chmod(tmp.name, path.stat().st_mode & 0o777)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return "True"


def _missing(value):
    if isinstance(value, str):
        return value.strip().lower() in ("", "nan", "+nan", "-nan")
    return value is None or (isinstance(value, Real) and isnan(value))


def _validate_measurement(value):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return  # Text labels are valid for classification.
    elif not isinstance(value, (Real, np.bool_)):
        raise ValueError("Each measurement must be a number, a label or a missing value.")
    if isinf(value):
        raise ValueError("Measurements cannot be infinite.")


class ObjectiveWriter:
    """Apply a batch of (zero-based action, values) updates after validation."""

    def __init__(self, input_file, output_file, num_objectives, objective_indices, overwrite):
        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = positive_count(num_objectives, "num_objectives")
        self.indices = (range(self.num_objectives) if objective_indices is None else
                        validate_objective_indices(objective_indices, self.num_objectives))
        if not isinstance(overwrite, (bool, np.bool_)):
            raise ValueError("overwrite must be True or False.")
        self.overwrite = overwrite

    def perform(self):
        source = _read(self.input_file, "input_file")
        candidates = _read(self.output_file, "output_file")
        if source is candidates:
            raise ValueError("input_file and output_file must be distinct tables.")
        if not isinstance(self.input_file, list) and not isinstance(self.output_file, list):
            check_paths([self.input_file], [self.output_file])
        if (len(source) < 2 or not source[0] or
                not all(isinstance(name, str) for name in source[0]) or
                any(len(row) != len(source[0]) for row in source[1:])):
            raise ValueError("input_file needs a header and data rows of the same width.")
        validate_candidates(candidates, self.num_objectives)
        start = len(candidates[0]) - self.num_objectives
        # Copy only affected rows. Commit after every ID, width and value is checked.
        result = candidates.copy()
        seen = set()
        for action, values in self.measurements(source, candidates, start):
            if not 0 <= action < len(candidates) - 1:
                raise ValueError(f"Action {action} does not identify an existing candidate.")
            if action in seen:
                raise ValueError(f"Duplicate update for candidate {action}.")
            seen.add(action)
            if len(values) != len(self.indices):
                raise ValueError(f"Expected {len(self.indices)} objective values for action {action}.")
            row = candidates[action + 1].copy()
            for index, value in zip(self.indices, values):
                if _missing(value):
                    continue
                _validate_measurement(value)
                if self.overwrite or _missing(row[start + index]):
                    row[start + index] = value
            result[action + 1] = row
        return _save(self.output_file, result)
