"""Shared input and output for selection methods. No temporary CSV files."""

import csv
from collections import Counter
from contextlib import contextmanager, nullcontext
from math import isnan
from numbers import Integral, Real
from pathlib import Path

import numpy as np


def positive_count(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def validate_candidates(rows, num_objectives):
    """Validate the original width before assigning action IDs."""
    if isinstance(rows, list):
        if len(rows) < 2 or not isinstance(rows[0], list):
            raise ValueError("input_file needs a header and at least one candidate row.")
        header = rows[0]
        if not all(isinstance(name, str) for name in header):
            raise ValueError("The first row of input_file must contain column names.")
        for line, row in enumerate(rows[1:], 2):
            if not isinstance(row, list) or len(row) != len(header):
                raise ValueError(f"Candidate row {line} must have {len(header)} columns.")
    else:
        with candidate_reader(rows) as reader:
            header = next(reader, [])
            line = 1
            for line, row in enumerate(reader, 2):
                if len(row) != len(header):
                    raise ValueError(f"Candidate row {line} must have {len(header)} columns.")
            if line == 1:
                raise ValueError("input_file needs a header and at least one candidate row.")
    if not 0 < num_objectives < len(header):
        raise ValueError("Expected at least one descriptor and one objective column.")


def check_paths(inputs, outputs):
    """Keep proposals and optional outputs distinct from each other and all inputs."""
    seen = [Path(p).resolve() for p in inputs if p is not None]
    for name in outputs:
        if name is None:
            continue
        path = Path(name).resolve()
        if any(
            path == other or (path.exists() and other.exists() and path.samefile(other))
            for other in seen
        ):
            raise ValueError(f"Selection output would overwrite an input or another output: {name}")
        seen.append(path)


def validate_objective_indices(indices, num_objectives):
    """Normalize zero-based indices within the trailing objective block."""
    if (
        not isinstance(indices, (list, tuple, np.ndarray))
        or (isinstance(indices, np.ndarray) and indices.ndim != 1)
        or not len(indices)
    ):
        raise ValueError("objective_indices must be a nonempty sequence of integers.")
    if any(
        isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < num_objectives
        for i in indices
    ):
        raise ValueError(f"objective_indices must contain integers from 0 to {num_objectives - 1}.")
    if len(set(indices)) != len(indices):
        raise ValueError("objective_indices must not contain duplicates.")
    return tuple(map(int, indices))


def project_objectives(source, num_objectives, indices):
    """Keep all descriptors and only the requested objectives, preserving action IDs."""
    if isinstance(source, list):
        rows = nullcontext(iter(source))
    else:
        rows = candidate_reader(source)

    with rows as reader:
        header = next(reader, [])
        start = len(header) - int(num_objectives)
        if start < 1:
            raise ValueError("Expected at least one descriptor before the objective columns.")
        columns = [start + i for i in indices]
        table = [header[:start] + [header[i] for i in columns]]
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Candidate row {line} must have {len(header)} columns.")
            values = [row[i] for i in columns]
            table.append(row[:start] + values)
    if len(table) == 1:
        raise ValueError("input_file needs at least one candidate row.")
    return table


def numeric_candidates(source, count):
    """Parse CSV and list cells identically. Never silently skip a candidate row."""
    rows = nullcontext(iter(source)) if isinstance(source, list) else candidate_reader(source)
    with rows as reader:
        header = next(reader, [])
        if len(header) <= count:
            raise ValueError("Expected at least one descriptor and one objective column.")
        data = []
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Candidate row {line} must have {len(header)} columns.")
            try:
                data.append(
                    [
                        float(v)
                        if v is not None and not (isinstance(v, str) and not v.strip())
                        else np.nan
                        for v in row
                    ]
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Non-numeric value in candidate row {line}.") from exc
    if not data:
        raise ValueError("input_file needs at least one candidate row.")
    values = np.asarray(data, dtype=float)
    if not np.isfinite(values[:, :-count]).all():
        raise ValueError("Descriptors must be finite numbers.")
    if np.isinf(values[:, -count:]).any():
        raise ValueError("Use blank cells or NaN for missing objectives, not infinity.")
    return values


def split_candidates(source, count, *, repropose_partial, partial_observations=False, design=False):
    """Separate training membership from eligibility, using only active targets.

    With both options enabled an action may be in both sets. With both off
    partial rows belong to neither, except as existing design points in DOE.
    """
    data = numeric_candidates(source, count)
    targets = data[:, -count:]
    measured = ~np.isnan(targets)
    complete = measured.all(axis=1)
    started = measured.any(axis=1)
    eligible = ~complete if repropose_partial else ~started
    train = started if partial_observations else complete
    if design:
        train = ~eligible
    return (
        targets[train],
        data[:, :-count],
        np.flatnonzero(train),
        np.flatnonzero(eligible).tolist(),
    )


def require_candidates(candidates, requested):
    if len(candidates) < requested:
        raise ValueError(f"Only {len(candidates)} eligible candidates for {requested} proposals.")


class ProcessConstraints:
    """Shared process columns and optional fixed values for RE and BOMP."""

    _FIXED_ATOL = 1e-10

    def __init__(self, process_X):
        self.shared = []
        self.fixed = {}
        if process_X is None:
            return
        if isinstance(process_X, Integral):
            process_X = [process_X]
        if isinstance(process_X, np.ndarray):
            process_X = process_X.tolist()
        if isinstance(process_X, dict) and process_X:
            entries = process_X.items()
        elif isinstance(process_X, (list, tuple)) and process_X:
            entries = ((column, None) for column in process_X)
        else:
            raise ValueError("process_X must be a nonempty list of indices or a dictionary "
                             "such as {1: 100, 2: None}.")

        for column, value in entries:
            if isinstance(column, dict):
                raise ValueError("Pass process_X as one dictionary, e.g. {1: 100, 2: None}.")
            if isinstance(column, bool) or not isinstance(column, Integral) or column < 0:
                raise ValueError("process_X indices must be nonnegative integers.")
            column = int(column)
            if column in self.shared:
                raise ValueError(f"Duplicate process_X index {column}.")
            if value is None:
                self.shared.append(column)
                continue

            message = f"process_X value for column {column} must be a finite number or None."
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(message)
            try:
                value = float(value)
            except OverflowError as error:
                raise ValueError(message) from error
            if not np.isfinite(value):
                raise ValueError(message)
            self.fixed[column] = value

    def eligible(self, features, candidates, requested):
        """Filter proposal IDs only. Check fixed values against the entire pool."""
        for column in [*self.shared, *self.fixed]:
            if column >= features.shape[1]:
                raise ValueError(f"process_X index {column} is outside the descriptor columns.")
        if self.fixed:
            mask = np.ones(len(features), dtype=bool)
            for column, value in self.fixed.items():
                matches = np.isclose(features[:, column], value, rtol=0, atol=self._FIXED_ATOL)
                if not matches.any():
                    raise ValueError(
                        f"No candidate matches process_X column {column} at {value} "
                        f"(absolute tolerance {self._FIXED_ATOL})."
                    )
                mask &= matches
            if not mask.any():
                raise ValueError(f"No candidate matches the process_X combination {self.fixed}.")
            candidates = [i for i in candidates if mask[i]]
            if len(candidates) < requested:
                raise ValueError(f"Only {len(candidates)} eligible candidates match process_X "
                                 f"{self.fixed} for {requested} proposals.")

        require_candidates(candidates, requested)
        if not self.shared or requested == 1:
            return candidates
        keys = [tuple(features[i, self.shared]) for i in candidates]
        sizes = Counter(keys)
        eligible = [i for i, key in zip(candidates, keys) if sizes[key] >= requested]
        if not eligible:
            raise ValueError("No process group has enough eligible candidates for this batch.")
        return eligible


def select_complete_policy(calc_ai, targets, features, train, candidates, requested):
    """PHYSBO searches every non-training row. Omit excluded rows and restore IDs."""
    require_candidates(candidates, requested)
    if not len(train):
        raise ValueError("At least one fully measured row is required. Initialize with RE or DOE.")
    if len(train) + len(candidates) == len(features):
        return calc_ai(
            t_train=targets, X_all=features, train_actions=train, test_actions=candidates
        )
    ids = np.union1d(train, candidates)
    actions = calc_ai(
        t_train=targets,
        X_all=features[ids],
        train_actions=np.searchsorted(ids, train),
        test_actions=np.searchsorted(ids, candidates).tolist(),
    )
    return ids[actions]


def _text(value):
    if value is None or (isinstance(value, Real) and isnan(value)):
        return ""
    return str(value)


@contextmanager
def candidate_reader(source):
    """Yield a fresh iterator of string rows for label and text based methods."""
    if isinstance(source, list):
        yield ([_text(value) for value in row] for row in source)
    else:
        with open(source, newline="", encoding="utf-8-sig") as stream:
            yield csv.reader(stream, strict=True)


def candidate_header(source):
    """Return a fresh header so diagnostic columns do not modify the input."""
    with candidate_reader(source) as reader:
        return next(reader)


def write_proposals(destination, table):
    """Return the table in memory or keep the legacy file success marker."""
    if destination is None:
        return table
    with open(destination, "w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(table)
    return "True"


def report_proposals(source, destination, num_objectives, actions, features):
    """Report selected numeric rows with zero-based action IDs."""
    header = candidate_header(source)
    table = [["actions"] + header[:-num_objectives]]
    print("Proposals")
    for number, action in enumerate(actions, start=1):
        row = features[action]
        table.append([int(action)] + [float(value) for value in row])
        print("###")
        print("number =", number)
        print("actions = ", action)
        print("proposal = ", row)
        print("###")
    result = write_proposals(destination, table)
    print("Finish selection of proposals!")
    return result
