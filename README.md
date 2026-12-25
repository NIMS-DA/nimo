# nimo

NIMO is a Python library for planning materials experiments. Select candidates,
evaluate them in the laboratory or in a simulation, and record the measurements
for the next round. Python lists and CSV files support both in-memory workflows
and integration with external instruments. The project began as
[NIMS-OS](https://github.com/nimsos-dev/nimsos).

[English guide](https://nims-da.github.io/nimo/en/) · [日本語ガイド](https://nims-da.github.io/nimo/ja/) · [Build the guides](docsrc/README.md)

<img width="600" alt="modules" src="https://github.com/user-attachments/assets/ee7ca756-b4ea-4fc6-8d41-6e1ff47afdfd">


# Selecting proposals with CSV files or Python lists

`nimo.selection` accepts a CSV path or a list of rows in `input_file`.
Pass a path to `output_file` to write the proposals CSV as before.
Pass `output_file=None` to return the proposals as a list of rows.

```python
import nimo

candidates = [
    ["x1", "x2", "objective"],
    [0.0, 0.0, 1.23],
    [0.0, 0.4, 2.15],
    [0.0, 0.8, None],
    [0.2, 1.2, None],
    [0.2, 1.6, 0.85],
    [0.2, 2.0, None],
]

proposals = nimo.selection(method = "PHYSBO",
                           input_file = candidates,
                           output_file = None,
                           num_objectives = 1,
                           num_proposals = 2)
print(proposals[0])  # ['actions', 'x1', 'x2']
for action, x1, x2 in proposals[1:]:
    print(action, x1, x2)
```

The first row contains column names. The last `num_objectives` columns
contain observations. In a list, use `None`, `np.nan` or `""` for
unmeasured objectives. The input list is left unchanged.

| input_file | output_file | Result |
| --- | --- | --- |
| `"candidates.csv"` | `"proposals.csv"` | Write CSV |
| `candidates` | `"proposals.csv"` | Write CSV |
| `"candidates.csv"` | `None` | Return list |
| `candidates` | `None` | Return list |

The returned rows contain an integer action ID followed by the descriptors.
Action IDs start at zero for the first data row. COMBI uses `-1` for
generated compositions. Numeric methods return floating-point descriptors.
LLMEP preserves text descriptors, including IDs with leading zeros.

List input and output use no temporary CSV files. Separate outputs such as
SLESA state, LLMEP logs, and requested predictions or training results still
apply. With `output_file=None`, BALD writes diagnostics only when
`bald_log_file` is supplied.

## Selecting a subset of properties

Keep `num_objectives` equal to the **total** number of property columns at
the right of the candidate table. Use `objective_indices` to choose which
properties to explore. The example selects the 1st, 9th and 14th properties
for three-objective Bayesian optimization and proposes five experiments.

```python
import nimo

proposals = nimo.selection(method = "PHYSBO",
                           input_file = "candidates.csv",
                           output_file = None,
                           num_objectives = 50,
                           objective_indices = [0, 8, 13],
                           num_proposals = 5)
```

- Indices start at zero within the property columns, regardless of the
  number of descriptors. Supply distinct indices in the desired order.
  Use `[8]` for a single target or omit the argument to use all properties.
- The same option works with list input and CSV output. Unselected properties
  are excluded from both descriptors and targets. Action IDs still refer to
  the original rows. The candidate table is unchanged.
- PHYSBO trains on rows with all selected values present. Prediction and
  training files follow the selected property order.
- Existing method constraints still apply. For example, LSE accepts one
  selected property. For PTR, supply ranges in the selected order.
- Choose the properties to register independently when calling
  `nimo.output_update` or `nimo.insert_objectives`.

## Registering experimental measurements

Keep `num_objectives=50` throughout the loop. The following example optimizes
three properties and records ten for the proposed experiment. The other 40
columns retain their values.

```python
import nimo

candidates = [["x", "z"] + [f"y{i}" for i in range(50)]]
for i in range(15):
    properties = [None] * 50
    if i < 10:  # Previously measured candidates
        properties[0], properties[8], properties[13] = i % 3, i % 5, i**2
    candidates.append([i, i % 2] + properties)

proposals = nimo.selection(method = "PHYSBO",
                           input_file = candidates,
                           output_file = None,
                           num_objectives = 50,
                           objective_indices = [0, 8, 13],
                           num_proposals = 1)

measured = [0, 8, 13, 2, 5, 7, 12, 24, 31, 49]
values = [[1.2, 3.4, 5.6, 7.8, 9.0, 2.3, 4.5, 6.7, 8.9, 0.0]]
candidates = nimo.output_update(input_file = proposals,
                                output_file = candidates,
                                num_objectives = 50,
                                objective_indices = measured,
                                objective_values = values)
```

Use `output_update` when the action IDs are available. Keep the candidate
rows in the same order as at selection time. Supply one row of measurements
per proposal in proposal order. For a single property, a flat list of
measurements is also accepted.

Alternatively, use `insert_objectives` when the instrument returns the
experimental conditions. Supply all numeric descriptors in candidate order,
followed by the measured values. For the same experiment the input would be

```python
results = [
    ["x", "z"] + [f"y{i}" for i in measured],
    proposals[1][1:] + values[0],
]
candidates = nimo.insert_objectives(input_file = results,
                                    output_file = candidates,
                                    num_objectives = 50,
                                    objective_indices = measured)
```

Both functions follow the same registration rules.

- Each of `input_file` and `output_file` accepts a CSV path or a list of rows
  including a header. The two formats can be mixed. `output_file` must contain
  the existing candidate table. A list is updated in place and returned.
  A CSV is updated on disk and the call returns the usual class instance.
- Values are mapped by position in `objective_indices`, starting at zero within
  the property block. Header names do not reorder measurements. To register
  **all 50 properties**, omit `objective_indices` and supply 50 values in
  candidate column order for each experiment.
- Missing measurements (`None`, NaN or empty cells) leave existing values intact.
  A new measurement, including zero, replaces the old value by default.
  Set `overwrite=False` to fill only missing cells.
- Each candidate can appear once per batch. Invalid actions (including COMBI's
  `-1`), inconsistent widths and duplicate updates raise an error before saving.
  `insert_objectives` rounds descriptors for matching only (`ndigits=5` by
  default). Missing or ambiguous matches reject the entire batch.

## Partially measured candidates

By default, `repropose_partial=True` keeps candidates eligible when at least
one selected property is missing. With `partial_observations=False` (the
default), BLOX and PTR train only on complete rows. Both switches apply to
all property columns when `objective_indices` is omitted.

```python
proposals = nimo.selection(method = "BLOX",
                           input_file = "candidates.csv",
                           output_file = None,
                           num_objectives = 50,
                           objective_indices = [0, 8, 13],
                           num_proposals = 5,
                           partial_observations = True,
                           repropose_partial = False)
```

In this example a row with only property 8 measured trains the model for
property 8 and stays out of the proposal pool. A row with a measurement
only for property 49 is still eligible.

| partial_observations | repropose_partial | BLOX and PTR training | Eligible rows |
| --- | --- | --- | --- |
| False | False | Complete rows | All selected properties missing |
| False | True | Complete rows | At least one selected property missing |
| True | False | Available observations per property | All selected properties missing |
| True | True | Available observations per property | At least one selected property missing |

Set `repropose_partial=False` to exclude partially measured rows from proposals.
With partial observations disabled, BLOX and PTR ignore partial values
when scoring and training. With both switches enabled they keep measured
values fixed when scoring a candidate and fill only missing entries with
predictions during batch selection.

- BLOX needs at least one complete row as a reference for Stein novelty.
  PTR fits independent Gaussian processes and needs data for each property.
  For an already measured property, PTR assigns probability 1 inside the
  inclusive target interval and 0 outside it when both switches are on.
- PHYSBO and BOMP support `repropose_partial` but require complete training
  rows. Multi-objective calls with `partial_observations=True` raise an error.
- RE, ES and DOE use only `repropose_partial`. DOE counts partial rows as
  existing design points unless they are eligible for selection.
- LLMEP keeps measured values in the prompt. Only `repropose_partial` changes
  which IDs the model is allowed to propose.

A proposal identifies a candidate row. It does not specify which properties
to measure. Preserve the other measurements when updating the original table.

## Process conditions for BOMP and RE

Use zero-based descriptor indices in `process_X`. With descriptors ordered
as composition, temperature and time, `[1, 2]` lets the method choose a
common temperature and time, just like `{1: None, 2: None}`.
`{1: 100, 2: 50}` fixes both values.
`{1: 100, 2: None}` fixes the temperature and lets the method choose a common time.

BOMP takes the common time from the first candidate selected by PHYSBO,
then selects the batch at that temperature and time. RE chooses the shared
time from a randomly selected candidate. Only groups large enough for the
batch are considered.

BOMP trains on every row with all selected targets measured, including rows
outside the fixed conditions. Both methods match fixed values with an absolute
tolerance of `1e-10` and no relative tolerance. For example, `0.1 + 0.2` matches
`0.3`. Proposals retain the original candidate values.
A missing combination or insufficient eligible candidates raises `ValueError`.

## Input checks and batch sizes

Keep the candidate CSV, proposal CSV and diagnostic files at distinct paths.
Each data row must have the same number of cells as the header. A blank line
would change action IDs, so it is rejected. Use empty objective cells for
missing values. Numeric methods require finite descriptors.

- Supply positive integer counts. Single-property methods require exactly
  one active objective. Use `objective_indices=[i]` with wider tables.
- ES returns the remaining candidates if fewer than requested are available.
  For fixed-size batches, ensure enough eligible rows remain. BOMP requires
  `process_X` for a batch of two or more. RE with `process_X` and BOMP
  only consider process groups large enough for the batch.
- COMBI generates a composition spread with at least two points.
- PTR checks the lower and upper bounds of each interval, including
  intervals defined by `"min"` and `"max"`.

Run the following checks from the repository root. The second command
exercises 112 input, output and training combinations across eight methods
with three active targets out of 50. The tests mock external LLM calls.

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p selection_matrix.py -v
```

# Documentation

The guides in this checkout include the list interface, property
selection and partial measurements. Open `docs/en/index.html` or `docs/ja/index.html`
locally. See [docsrc/README.md](docsrc/README.md) for build and verification commands.

# Instrument integration

Starting with NIMO 3, `nimo.preparation_input` and `nimo.analysis_output` accept
`machine="STAN"` only. The [instrument examples](https://github.com/NIMS-DA/nimo/tree/main/examples/instruments)
for NAREE, COMBAT, CERTUS, CERTUS_SC and SD8 are available in the repository.
If you used one of those names, adapt the corresponding files in your own workflow.
The examples are excluded from the Python package.

Documentation for previous versions is available in the `docs` directory of each
[release](https://github.com/NIMS-DA/nimo/releases). To check the installed version
of NIMO 3 or later, run `python -c "import nimo; print(nimo.__version__)"`.

# Required Packages

- Python (examples tested with 3.12)
- matplotlib
- numpy
- physbo >= 3.1.0
- scikit-learn
- scipy
- pyDOE3
- anthropic

# Install

* Published package from PyPI

  ```bash
  pip install nimo
  ```

* Install for the current user

  ```bash
  pip install --user nimo
  ```

* From source

  1. Download or clone the github repository

  ```
  git clone https://github.com/NIMS-DA/nimo
  ```

  2. Install the checkout from the directory containing `pyproject.toml`

  ```bash
  cd nimo
  python -m pip install -e .
  ```

# Uninstall

```bash
pip uninstall nimo
```

# License

The program package and the complete source code of this software are distributed under the MIT License.
