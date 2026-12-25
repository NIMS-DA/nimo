Selection methods
=============================================

Select a method to see its arguments and example. The property count refers to **the properties selected for the search**.
The last column indicates whether you need measured values or class labels before the first proposal.

.. list-table::
   :header-rows: 1
   :widths: 15 41 15 29

   * - Method
     - Purpose
     - Properties
     - Training data required?
   * - :ref:`RE <method-re>`
     - Random exploration
     - 1 or more
     - No
   * - :ref:`DOE <method-doe>`
     - Design of experiments
     - 1 or more
     - No
   * - :ref:`ES <method-es>`
     - Exhaustive search
     - 1 or more
     - No
   * - :ref:`PHYSBO <method-physbo>`
     - Bayesian optimization
     - 1 or more
     - Yes
   * - :ref:`BOMP <method-bomp>`
     - Bayesian optimization with shared process conditions
     - 1 or more
     - Yes
   * - :ref:`COMBI <method-combi>`
     - Composition spreads
     - 1
     - Yes, except with ``physbo_score = "RE"``
   * - :ref:`BLOX <method-blox>`
     - Boundless objective-free exploration
     - 1 or more
     - Yes
   * - :ref:`PTR <method-ptr>`
     - Probability of reaching target ranges
     - 1 or more
     - Yes
   * - :ref:`PDC <method-pdc>`
     - Phase diagram construction
     - 1
     - Yes, at least two classes
   * - :ref:`BALD <method-bald>`
     - Information gain for classification
     - 1
     - No. Random selection until two classes are observed.
   * - :ref:`LSE <method-lse>`
     - Level set estimation
     - 1
     - Yes, at least two measurements
   * - :ref:`NTS <method-nts>`
     - Threshold-based sampling
     - 1
     - Yes
   * - :ref:`RSVM <method-rsvm>`
     - Ranking support vector machine
     - 1
     - Yes
   * - :ref:`SLESA <method-slesa>`
     - Sampling with an inverse-temperature schedule
     - 1
     - No for the first random batch
   * - :ref:`LLMEP <method-llmep>`
     - LLM-based experimental planning
     - 1 or more
     - No

.. _selection-arguments:

Common arguments
--------------------------------------------

Pass the first five arguments, from ``method`` through ``num_proposals``, to every ``nimo.selection`` call.
For ``candidates`` in each example, prepare a table in the format shown in :doc:`basic_usage`.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``method``
     - Required
     - Use a method name from the list, such as ``"PHYSBO"``.
   * - ``input_file``
     - Required
     - Supply a list of rows with a header or a path to a candidate CSV.
   * - ``output_file``
     - Required
     - Pass ``None`` to return the proposal table as a list. A path such as ``"proposals.csv"`` writes the table and returns a ``selection`` instance.
   * - ``num_objectives``
     - Required
     - Total property columns at the right of the table. Use ``5`` even if you select only two of five properties.
   * - ``num_proposals``
     - Required
     - Number of experiments to propose in one call. Use a positive integer.
   * - ``objective_indices``
     - ``None``
     - Zero-based property indices. ``[0, 3]`` selects the first and fourth properties. Omit to use all properties.

**When some measurements are missing**

For multiple targets, you can choose which measurements train the model and which candidates remain eligible. Each method lists the settings it supports. See :doc:`objectives` for examples.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``partial_observations``
     - ``False``
     - Set ``True`` to train each model on its available measurements, even if other targets are missing.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.

Only BLOX and PTR train on partial observations. Keep ``partial_observations = False`` for multi-objective PHYSBO and BOMP.

The tables show effective defaults when an argument is omitted. Omit ``output_res`` and ``training_res`` to skip those files. Methods may still write diagnostics or logs when ``output_file = None``.

.. _method-re:

.. _re-random-exploration:

RE — Random exploration
------------------------------------------------------------------------------------------

Draw candidates at random without replacement, including before the first measurement. If you use ``process_X``, at least one group must be large enough for the batch.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``re_seed``
     - ``None``
     - Integer seed for random selection, such as ``7``.
   * - ``process_X``
     - ``None``
     - ``[0]`` shares the first descriptor across the batch. ``{0: 100}`` fixes it at 100. See :ref:`BOMP <method-bomp>` for examples.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "RE",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          re_seed = 7)

.. _method-doe:

.. _doe-design-of-experiments:

DOE — Design of experiments
------------------------------------------------------------------------------------------

Distribute experiments across descriptor space, even before measuring any properties. The example uses ``"distance"`` to refine the design by exchanging points.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``mode``
     - ``"distance"``
     - ``"distance"`` improves the minimum spacing. ``"greedy"`` adds the farthest candidate at each step. ``"d_optimal"`` uses a quadratic design matrix and ``"lhs"`` uses Latin hypercube sampling.
   * - ``max_iter``
     - ``1000``
     - Number of exchange attempts in ``"distance"`` and ``"d_optimal"`` modes.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured. Excluded partial rows count as existing design points.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "DOE",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          mode = "distance",
                          max_iter = 1000)

.. _method-es:

.. _es-exhaustive-search:

ES — Exhaustive search
------------------------------------------------------------------------------------------

Select eligible rows in table order. If fewer rows remain than requested, ES returns the remaining rows. Change the setting below if the same partial row keeps appearing.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "ES",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2)

.. _method-physbo:

.. _physbo-bayesian-optimization:

PHYSBO — Bayesian optimization
------------------------------------------------------------------------------------------

Choose the next experiments using rows with all targets measured. Start with :ref:`RE <method-re>` or :ref:`DOE <method-doe>` if you have no measurements. See :doc:`objectives` for a multi-objective example.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``physbo_score``
     - One ``"EI"``, multiple ``"TS"``
     - For one target choose ``"EI"`` (expected improvement), ``"PI"`` (probability of improvement) or ``"TS"`` (Thompson sampling). For multiple targets use ``"TS"``, ``"EHVI"`` or ``"HVPI"``.
   * - ``minimization``
     - ``False``
     - By default, NIMO maximizes the selected properties.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.
   * - ``output_res``
     - ``None``
     - Set ``True`` to write predictions or scores to ``output_res.csv``.
   * - ``training_res``
     - ``None``
     - Set ``True`` to save predictions for training rows in ``training_res.csv``.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "PHYSBO",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          physbo_score = "EI",
                          minimization = False)

If you use PHYSBO, please cite the following papers.

.. include:: ../shared/citations/physbo.rst

.. _method-bomp:

.. _bomp-bayesian-optimization-with-material-process:

BOMP — Bayesian optimization with shared process conditions
------------------------------------------------------------------------------------------

Use BOMP when samples share a process condition such as temperature or time. The example selects two candidates with the same second descriptor. Training uses rows with all targets measured.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``process_X``
     - Required for batches of 2 or more
     - List zero-based descriptor indices to share across the batch, or use a dictionary. A number fixes the value. ``None`` lets the method choose a shared value.
   * - ``physbo_score``
     - One ``"EI"``, multiple ``"TS"``
     - For one target choose ``"EI"`` (expected improvement), ``"PI"`` (probability of improvement) or ``"TS"`` (Thompson sampling). For multiple targets use ``"TS"``, ``"EHVI"`` or ``"HVPI"``.
   * - ``minimization``
     - ``False``
     - By default, NIMO maximizes the selected properties.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.
   * - ``output_res``
     - ``None``
     - Set ``True`` to write predictions or scores to ``output_res.csv``.
   * - ``training_res``
     - ``None``
     - Set ``True`` to save predictions for training rows in ``training_res.csv``.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "BOMP",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          process_X = [1])

**Process conditions for BOMP and RE**

Suppose the descriptors are composition, temperature and time, in that order.
Temperature has index 1 and time has index 2.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - ``process_X``
     - Conditions for the proposed batch
   * - ``[1, 2]`` or ``{1: None, 2: None}``
     - The method chooses one temperature and one time for all samples.
   * - ``{1: 100, 2: 50}``
     - The method chooses compositions at a temperature of 100 and a time of 50.
   * - ``{1: 100, 2: None}``
     - At a temperature of 100, the method chooses a common time and a composition for each sample.

With ``process_X = {1: 100, 2: None}``, BOMP selects a batch in three steps.

1. Group eligible candidates at temperature 100 by time. Keep groups large enough to fill the batch.
2. Use the PHYSBO acquisition function to select one candidate across these groups. Its time applies to the whole batch.
3. Run PHYSBO at that temperature and time to select ``num_proposals`` samples.

RE uses the time of the first randomly selected candidate for the whole batch.

**Fixed conditions restrict only the proposals.** When you fix the temperature at 100,
BOMP still trains on all rows with complete target measurements, including those at 80 and 120.

A fixed value matches a candidate if the absolute difference is at most ``1e-10``.
For example, ``0.1 + 0.2`` matches ``0.3``. Proposals retain the original candidate values.

A missing value or combination raises ``ValueError``, as does having fewer than
``num_proposals`` eligible candidates under the same conditions.

.. _method-combi:

.. _combi-composition-spread-exploration:

COMBI — Composition spreads
------------------------------------------------------------------------------------------

Generate a series of compositions by varying two elements while keeping the total at 100. The example uses three elements. Generated compositions have ID ``-1`` and cannot be registered with ``output_update``.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``num_proposals``
     - Required
     - Number of points in the spread. Specify an integer of at least 2.
   * - ``combi_ranges``
     - Required
     - Integer lower and upper composition limits for each element. ``[[10, 90]] * 3`` sets each of three elements to 10–90.
   * - ``spread_elements``
     - Required
     - Pairs of zero-based element indices to vary. ``[[0, 1]]`` varies only the first two elements.
   * - ``physbo_score``
     - ``"EI"``
     - ``"EI"``, ``"PI"`` and ``"TS"`` follow :ref:`PHYSBO <method-physbo>`. Use ``"RE"`` for random selection.
   * - ``minimization``
     - ``False``
     - By default, NIMO maximizes the selected properties.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "COMBI",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          combi_ranges = [[10, 90]] * 3,
                          spread_elements = [[0, 1], [0, 2], [1, 2]])

If you use COMBI, please cite the following paper.

.. include:: ../shared/citations/combi.rst

.. _method-blox:

.. _blox-boundless-objective-free-exploration:

BLOX — Boundless objective-free exploration
------------------------------------------------------------------------------------------

Use Stein novelty to find samples with properties different from those already observed. At least one row must have all target properties measured for comparison.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``blox_batch_mode``
     - ``"fixed"``
     - This setting applies when **selecting multiple experiments in one call** (``num_proposals >= 2``). ``"fixed"`` fits the models once. ``"refit"`` retrains them before each selection after the first. Both update novelty using the predicted values of selected candidates.
   * - ``partial_observations``
     - ``False``
     - Set ``True`` to train each model on its available measurements, even if other targets are missing.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.
   * - ``output_res``
     - ``None``
     - Set ``True`` to write predictions or scores to ``output_res.csv``.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "BLOX",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 2,
                          num_proposals = 2,
                          blox_batch_mode = "fixed")

If you use BLOX, please cite the following paper.

.. include:: ../shared/citations/blox.rst

.. _method-ptr:

.. _ptr-probability-of-target-range:

PTR — Probability of reaching target ranges
------------------------------------------------------------------------------------------

Score the probability of meeting every target range. The example targets 0.3–0.8 for the first property and the observed minimum through 1.0 for the second. Each property needs training data. See :doc:`objectives` for partial measurements.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``ptr_ranges``
     - Required
     - One ``[lower, upper]`` interval per property in selection order. ``"min"`` and ``"max"`` use that property's training minimum and maximum.
   * - ``partial_observations``
     - ``False``
     - Set ``True`` to train each model on its available measurements, even if other targets are missing.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.
   * - ``output_res``
     - ``None``
     - Set ``True`` to write predictions or scores to ``output_res.csv``.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "PTR",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 2,
                          num_proposals = 2,
                          ptr_ranges = [[0.3, 0.8], ["min", 1.0]])

If you use PTR, please cite the following paper.

.. include:: ../shared/citations/ptr.rst

.. _method-pdc:

.. _pdc-phase-diagram-construction:

PDC — Phase diagram construction
------------------------------------------------------------------------------------------

Locate phase boundaries using numeric descriptors and at least two observed classes. Phase labels can be strings.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``pdc_estimation``
     - ``"LP"``
     - Use ``"LP"`` for Label Propagation or ``"LS"`` for Label Spreading.
   * - ``pdc_sampling``
     - ``"LC"``
     - ``"LC"`` favors low maximum class probability, ``"MS"`` a small gap between the top two classes and ``"EA"`` high entropy.
   * - ``output_res``
     - ``None``
     - Set ``True`` to save predictions to ``output_res.csv`` and the probability column labels to ``output_res_classes.csv``.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "PDC",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          pdc_estimation = "LP",
                          pdc_sampling = "LC")

If you use PDC, please cite the following papers.

.. include:: ../shared/citations/pdc.rst

.. _method-bald:

.. _bald:

BALD — Information gain for classification
------------------------------------------------------------------------------------------

Rank candidates by mutual information using numeric descriptors and one class label column. With fewer than two observed classes, BALD falls back to random selection.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``bald_samples``
     - ``4096``
     - Number of posterior draws. Use an integer of at least 2.
   * - ``bald_lengthscale``
     - ``0.25``
     - Positive radial basis function (RBF) length scale in the transformed descriptor space.
   * - ``bald_prior_sd``
     - ``2.0``
     - Positive standard deviation of the Gaussian prior on model weights.
   * - ``bald_num_centers``
     - ``21``
     - Maximum number of RBF centers selected from candidates. Use a positive integer.
   * - ``bald_scaling``
     - ``"minmax"``
     - Scale each descriptor to the range 0–1. Use ``"none"`` to keep the original units.
   * - ``bald_seed``
     - ``0``
     - Nonnegative seed for posterior draws and random selection. Pass ``None`` for an unfixed seed.
   * - ``bald_log_file``
     - ``None``
     - Path for diagnostic JSON. By default, append ``.bald.json`` to the proposal CSV path or skip logging for list output.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "BALD",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          bald_samples = 4096,
                          bald_seed = 0)

.. _method-lse:

.. _lse:

LSE — Level set estimation
------------------------------------------------------------------------------------------

Estimate where a property exceeds a threshold using at least two measured rows. The example allows a margin of 0.05 on either side of 0.7.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``lse_threshold``
     - Required
     - Threshold in the original units of the property.
   * - ``lse_epsilon``
     - ``None``
     - Positive full width of the tolerance interval around the threshold. Omit to estimate it automatically.
   * - ``output_res``
     - ``None``
     - Set ``True`` to write predictions or scores to ``output_res.csv``. You can also supply a destination path.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "LSE",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          lse_threshold = 0.7,
                          lse_epsilon = 0.1)

If you use LSE, please cite the following paper.

.. include:: ../shared/citations/lse.rst

.. _method-nts:

.. _nts-nested-thompson-sampling:

NTS — Threshold-based sampling
------------------------------------------------------------------------------------------

Select experiments according to how often Thompson samples exceed a threshold.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``sample_mode``
     - Required
     - Set the initial threshold to the 99th, 95th or 90th percentile of the training values with ``"aggressive"``, ``"moderate"`` or ``"conservative"`` respectively.
   * - ``minimization``
     - ``False``
     - By default, NIMO maximizes the selected properties.
   * - ``output_res``
     - ``None``
     - Set ``True`` to write predictions or scores to ``output_res.csv``.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "NTS",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          sample_mode = "moderate",
                          minimization = False)

If you use NTS, please cite the following paper.

.. include:: ../shared/citations/nts.rst

.. _method-rsvm:

.. _rsvm-ranking-support-vector-machine:

RSVM — Ranking support vector machine
------------------------------------------------------------------------------------------

Rank candidates by learning pairwise comparisons of measured values. Omit ``other_datasets`` to train only on the candidate table.
Training needs at least two pairs with unequal measured values. Three samples with distinct values are sufficient.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``other_datasets``
     - ``None``
     - List of extra training CSV paths, such as ``["past.csv"]``. Use the same descriptors in the same order, followed by one target column.
   * - ``minimization``
     - ``False``
     - By default, NIMO maximizes the selected properties.
   * - ``output_res``
     - ``None``
     - Set ``True`` to write predictions or scores to ``output_res.csv``.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "RSVM",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          minimization = False)

If you use RSVM, please cite the following paper.

.. include:: ../shared/citations/rsvm.rst

.. _method-slesa:

.. _slesa:

SLESA — Sampling with an inverse-temperature schedule
------------------------------------------------------------------------------------------

Start with a random batch and change the inverse temperature over successive rounds.
Normalization uses the minimum and maximum of the first batch, so it needs at least two distinct measurements.
Keep ``num_proposals`` fixed throughout the search. Record the measurements before each new proposal. Keep candidate order and the working directory fixed. Use separate directories for independent searches because ``slesa_log_index.csv`` and ``slesa_log_e.csv`` store the history.

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``slesa_beta_max``
     - Required
     - Maximum inverse temperature. The example ends at ``1.0``.
   * - ``slesa_beta_num``
     - Required
     - Number of stages from zero to the maximum inverse temperature. The example uses five.
   * - ``re_seed``
     - ``None``
     - Integer seed for the initial random batch.
   * - ``output_res``
     - ``None``
     - Set ``True`` to save model predictions to ``output_res.csv`` after the initial random round.

.. code-block:: python

   import nimo

   batch = nimo.selection(method = "SLESA",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          slesa_beta_max = 1.0,
                          slesa_beta_num = 5,
                          re_seed = 1)

.. _method-llmep:

.. _llmep-llm-based-experimental-planner:

LLMEP — LLM-based experimental planning
------------------------------------------------------------------------------------------

Text descriptors and properties are supported. Candidate data and prompts go to the Anthropic API. Check that the data may be shared. Logs can contain inputs and responses. Use fresh log and proposal paths on each run.

**Prompts and model**

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``prompt_file``
     - Required
     - Path to the text file describing the goal and constraints. NIMO appends the candidate table.
   * - ``system_prompt_file``
     - Required
     - Path to the file defining the model's role and instructions.
   * - ``llm_model``
     - Required
     - Anthropic model ID. The example reads it from the ``NIMO_MODEL`` environment variable.
   * - ``api_key``
     - ``None``
     - Defaults to the ``ANTHROPIC_API_KEY`` environment variable.

**Plans, voting and logging**

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``num_runs``
     - ``10``
     - Number of alternative plans in one response. Each plan contains ``num_proposals`` candidates. NIMO combines multiple plans by voting.
   * - ``llmep_tie_seed``
     - ``0``
     - Nonnegative integer seed for breaking ties in the vote.
   * - ``max_tokens``
     - ``8192``
     - Maximum output tokens per response.
   * - ``log_file``
     - ``"log"``
     - Log path. Additional files use suffixes such as ``.json`` and ``.attempt_1.json``.
   * - ``repropose_partial``
     - ``True``
     - Allow candidates with some target values measured. Set ``False`` to require all selected properties to be unmeasured.

**Web search**

.. list-table::
   :header-rows: 1
   :widths: 26 18 56
   :class: nimo-arguments

   * - Argument
     - Required or default
     - Usage
   * - ``use_web_search``
     - ``False``
     - Set ``True`` to allow the model to search the web.
   * - ``web_search_tool_version``
     - ``"web_search_20250305"``
     - Search tool identifier sent to the API when web search is enabled.
   * - ``max_web_searches``
     - ``5``
     - Maximum searches per request when web search is enabled.

Set ``ANTHROPIC_API_KEY`` and ``NIMO_MODEL`` and prepare the two files below. The example requests three plans of two experiments each and selects the final two experiments by voting.

.. code-block:: text
   :caption: prompt.md

   Select two samples to clarify the phase boundary at 900 degrees Celsius.

.. code-block:: text
   :caption: system.md

   You are a materials scientist planning alloy phase diagram experiments.

.. code-block:: python

   import os
   import nimo

   batch = nimo.selection(method = "LLMEP",
                          input_file = candidates,
                          output_file = None,
                          num_objectives = 1,
                          num_proposals = 2,
                          prompt_file = "prompt.md",
                          system_prompt_file = "system.md",
                          llm_model = os.environ["NIMO_MODEL"],
                          num_runs = 3,
                          log_file = "plan.md")

If you use LLMEP, please cite the following paper.

.. include:: ../shared/citations/llmep.rst
