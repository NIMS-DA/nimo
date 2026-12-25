Choosing which properties to optimize
==========================================

You can select a subset of the properties in a candidate table for optimization.
For example, optimize two of five properties and record all five measurements in the same table.

1. Optimize a selected subset of properties
---------------------------------------------

Let ``x`` be the experimental condition and ``y0`` through ``y4`` the five properties.
Here we use PHYSBO for **two-objective optimization, maximizing both y0 and y3**.

.. literalinclude:: ../examples/properties.py
   :language: python
   :end-before: # Record measurements

* ``num_objectives = 5`` counts all property columns in the table.
* ``objective_indices = [0, 3]`` selects the two properties to optimize. Count from zero within the property columns, excluding ``x``.
* ``num_proposals = 1`` requests one experimental condition.

For example, the row with ``x = 1`` has measurements for ``y0 = 12`` and ``y3 = 14``.
PHYSBO uses this row for training even though the other three properties are blank.
The columns ``y1``, ``y2`` and ``y4`` serve as neither descriptors nor objectives.

2. Record the experimental results
----------------------------------------

In ``nimo.selection``, ``objective_indices`` selects **the properties to optimize**.
In ``nimo.output_update``, it specifies **which columns receive the values you supply**.
If the instrument automatically measures all five properties, you can record all five even when optimizing only ``y0`` and ``y3``.

Keep ``num_objectives = 5`` in every case because the candidate table has five property columns.

.. list-table:: Choose the format that matches the instrument output
   :header-rows: 1

   * - Instrument output
     - Values for one experiment
     - ``objective_indices`` in ``output_update``
   * - All five properties
     - ``[10, 15, 15, 20, 15]``
     - Omit
   * - Five columns with gaps
     - ``[10, "", "", 20, ""]``
     - Omit
   * - Only ``y0`` and ``y3``
     - ``[10, 20]``
     - ``[0, 3]``

Record one experiment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For the proposal in section 1, run the example that matches your measurements.

**1. The instrument automatically returns all five measurements**

Pass five values in candidate column order, ``[y0, y1, y2, y3, y4]``.
The three properties outside the optimization targets are also recorded.

.. literalinclude:: ../examples/all_properties.py
   :language: python
   :end-before: # Check all five properties

**2. Unmeasured properties have blank entries**

If only ``y0 = 10`` and ``y3 = 20`` are available, you can still pass a list of five entries.
An empty string ``""`` or ``None`` leaves the corresponding cell unchanged.

.. literalinclude:: ../examples/properties.py
   :language: python
   :start-after: # Record measurements
   :end-before: # Check the proposed row

**3. The instrument returns only two columns, y0 and y3**

With ``objective_indices = [0, 3]``, the first value goes to ``y0`` and the second to ``y3``.
This produces the same update as example 2.

.. code-block:: python

   values = [10, 20]

   nimo.output_update(input_file = proposals,
                      output_file = candidates,
                      num_objectives = 5,
                      objective_indices = [0, 3],
                      objective_values = values)

Record two experiments together
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Next, request two experiments with ``num_proposals = 2``.

.. literalinclude:: ../examples/properties.py
   :language: python
   :start-after: # Request two experiments
   :end-before: # Record two experiments

**Use one list per experiment, in proposal order.**
Suppose the first experiment yields ``y0 = 10`` and ``y3 = 20``, and the second yields ``y0 = 15`` and ``y3 = 30``.
Again, choose one of the following three examples.

**1. The instrument automatically returns all five measurements**

.. code-block:: python

   values = [[10, 15, 15, 20, 15],
             [15, 12, 18, 30, 16]]

   nimo.output_update(input_file = proposals,
                      output_file = candidates,
                      num_objectives = 5,
                      objective_values = values)

**2. Unmeasured properties have blank entries**

.. literalinclude:: ../examples/properties.py
   :language: python
   :start-after: # Record two experiments
   :end-before: # Check both rows

**3. The instrument returns only two columns, y0 and y3**

.. code-block:: python

   values = [[10, 20],
             [15, 30]]

   nimo.output_update(input_file = proposals,
                      output_file = candidates,
                      num_objectives = 5,
                      objective_indices = [0, 3],
                      objective_values = values)

With any of these formats, use ``objective_indices = [0, 3]`` in the next ``nimo.selection`` call to continue optimizing
only ``y0`` and ``y3``. Change it to ``[3]`` to optimize ``y3`` alone.

Download :download:`properties.py <../examples/properties.py>` to run example 2 for one experiment and then for two experiments.
See :doc:`measurements` for options when repeating measurements.

3. What if one target measurement is missing?
---------------------------------------------------

When the targets are ``y0`` and ``y3``, measuring just one of them gives a **partial observation**.
If both are available, missing values in the other three columns do not make the observation partial.

.. csv-table:: How PHYSBO uses each row by default
   :header: "y0", "y1", "y2", "y3", "y4", "Used for training?", "Eligible for selection?"

   10, "", "", 20, "", Yes, No
   10, "", "", "", "", No, Yes
   "", "", "", "", "", No, Yes

If only ``y0`` is available as in the second row, two settings in ``nimo.selection`` govern what happens next.

* **Can the same condition be proposed again?** With ``repropose_partial = True`` (default), the condition remains eligible.
  Set it to ``False`` to consider only candidates missing both ``y0`` and ``y3``.
* **Can the available measurement train a model?** With ``partial_observations = False`` (default), training uses rows with both targets measured.
  Set it to ``True`` in BLOX or PTR to use the available ``y0`` value for the ``y0`` model.
  Multi-objective PHYSBO and BOMP do not accept ``True``.

Using available measurements in PTR
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose the only measurement at ``x = 4`` is ``y0 = 10``.
The example below uses that value to train the ``y0`` model and proposes either ``x = 5`` or ``x = 6``.
The two intervals in ``ptr_ranges`` correspond to ``y0`` and ``y3`` in that order.

.. literalinclude:: ../examples/partial.py
   :language: python
   :end-before: assert batch

A proposal identifies an experimental condition. You decide which properties to measure.
