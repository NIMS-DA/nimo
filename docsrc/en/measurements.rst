Recording measurements
=======================

After running the proposed experiments, use ``nimo.output_update`` to record the measurements.
**Pass only the new results, in proposal order.** Measurements for other candidates stay intact.

We use the first three rows of the candidate table from :doc:`basic_usage`.
Candidate 1 has already been measured. Suppose NIMO proposes candidates 0 and 2, in that order.
The first column of ``proposals``, named ``actions``, lists the candidate IDs.

.. literalinclude:: ../examples/register.py
   :language: python
   :end-before: # Single objective

Run the examples in order or download :download:`register.py <../examples/register.py>`.

1. Record a single objective
-----------------------------

Set ``num_objectives`` to the total number of property columns at the right of the candidate table.
Here there is only one, ``y1``. If candidate 0 yields 10 and candidate 2 yields 18,
pass ``[10, 18]`` to ``objective_values``.

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Single objective
   :end-before: # Check single

.. csv-table:: Candidate table before and after registration
   :header: "Candidate ID", "x1", "x2", "y1 before", "y1 after"

   0, 1, 0,   Missing, 10
   1, 1, 0.5, 12,      12
   2, 1, 1,   Missing, 18

Leave the previous measurement of 12 for candidate 1 out of ``objective_values``.

2. Record multiple objectives
----------------------------------------

Now measure two properties, ``y1`` and ``y2``, for the same two experiments.
You can record the available results together just before requesting the next proposals.

Group the measurements for each experiment in candidate column order, ``[y1, y2]``.
If candidate 0 yields ``[10, 15]`` and candidate 2 yields ``[18, 9]``, pass these two lists in proposal order.

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Multiple objectives
   :end-before: # Check multiple

.. csv-table:: Updated candidate table
   :header: "Candidate ID", "x1", "x2", "y1", "y2"

   0, 1, 0,   10, 15
   1, 1, 0.5, 12, 20
   2, 1, 1,   18, 9

Candidate 1 retains its original values of 12 and 20.

**If only one measurement is available**, you can still record it.
For example, if candidate 0 has no result for ``y1`` and a value of 10 for ``y2``, use ``["", 10]``.
Setting ``values = [["", 10], [18, 9]]`` in the example above leaves ``y1`` blank for candidate 0 and records 10 for ``y2``.
You can also use ``None`` in place of ``""``.

See :doc:`objectives` for an example of updating a subset of the property columns.

3. Choose whether to overwrite a measurement
-----------------------------------------------

A sample has ``y1 = 10`` and no measurement for ``y2``. The new measurements are
``y1 = 11`` and ``y2 = 15``. Use ``overwrite`` to replace the original 10 with 11 or keep it.

.. csv-table::
   :header: "Setting", "Final y1", "Final y2", "Effect"

   "``overwrite = True`` (default)", 11, 15, "Use the new measurements"
   "``overwrite = False``", 10, 15, "Fill only missing cells"

**Replace the existing value** by setting ``overwrite = True`` or omitting the argument.

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Repeat measurement
   :end-before: # Check replacement

**Keep the existing value** by setting ``overwrite = False``.
For comparison, start with the same original candidate table.

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Fill empty cells
   :end-before: # Check preservation

With either setting, ``None``, ``""`` and ``np.nan`` preserve existing values.
For example, ``[[None, 15]]`` leaves ``y1`` unchanged. Zero counts as a measurement.

.. _match-by-conditions:

4. Match results without candidate IDs
---------------------------------------

Use ``nimo.insert_objectives`` to import results such as historical measurements
when you have experimental conditions and measurements but no candidate IDs.

Suppose the results in the table in section 2 are in reverse proposal order.
In ``results``, put all descriptors in candidate column order, followed by the measurements.

.. literalinclude:: ../examples/register.py
   :language: python
   :start-after: # Match by conditions
   :end-before: # Check matching

Matching by ``x1`` and ``x2`` produces the same table as in section 2 regardless of result order.
The same ``overwrite`` rules apply to ``insert_objectives``.

Input and output conventions
-----------------------------

* ``input_file`` is the proposal or results table. ``output_file`` is the
  **existing candidate table to update**. Either argument accepts a CSV path
  or a list with a header. The two formats can be mixed.
* The function updates a destination list in place and returns that same list.
  Use ``copy.deepcopy`` first to keep a separate copy. A CSV destination is
  updated on disk and the call returns a class instance. Both registration
  functions need a destination, so ``None`` is invalid here.
* ``num_objectives`` counts all property columns. Pass measurements in the
  order specified by ``objective_indices``. Column names do not reorder values.
  Omit the indices when supplying every property in candidate column order.
* The usual shape of ``objective_values`` is one row per experiment and one
  column per registered property. A flat list works for one property across
  experiments or multiple properties from a single experiment.

Matching and validation
^^^^^^^^^^^^^^^^^^^^^^^^^

Keep candidate rows in the same order from proposal to registration because ``output_update`` uses candidate IDs.

To account for numerical errors, ``insert_objectives`` rounds descriptors to five decimal places before matching.
