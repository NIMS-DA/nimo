Basic usage
===========

Prepare a candidate table
--------------------------

List one possible experiment per row. CSV files and Python lists use the same
table layout. You can easily create a candidate table by describing your experimental
conditions and constraints in a natural language prompt to a large language model
(LLM) such as Claude or ChatGPT.

In this example, each descriptor, ``x1`` and ``x2``, takes three
values (0, 0.5 and 1). This gives nine candidate conditions. Each experiment
measures two properties, ``y1`` and ``y2``.

Using a CSV file
^^^^^^^^^^^^^^^^^

1. Enter the column names in the first row of a spreadsheet.
2. Fill the leftmost columns with descriptors such as composition or temperature. Leave no gaps.
3. Reserve the rightmost columns for properties. Enter any preliminary results and **leave unmeasured cells empty**.
4. Save the sheet in CSV format as ``candidates.csv``.

This table includes three preliminary experiments. If no experiments have been
run, keep the headers and leave all cells under ``y1`` and ``y2`` empty.

.. csv-table::
   :file: ../examples/candidates.csv
   :header-rows: 1
   :widths: 25 25 25 25

Here is the same file in a text editor. The two trailing commas in ``1,0,,``
represent empty cells for ``y1`` and ``y2``.

.. literalinclude:: ../examples/candidates.csv
   :language: text

You can also download :download:`candidates.csv <../examples/candidates.csv>`.
If you save it in the Python working directory, pass ``input_file = "candidates.csv"``
to ``nimo.selection``.

Using a Python list
^^^^^^^^^^^^^^^^^^^^

Start with a list of column names, followed by one list per candidate.
Use either ``None`` or ``""`` for unmeasured properties. The first candidate
uses ``None`` and the third uses ``""``. Both correspond to empty CSV cells.

.. literalinclude:: ../examples/first_batch.py
   :language: python
   :end-before: proposals = nimo.selection

.. note::

   NumPy's ``np.nan`` is also accepted. Zero counts as a measurement.
   In a CSV, leave the cell empty instead of typing the word ``None``.
   Numeric methods require finite descriptors. See :doc:`ai_tools_manual_en`
   for categorical labels.

.. _candidate-constraints:

Apply constraints when preparing the candidate table
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose ``x1`` and ``x2`` are the masses of two additives in grams and their
combined mass must not exceed 1.5 g. Only the combination with 1 g of each
additive exceeds this limit. In a CSV, omit that row before starting the search.
Leaving the property cells blank would still allow the row to be proposed as
an unmeasured candidate.

In Python, keep the header and select only rows that satisfy the constraint.

.. include:: ../shared/constraints.rst

Pass ``input_file = limited_candidates`` to ``nimo.selection`` to have methods
such as PHYSBO and RE choose from these eight conditions. When recording
results by action ID, use the same table as ``output_file = limited_candidates``.

.. note::

   COMBI can generate compositions outside the candidate table. Specify
   composition ranges with ``combi_ranges`` and check that the generated
   compositions satisfy your experimental constraints.

Select and record a first batch
-------------------------------

Using the original nine rows in ``candidates``, exhaustive search (``ES``) selects the first two unmeasured
conditions in table order. ``num_objectives`` counts all trailing property columns.
``num_proposals`` is the number of experiments to propose in one batch.

.. literalinclude:: ../examples/first_batch.py
   :language: python
   :start-at: proposals = nimo.selection

The first proposal column, ``actions``, holds zero-based candidate IDs excluding
the header. Here IDs 0 and 2 receive the measurements in ``candidates[1]`` and
``candidates[3]``. Keep candidate rows in the same order until registration.

Download :download:`first_batch.py <../examples/first_batch.py>` to run the example
from table preparation through registration.

Choose lists or CSV files
--------------------------

``nimo.selection`` leaves its input intact. Choose the input and output formats independently.

.. list-table::
   :header-rows: 1

   * - ``input_file``
     - ``output_file``
     - Where to find proposals
   * - CSV path or list
     - ``None``
     - Returned list including a header
   * - CSV path or list
     - Proposal CSV path
     - Specified file (the call returns a ``selection`` instance)

Run the same experiment with CSV files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Repeat the two experiments from the list example using CSV files.
Save :download:`candidates.csv <../examples/candidates.csv>` and
:download:`csv_loop.py <../examples/csv_loop.py>` in a new directory and run the
example there. The last step updates the candidate CSV.

**1. Propose two experiments**

``nimo.selection`` reads ``candidates.csv`` and writes the proposals to ``proposals.csv``.

.. literalinclude:: ../examples/csv_loop.py
   :language: python
   :end-before: conditions =

**2. Run the proposed experiments**

``nimo.proposed_conditions`` returns just the experimental conditions from the
proposal CSV, leaving out the candidate IDs.

.. literalinclude:: ../examples/csv_loop.py
   :language: python
   :start-at: conditions =
   :end-before: values =

Suppose the experiments yield the following measurements.

.. list-table::
   :header-rows: 1

   * - Proposal order
     - Conditions ``[x1, x2]``
     - Measurements ``[y1, y2]``
   * - First
     - ``[1, 0]``
     - ``[10, 15]``
   * - Second
     - ``[1, 1]``
     - ``[18, 9]``

**3. Record the measurements**

Pass the measurements to ``nimo.output_update`` in proposal order.
Now ``proposals.csv`` is the input. The candidate IDs in that file identify
the rows to update in ``candidates.csv``.

.. literalinclude:: ../examples/csv_loop.py
   :language: python
   :start-at: values =

Phase diagram tutorial
-----------------------

Use a simulated instrument to query a phase at a given temperature and pressure.
Download the `notebook <tutorial/tutorial_en.ipynb>`_ and `candidate CSV <tutorial/candidates.csv>`_
or `open the published tutorial in Colab <https://colab.research.google.com/github/NIMS-DA/nimo/blob/main/docs/en/tutorial/tutorial_en.ipynb>`_.
