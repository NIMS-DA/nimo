Instruments, history and visualization
========================================

Using an external workflow
---------------------------

Send the descriptors after ``actions`` to your instrument. Keep each candidate ID with its result.
If experiments finish out of order, put the results back in proposal order before calling
:doc:`nimo.output_update <measurements>`. If the instrument cannot accept candidate IDs,
see how to :ref:`match results by experimental conditions <match-by-conditions>`.

.. _instrument-modules:

Example of using instrument modules
----------------------------------------

**To connect NIMO to an instrument, develop input and output modules for that instrument.**
Instruments differ in how they receive experimental conditions, return measurements and
signal the start and completion of an experiment.

NIMO provides ``STAN`` as a reference implementation showing the typical structure of
instrument modules. Use it as a starting point when developing modules for your equipment.

Starting with NIMO 3, ``machine`` accepts only ``"STAN"``.
The NAREE, COMBAT, CERTUS, CERTUS_SC and SD8 modules have moved to the
`instrument examples on GitHub <https://github.com/NIMS-DA/nimo/tree/main/examples/instruments>`_.
If your workflow used one of these names, adapt the corresponding files in your instrument application.

The following example uses ``STAN`` to send one experimental condition to an instrument
and record the result in the candidate table.

1. ``nimo.preparation_input`` reads the proposal CSV, creates the instrument input file and signals the instrument to start.
2. ``nimo.analysis_output`` waits for the instrument's completion signal, reads the measurements and updates the candidate CSV.

.. include:: ../shared/machine.rst

This example requires existing ``./input`` and ``./output`` directories. The instrument
writes measurements in proposal order to ``./output/results.csv`` without a header,
then creates ``./output/outputend.txt`` to signal completion. Include a column for
each property. A blank cell preserves any existing measurement.
To try the workflow without an instrument,
see the simulated experiment in :doc:`main_sample`.

Register measurements only once. If ``analysis_output`` already updated the
CSV, the cycle is complete. Instrument modules do not inherit
``objective_indices``. To choose which properties to register, extract the
measurements and use :doc:`measurements`.

History and visualization
--------------------------

``nimo.history`` reads a numeric candidate CSV. It records initial measurements
at cycle 0 and new descriptors at ``itt + 1``. Each entry contains
``[cycle, descriptor_list, property_list]``. A numeric final column identifies
measured rows, so track partial measurements and repeated evaluations separately.

.. include:: ../shared/history.rst

See :doc:`nimo.visualization` for ``plot_history.cycle``, ``best`` and
``convex_hull`` using history, and ``plot_distribution.plot`` and
``plot_phase_diagram.plot`` using numeric CSV files. Supply numeric phase
labels for the phase diagram plot.
