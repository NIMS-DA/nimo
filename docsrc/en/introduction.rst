Introduction
=============

What NIMO does
---------------

NIMO plans the next experiments using a table of candidate materials,
process conditions and observed properties. Choose an algorithm to maximize
a property, find diverse materials or locate a phase boundary.
A single interface, ``nimo.selection``, lets you switch between algorithms
designed for different exploration goals.

Another key feature is the **discrete candidate table**. You define the search
space by listing possible experimental conditions. Most NIMO methods select
the next experiments directly from this table. By accounting for equipment
limits or available quantities of materials when preparing the table, you can
exclude infeasible conditions from consideration. See :ref:`candidate-constraints`.

The project started as `NIMS-OS <https://github.com/nimsos-dev/nimsos>`_.

.. image:: ../figures/modules.png
   :alt: Examples of planning algorithms and experiment modules
   :align: center
   :width: 640px

Planning and running an experiment
-----------------------------------

1. **Select.** ``nimo.selection`` reads the candidate table and proposes conditions.
2. **Evaluate.** A researcher, instrument or simulation measures the properties.
3. **Update.** ``nimo.output_update`` or ``nimo.insert_objectives`` records the measurements in the table.

Use lists within Python or CSV files to exchange data with another program.
The diagram illustrates a robotic workflow. See :doc:`integration` and
:doc:`ivoryos` for examples of instrument control and data collection.

.. image:: ../figures/cycle.png
   :alt: Experimental planning, instrument operation and feedback of results
   :align: center
   :width: 640px

Alongside NIMO for experiment planning, we are developing `NIMO Controller <https://github.com/NIMS-DA/nimo-controller>`_
to orchestrate the operation of multiple laboratory instruments through the Model Context Protocol (MCP).

Citation
--------

If you use NIMO, please cite both papers below.

1. Ryo Tamura, Naruki Yoshikawa, Koji Tsuda, and Shoichi Matsuda,
   NIMO: a software platform for closed-loop materials exploration with diverse AI algorithms,
   *Digital Discovery* **5** (12), 5343–5355 (2026).
   `DOI: 10.1039/D6DD00371K <https://pubs.rsc.org/DD/article-lookup/doi/10.1039/D6DD00371K>`_.

2. Ryo Tamura, Koji Tsuda, and Shoichi Matsuda,
   NIMS-OS: An automation software to implement a closed loop between artificial intelligence and robotic experiments in materials science,
   *Science and Technology of Advanced Materials: Methods* **3** (1), 2232297 (2023).
   `DOI: 10.1080/27660400.2023.2232297 <https://www.tandfonline.com/doi/full/10.1080/27660400.2023.2232297>`_.

Main developers
---------------

- Ryo Tamura (NIMS, U. Tokyo)

- Shoichi Matsuda（NIMS）

- Koji Tsuda（U. Tokyo, NIMS）

- Naruki Yoshikawa (Science Tokyo)

Additional contributors
------------------------

- Shun Muroga (AIST)

License
-------

The program package and the complete source code of this software are distributed under the MIT License.
