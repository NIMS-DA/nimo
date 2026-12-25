NIMO user guide
================

NIMO is a Python library for planning materials experiments. Start with a table
of candidates, measure or simulate the proposed conditions, and record the
results in the same table before choosing the next batch.

This guide covers NIMO |release|. See :doc:`install` to get started.

Where to start
--------------

* **Run a first experiment** in :doc:`basic_usage` using Python lists.
* **Import previous measurements** in :doc:`measurements` using IDs or experimental conditions.
* **Optimize a subset of properties** and record the measurements in :doc:`objectives`.
* **Choose a strategy** by research goal in :doc:`ai_tools_manual_en`.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   introduction
   install
   basic_usage

.. toctree::
   :maxdepth: 1
   :caption: Planning experiments

   measurements
   objectives
   ai_tools_manual_en
   main_sample
   integration
   ivoryos

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
