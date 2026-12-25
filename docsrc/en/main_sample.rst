Runnable examples
==================

Each example runs independently after installation. All results and labels
in these examples are simulated.

From random initialization to Bayesian optimization
----------------------------------------------------

Start with five random conditions out of 30, then propose two conditions
per PHYSBO batch. Print the best value after each cycle and check that nine
conditions have been evaluated. Replace ``evaluate`` with your measurement
routine and return results in proposal order.

.. literalinclude:: ../examples/loop.py
   :language: python

:download:`loop.py <../examples/loop.py>`

Explore diversity across two properties
------------------------------------------

BLOX explores property space. Here ``values`` contains two properties for each of two proposals.

.. literalinclude:: ../examples/diversity.py
   :language: python

:download:`diversity.py <../examples/diversity.py>`

Construct a phase diagram with class labels
-------------------------------------------

PDC accepts string labels. Only three conditions at zero temperature are
unmeasured in this example. See :doc:`basic_usage` for the tutorial with numeric labels and plots.

.. literalinclude:: ../examples/phases.py
   :language: python

:download:`phases.py <../examples/phases.py>`

More examples
--------------

* :download:`CSV experiment cycle <../examples/csv_loop.py>` and :download:`candidates.csv <../examples/candidates.csv>`
* :download:`Record single and multiple objectives and update repeat measurements <../examples/register.py>`
* :download:`Optimize two of five properties and record the results <../examples/properties.py>`
* :download:`PTR using partial observations <../examples/partial.py>`
