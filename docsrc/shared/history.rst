.. code-block:: python

   import nimo

   history = nimo.history(input_file = "candidates.csv",
                          num_objectives = 1)
   # Run one experiment cycle and register the new measurements here.
   history = nimo.history(input_file = "candidates.csv",
                          num_objectives = 1,
                          itt = 0,
                          history_file = history)
   nimo.visualization.plot_history.best(input_file = history,
                                        num_cycles = 1,
                                        fig_folder = ".")
