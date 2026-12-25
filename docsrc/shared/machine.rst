.. code-block:: python

   import nimo

   nimo.preparation_input(machine = "STAN",
                          input_file = "proposals.csv",
                          input_folder = "./input")
   nimo.analysis_output(machine = "STAN",
                        input_file = "proposals.csv",
                        output_file = "candidates.csv",
                        num_objectives = 1,
                        output_folder = "./output")
