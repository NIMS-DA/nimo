import nimo

nimo.selection(method = "ES",
               input_file = "candidates.csv",
               output_file = "proposals.csv",
               num_objectives = 2,
               num_proposals = 2)

conditions = nimo.proposed_conditions(input_file = "proposals.csv")
print(conditions)  # [[1.0, 0.0], [1.0, 1.0]]

values = [[10, 15],
          [18,  9]]

nimo.output_update(input_file = "proposals.csv",
                   output_file = "candidates.csv",
                   num_objectives = 2,
                   objective_values = values)
