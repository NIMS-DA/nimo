values = [10, 15, 15, 20, 15]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 5,
                   objective_values = values)

# Check all five properties
assert candidates[proposals[1][0] + 1][1:] == values
