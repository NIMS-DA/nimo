import nimo

proposals = [
    ["actions", "x1", "x2"],
    [0, 1, 0],
    [2, 1, 1],
]

# Single objective
candidates = [
    ["x1", "x2", "y1"],
    [1, 0,   None],
    [1, 0.5, 12],
    [1, 1,   None],
]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 1,
                   objective_values = [10, 18])

# Check single
assert candidates[1:] == [[1, 0, 10], [1, 0.5, 12], [1, 1, 18]]

# Multiple objectives
candidates = [
    ["x1", "x2", "y1", "y2"],
    [1, 0,   None, None],
    [1, 0.5, 12,   20],
    [1, 1,   None, None],
]

values = [[10, 15],
          [18,  9]]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 2,
                   objective_values = values)

# Check multiple
expected = [[1, 0, 10, 15], [1, 0.5, 12, 20], [1, 1, 18, 9]]
assert candidates[1:] == expected

# Repeat measurement
proposals = [["actions", "x1", "x2"],
             [0, 1, 0]]

candidates = [["x1", "x2", "y1", "y2"],
              [1, 0, 10, None]]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 2,
                   objective_values = [[11, 15]],
                   overwrite = True)
print(candidates[1])  # [1, 0, 11, 15]

# Check replacement
assert candidates[1] == [1, 0, 11, 15]

# Fill empty cells
candidates = [["x1", "x2", "y1", "y2"],
              [1, 0, 10, None]]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 2,
                   objective_values = [[11, 15]],
                   overwrite = False)
print(candidates[1])  # [1, 0, 10, 15]

# Check preservation
assert candidates[1] == [1, 0, 10, 15]

# Match by conditions
candidates = [
    ["x1", "x2", "y1", "y2"],
    [1, 0,   None, None],
    [1, 0.5, 12,   20],
    [1, 1,   None, None],
]

results = [
    ["x1", "x2", "y1", "y2"],
    [1, 1, 18,  9],
    [1, 0, 10, 15],
]

nimo.insert_objectives(input_file = results,
                       output_file = candidates,
                       num_objectives = 2)

# Check matching
assert candidates[1:] == expected
print(candidates)
