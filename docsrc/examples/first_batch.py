import nimo

candidates = [
    ["x1", "x2", "y1", "y2"],
    [1,   0,   None, None],
    [1,   0.5, 12,   20],
    [1,   1,   "",   ""],
    [0.5, 0,   None, None],
    [0.5, 0.5, None, None],
    [0.5, 1,   5,    8],
    [0,   0,   None, None],
    [0,   0.5, None, None],
    [0,   1,   23,   2],
]

proposals = nimo.selection(method = "ES",
                           input_file = candidates,
                           output_file = None,
                           num_objectives = 2,
                           num_proposals = 2)
print(proposals)  # [['actions', 'x1', 'x2'], [0, 1.0, 0.0], [2, 1.0, 1.0]]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 2,
                   objective_values = [[10, 15], [18, 9]])
print(candidates[1])  # [1, 0, 10, 15]
print(candidates[3])  # [1, 1, 18, 9]
