import nimo

candidates = [
    ["x", "y0", "y1", "y2", "y3", "y4"],
    [0,    8,   12,   14,   18,   16],
    [1,   12,   "",   "",   14,   ""],
    [2,    9,   10,   13,   17,   12],
    [3,   11,   "",   "",   15,   ""],
    [4,   10,   "",   "",   "",   ""],
    [5,   "",   "",   "",   "",   ""],
    [6,   "",   "",   "",   "",   ""],
]

batch = nimo.selection(method = "PTR",
                       input_file = candidates,
                       output_file = None,
                       num_objectives = 5,
                       objective_indices = [0, 3],
                       num_proposals = 1,
                       ptr_ranges = [[9, 12], [15, 20]],
                       partial_observations = True,
                       repropose_partial = False)
print(batch)
assert batch[1][0] in (5, 6)
