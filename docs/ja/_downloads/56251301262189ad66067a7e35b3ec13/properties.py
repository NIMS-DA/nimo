import nimo

candidates = [
    ["x", "y0", "y1", "y2", "y3", "y4"],
    [0,    8,   12,   14,   18,   16],
    [1,   12,   "",   "",   14,   ""],
    [2,    9,   10,   13,   17,   12],
    [3,   11,   "",   "",   15,   ""],
    [4,   "",   "",   "",   "",   ""],
    [5,   "",   "",   "",   "",   ""],
    [6,   "",   "",   "",   "",   ""],
]

proposals = nimo.selection(method = "PHYSBO",
                           input_file = candidates,
                           output_file = None,
                           num_objectives = 5,
                           objective_indices = [0, 3],
                           num_proposals = 1)
print(proposals)

# Record measurements
values = [10, "", "", 20, ""]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 5,
                   objective_values = values)

# Check the proposed row
action = proposals[1][0]
assert action in (4, 5, 6)
assert candidates[action + 1][1:] == values

# Request two experiments
proposals = nimo.selection(method = "PHYSBO",
                           input_file = candidates,
                           output_file = None,
                           num_objectives = 5,
                           objective_indices = [0, 3],
                           num_proposals = 2)
print(proposals)

# Record two experiments
values = [[10, "", "", 20, ""],
          [15, "", "", 30, ""]]

nimo.output_update(input_file = proposals,
                   output_file = candidates,
                   num_objectives = 5,
                   objective_values = values)

# Check both rows
assert {row[0] for row in proposals[1:]} == {4, 5, 6} - {action}
for proposal, measured in zip(proposals[1:], values):
    assert candidates[proposal[0] + 1][1:] == measured
