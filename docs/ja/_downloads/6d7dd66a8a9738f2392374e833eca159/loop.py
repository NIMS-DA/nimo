import nimo

candidates = [["x1", "x2", "y"]]
for i in range(10):
    for j in range(3):
        candidates.append([i / 10, j / 2, None])


def evaluate(x1, x2):
    return 1 - (x1 - 0.3) ** 2 - (x2 - 0.5) ** 2


for cycle in range(3):
    batch = nimo.selection(method = "RE" if cycle == 0 else "PHYSBO",
                           input_file = candidates,
                           output_file = None,
                           num_objectives = 1,
                           num_proposals = 5 if cycle == 0 else 2,
                           re_seed = 7)
    values = [evaluate(x1, x2) for action, x1, x2 in batch[1:]]
    nimo.output_update(input_file = batch,
                       output_file = candidates,
                       num_objectives = 1,
                       objective_values = values)
    print(cycle + 1, max(row[-1] for row in candidates[1:] if row[-1] is not None))

assert sum(row[-1] is not None for row in candidates[1:]) == 9
