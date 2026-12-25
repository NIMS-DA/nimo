import nimo

pool = [["x", "y0", "y1"]]
for i in range(15):
    y = [i / 10, (i - 4) ** 2] if i < 8 else [None, None]
    pool.append([i] + y)

batch = nimo.selection(method = "BLOX",
                       input_file = pool,
                       output_file = None,
                       num_objectives = 2,
                       num_proposals = 2,
                       blox_batch_mode = "fixed")
values = [[x / 10, (x - 4) ** 2] for action, x in batch[1:]]
nimo.output_update(input_file = batch,
                   output_file = pool,
                   num_objectives = 2,
                   objective_values = values)
assert all(pool[action + 1][1:] == y for (action, x), y in zip(batch[1:], values))
