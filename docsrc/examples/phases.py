import nimo

pool = [["temperature", "pressure", "phase"]]
for t in (-10, 0, 10):
    for p in (1, 2, 3):
        label = "solid" if t == -10 else "liquid" if t == 10 else None
        pool.append([t, p, label])

batch = nimo.selection(method = "PDC",
                       input_file = pool,
                       output_file = None,
                       num_objectives = 1,
                       num_proposals = 1)
print(batch)
assert batch[1][1] == 0
