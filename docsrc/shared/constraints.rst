.. code-block:: python

   limited_candidates = [candidates[0]]
   for row in candidates[1:]:
       x1, x2 = row[:2]
       if x1 + x2 <= 1.5:
           limited_candidates.append(row)
