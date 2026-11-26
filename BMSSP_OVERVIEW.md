# BMSSP at a glance

`bmssp(l, B, S)` answers: *starting from the nodes in `S` (whose distances are already
known), find every node whose shortest-path distance is below the bound `B`.*
It does this without fully sorting nodes by distance, which is how it beats Dijkstra's
sorting bottleneck in theory.

```text
BMSSP(l, B, S):
    if l == 0: return BaseCase(B, S)           # tiny Dijkstra from one node, stops after k+1 nodes
    P, W = FindPivots(B, S)                    # k rounds of relaxation; keep only pivots that lead somewhere big
    D = block structure (blocks of M = 2^((l-1)t)), insert P # block size gets smaller at each recursion level
    U = {}
    while D is not empty and U isn't too big (< k·2^(lt)):
        B_i, S_i = D.pull()                    # the M nearest frontier nodes, plus a bound B_i above them
        B'_i, U_i = BMSSP(l-1, B_i, S_i)       # solve that distance slice recursively
        U += U_i
        relax edges out of U_i: far values -> D.insert, near values -> D.batch_prepend
    return B' = min(last B'_i, B),  U + {nodes of W below B'}
```

## The big ideas

- **Divide by distance, not by sorting.** Each recursive call handles a slice of
  distances `[.., B_i)`. Pulling the M nearest values from D only needs a *rough*
  ordering (blocks), not a full sort.
- **Shrink the frontier with pivots.** FindPivots runs `k` Bellman-Ford rounds out from
  `S`. Nodes in small shortest-path trees get their final distances from those rounds
  (they join `U` at the very end, the "nodes of W below B'" step). Only the roots of big
  trees, the pivots, go on into D. Each pivot's tree holds at least `k` of the nodes
  found (`W`), so there are at most `|W|/k` pivots to manage.
- **Recursion levels.** The top call is at level `l = ⌈log₂ n / t⌉`. Each level down
  works on smaller pieces (`M` shrinks by `2^t`) until level 0, a small Dijkstra.
- **Bounded work, with an early stop.** A call stops once it has resolved about
  `k·2^(lt)` nodes. It then returns a smaller bound `B'`: "everything below `B'` is
  done", and its caller handles the rest.
- **Two ways back into D.** After a slice is solved, its outgoing edges are relaxed:
  - values at or above `B_i` are inserted into D normally;
  - values below `B_i`, together with pulled nodes that weren't finished, are smaller
    than everything left in D, so they're batch-prepended to the front cheaply.

Parameters: `k = ⌊log₂^(1/3) n⌋`, `t = ⌊log₂^(2/3) n⌋`. The full version, with the
paper's line numbers, is `bmssp()` in [`unsorted_search.py`](unsorted_search.py).
Source: Duan et al., [*Breaking the Sorting Barrier for Directed Single-Source Shortest
Paths*](https://arxiv.org/abs/2504.17033), Algorithm 3.
