#!/usr/bin/env python3
"""Exact minimum vertex cover size for batches of undirected graphs.

Interface (both supported):
  * If /input/*.in files exist, each is solved to /output/<id>.out.
  * Otherwise the batch is read from stdin and answers go to stdout.

Input:  T, then per graph "N M" followed by M lines "u v" (N <= 40, T <= 64).
Output: one exact minimum vertex cover size per line.

Method (pure standard library, bitmask graphs):
  * split into connected components, drop isolated vertices;
  * bipartite components: Koenig's theorem -> maximum matching (Kuhn);
  * dense components: complement is sparse, so solve maximum independent
    set as a maximum clique in the complement (Tomita MCQ colouring bound);
  * sparse components: branch and bound on a maximum-degree vertex
    (take it, or take all its neighbours) with leaf / triangle degree-2
    reductions, an edges/max-degree lower bound, component splitting
    and memoisation on the vertex mask.
"""
import os
import sys
sys.setrecursionlimit(10000)


def bits(mask):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def bipartite_cover(adj, mask, verts):
    """Return exact cover size if the component is bipartite, else None."""
    color = {}
    for s in verts:
        if s in color:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            v = stack.pop()
            for u in bits(adj[v] & mask):
                c = color.get(u)
                if c is None:
                    color[u] = color[v] ^ 1
                    stack.append(u)
                elif c == color[v]:
                    return None
    # Maximum matching (Kuhn) from colour-0 side; size == min cover.
    match_r = {}

    def augment(v, seen):
        for u in bits(adj[v] & mask):
            if u in seen:
                continue
            seen.add(u)
            w = match_r.get(u)
            if w is None or augment(w, seen):
                match_r[u] = v
                return True
        return False

    # Greedy matching first, then augment only the still-unmatched side.
    matched_l = set()
    for v in verts:
        if color[v] == 0:
            for u in bits(adj[v] & mask):
                if u not in match_r:
                    match_r[u] = v
                    matched_l.add(v)
                    break
    size = len(match_r)
    for v in verts:
        if color[v] == 0 and v not in matched_l and augment(v, set()):
            size += 1
    return size


def max_clique_size(adj, verts):
    """Tomita MCQ maximum clique on the graph given by adj over verts."""
    # Relabel to 0..k-1, order by degree descending.
    idx = {v: i for i, v in enumerate(verts)}
    k = len(verts)
    cadj = [0] * k
    for v in verts:
        m = 0
        for u in bits(adj[v]):
            j = idx.get(u)
            if j is not None and j != idx[v]:
                m |= 1 << j
        cadj[idx[v]] = m
    order = sorted(range(k), key=lambda v: -cadj[v].bit_count())

    # Greedy clique lower bound.
    best = 0
    cand = (1 << k) - 1
    size = 0
    while cand:
        v = max(bits(cand), key=lambda x: (cadj[x] & cand).bit_count())
        size += 1
        cand &= cadj[v]
    best = size

    def colour_sort(p):
        ordered = []
        colours = []
        uncoloured = p[:]
        colour = 0
        while uncoloured:
            colour += 1
            avail = uncoloured[:]
            while avail:
                v = avail.pop()
                ordered.append(v)
                colours.append(colour)
                uncoloured.remove(v)
                nv = cadj[v]
                avail = [u for u in avail if not (nv >> u) & 1]
        return ordered, colours

    def expand(rsize, p):
        nonlocal best
        ordered, colours = colour_sort(p)
        for i in range(len(ordered) - 1, -1, -1):
            if rsize + colours[i] <= best:
                return
            v = ordered[i]
            nv = cadj[v]
            new_p = [u for u in ordered[:i] if (nv >> u) & 1]
            if new_p:
                expand(rsize + 1, new_p)
            elif rsize + 1 > best:
                best = rsize + 1

    expand(0, order)
    return best


def sparse_cover(adj, mask):
    """Branch-and-bound exact minimum vertex cover of induced subgraph."""
    memo = {}

    def solve(mask):
        hit = memo.get(mask)
        if hit is not None:
            return hit
        orig = mask
        add = 0
        # Reductions: isolated vertices, leaves, degree-2 triangles.
        while True:
            changed = False
            for v in list(bits(mask)):
                if not (mask >> v) & 1:
                    continue
                nb = adj[v] & mask
                d = nb.bit_count()
                if d == 0:
                    mask &= ~(1 << v)
                    changed = True
                elif d == mask.bit_count() - 1:
                    # Universal vertex: some optimum contains it (the
                    # alternative, all other vertices, costs no less).
                    add += 1
                    mask &= ~(1 << v)
                    changed = True
                elif d == 1:
                    u = nb.bit_length() - 1
                    add += 1
                    mask &= ~(1 << u) & ~(1 << v)
                    changed = True
                elif d == 2:
                    a = (nb & -nb).bit_length() - 1
                    b = (nb ^ (1 << a)).bit_length() - 1
                    if (adj[a] >> b) & 1:
                        # Triangle v-a-b: taking a,b is always safe.
                        add += 2
                        mask &= ~(1 << v) & ~(1 << a) & ~(1 << b)
                        changed = True
            if not changed or not mask:
                break
        if not mask:
            memo[orig] = add
            return add
        # Component split.
        rest = mask
        comps = []
        while rest:
            seed = rest & -rest
            comp = seed
            frontier = seed
            while frontier:
                nxt = 0
                for v in bits(frontier):
                    nxt |= adj[v]
                frontier = nxt & rest & ~comp
                comp |= frontier
            comps.append(comp)
            rest &= ~comp
        if len(comps) > 1:
            total = add + sum(solve(c) for c in comps)
            memo[orig] = total
            return total
        # Branch on a maximum-degree vertex.
        bv, bd, bnb = -1, -1, 0
        deg_sum = 0
        for v in bits(mask):
            nb = adj[v] & mask
            d = nb.bit_count()
            deg_sum += d
            if d > bd:
                bv, bd, bnb = v, d, nb
        lb = -(-deg_sum // (2 * bd)) if bd else 0
        take_v = 1 + solve(mask & ~(1 << bv))
        if take_v <= lb:
            memo[orig] = add + take_v
            return add + take_v
        take_nb = bd + solve(mask & ~(1 << bv) & ~bnb)
        total = add + (take_v if take_v < take_nb else take_nb)
        memo[orig] = total
        return total

    return solve(mask)


def component_cover(adj, mask):
    verts = list(bits(mask))
    k = len(verts)
    if k <= 2:
        return k - 1 if k == 2 else 0
    edges = sum((adj[v] & mask).bit_count() for v in verts) // 2
    if edges == k * (k - 1) // 2:
        return k - 1  # clique
    bip = bipartite_cover(adj, mask, verts)
    if bip is not None:
        return bip
    if edges * 40 > 7 * k * (k - 1):  # density > 0.35: complement clique
        comp_adj = [0] * len(adj)
        for v in verts:
            comp_adj[v] = mask & ~adj[v] & ~(1 << v)
        return k - max_clique_size(comp_adj, verts)
    return sparse_cover(adj, mask)


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    pos = 1
    out = []
    seen = {}
    for _ in range(t):
        if pos + 1 >= len(nums):
            break
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            if pos + 1 >= len(nums):
                break
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            if 0 <= u < n and 0 <= v < n and u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        key = tuple(adj)
        cached = seen.get(key)
        if cached is not None:
            out.append(cached)
            continue
        mask = 0
        for v in range(n):
            if adj[v]:
                mask |= 1 << v
        total = 0
        rest = mask
        while rest:
            seed = rest & -rest
            comp = seed
            frontier = seed
            while frontier:
                nxt = 0
                for v in bits(frontier):
                    nxt |= adj[v]
                frontier = nxt & rest & ~comp
                comp |= frontier
            total += component_cover(adj, comp)
            rest &= ~comp
        seen[key] = str(total)
        out.append(str(total))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = "/input"
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if files:
        os.makedirs("/output", exist_ok=True)
        for name in files:
            with open(os.path.join(in_dir, name), "rb") as fh:
                result = solve_batch(fh.read())
            with open(os.path.join("/output", name[:-3] + ".out"), "w",
                      encoding="ascii", newline="\n") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
