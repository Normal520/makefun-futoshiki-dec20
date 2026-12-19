#!/usr/bin/env python3
"""Fast Futoshiki solver: bitmask domains + MRV backtracking.

Reads a batch of puzzles (T, then per puzzle 'N K', grid, K inequalities
'r1 c1 r2 c2' meaning grid[r1][c1] < grid[r2][c2]) and writes each solved
grid as N lines of space-separated integers.

Modes:
  - If /input exists and holds *.in files: solve each to /output/<id>.out
  - Otherwise: read stdin, write stdout.
"""
import os
import sys

sys.setrecursionlimit(10000)

_POPCOUNT = [bin(i).count("1") for i in range(256)]


def solve_one(n, grid, cons):
    """grid: flat list length n*n (0 = empty). cons: list of (a, b) cell
    indices meaning grid[a] < grid[b]. Returns flat solved list."""
    m = n * n
    full = (1 << n) - 1  # bit (v-1) set <=> value v allowed

    preds = [[] for _ in range(m)]   # cells that must be < cell
    succs = [[] for _ in range(m)]   # cells that must be > cell
    for a, b in cons:
        succs[a].append(b)
        preds[b].append(a)

    # Longest inequality chain through each cell bounds its value:
    # value >= 1 + longest chain of predecessors,
    # value <= n - longest chain of successors.
    lo = [0] * m
    hi = [0] * m

    def chain(cell, nxt, memo):
        v = memo[cell]
        if v:
            return v
        memo[cell] = 1  # guard; constraints form a DAG (unique solution)
        best = 0
        for nb in nxt[cell]:
            d = chain(nb, nxt, memo)
            if d > best:
                best = d
        memo[cell] = best + 1
        return best + 1

    down = [0] * m  # longest chain starting at cell (following succs)
    up = [0] * m    # longest chain ending at cell (following preds)
    static_mask = [0] * m
    for cell in range(m):
        lo[cell] = chain(cell, preds, up)
        hi[cell] = n - chain(cell, succs, down) + 1
        mask = 0
        for v in range(lo[cell], hi[cell] + 1):
            mask |= 1 << (v - 1)
        static_mask[cell] = mask

    # gt[v] = mask of values > v ; lt[v] = mask of values < v  (v in 1..n)
    gt = [0] * (n + 2)
    lt = [0] * (n + 2)
    for v in range(1, n + 1):
        gt[v] = full & ~((1 << v) - 1)
        lt[v] = (1 << (v - 1)) - 1

    # Row/column peers and units for propagation.
    peers = []
    for cell in range(m):
        r, c = divmod(cell, n)
        peers.append([r * n + cc for cc in range(n) if cc != c] +
                     [rr * n + c for rr in range(n) if rr != r])
    units = ([[r * n + c for c in range(n)] for r in range(n)] +
             [[r * n + c for r in range(n)] for c in range(n)])

    popcount = _POPCOUNT  # masks are < 256 (n <= 8): table lookup

    def propagate(domains, stack):
        """Shrink domains to a fixpoint. Mutates `domains`; returns False
        on contradiction. Rules: singleton eliminates its value from
        row/column peers; inequality arc consistency (pred < max(cell),
        succ > min(cell)); hidden singles in each row/column."""
        in_stack = bytearray(m)
        for cell in stack:
            in_stack[cell] = 1
        while True:
            while stack:
                cell = stack.pop()
                in_stack[cell] = 0
                mask = domains[cell]
                if not mask:
                    return False
                if mask & (mask - 1) == 0:  # singleton
                    for peer in peers[cell]:
                        pm = domains[peer]
                        if pm & mask:
                            pm &= ~mask
                            if not pm:
                                return False
                            domains[peer] = pm
                            if not in_stack[peer]:
                                in_stack[peer] = 1
                                stack.append(peer)
                lo_mask = lt[mask.bit_length()]            # values < max
                hi_mask = gt[(mask & -mask).bit_length()]  # values > min
                for p in preds[cell]:
                    pm = domains[p]
                    nm = pm & lo_mask
                    if nm != pm:
                        if not nm:
                            return False
                        domains[p] = nm
                        if not in_stack[p]:
                            in_stack[p] = 1
                            stack.append(p)
                for s in succs[cell]:
                    sm = domains[s]
                    nm = sm & hi_mask
                    if nm != sm:
                        if not nm:
                            return False
                        domains[s] = nm
                        if not in_stack[s]:
                            in_stack[s] = 1
                            stack.append(s)
            # Hidden singles: a value placeable in only one cell of a
            # row/column must go there.
            forced = -1
            forced_bit = 0
            for unit in units:
                placed = 0
                for cell in unit:
                    dm = domains[cell]
                    if dm & (dm - 1) == 0:
                        placed |= dm
                missing = full & ~placed
                while missing and forced < 0:
                    bit = missing & -missing
                    missing ^= bit
                    spot = -1
                    for cell in unit:
                        if domains[cell] & bit:
                            if spot >= 0:
                                spot = -2
                                break
                            spot = cell
                    if spot == -1:
                        return False
                    if spot >= 0 and domains[spot] != bit:
                        forced = spot
                        forced_bit = bit
                if forced >= 0:
                    break
            if forced < 0:
                return True
            domains[forced] = forced_bit
            stack.append(forced)

    def search(domains):
        # MRV branch on the smallest non-singleton domain.
        best_cell = -1
        best_mask = 0
        best_cnt = n + 1
        for cell in range(m):
            cnt = popcount[domains[cell]]
            if 1 < cnt < best_cnt:
                best_cnt = cnt
                best_cell = cell
                best_mask = domains[cell]
                if cnt == 2:
                    break
        if best_cell < 0:
            return domains  # all singletons: solved
        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            child = domains[:]
            child[best_cell] = bit
            if propagate(child, [best_cell]):
                solved = search(child)
                if solved is not None:
                    return solved
        return None

    domains = [static_mask[cell] if not grid[cell] else 1 << (grid[cell] - 1)
               for cell in range(m)]
    if propagate(domains, list(range(m))):
        solved = search(domains)
        if solved is not None:
            return [mask.bit_length() for mask in solved]
    return grid  # unreachable for valid puzzles with a unique solution


def solve_batch(data):
    """data: bytes of the whole input. Returns output text."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos], nums[pos + 1], nums[pos + 2], nums[pos + 3]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        solved = solve_one(n, grid, cons)
        for r in range(n):
            out_lines.append(" ".join(map(str, solved[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def main():
    in_dir = "/input"
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if files:
        os.makedirs("/output", exist_ok=True)
        try:
            os.chmod("/output", 0o755)
        except OSError:
            pass
        for name in files:
            with open(os.path.join(in_dir, name), "rb") as fh:
                result = solve_batch(fh.read())
            out_path = os.path.join("/output", name[:-3] + ".out")
            with open(out_path, "w") as fh:
                fh.write(result)
            try:
                os.chmod(out_path, 0o644)
            except OSError:
                pass
    else:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
