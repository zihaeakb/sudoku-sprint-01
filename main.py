"""64-Grid Sudoku Sprint — fast pure-Python solver (v11).

Reads a batch from /input/<id>.in, writes solutions to /output/<id>.out
(one run per test case, as the grader invokes it). Locally it also accepts
`main.py <infile> <outfile>` for testing.

Method: bitmask propagation of naked singles + hidden singles (a digit
with exactly one place left in a row/column/box), then MRV backtracking
with copy-on-branch. The MRV pick is fused into the hidden-single stats
pass, so no separate scan is needed. Branching: MRV with a
lowest-unit-fill degree tie-break, values tried most-constraining
first (ranked by how many 2-candidate peers contain them). Hidden
singles are skipped once <=32 cells are empty (measured optimum).
Hot globals are bound as default arguments (locals are much faster
than global lookups in tight loops). No third-party modules; only
small lookup tables (POPCNT, DIGIT) below.
"""

import os
import sys

FULL = 0x1FF  # nine candidate bits

# popcount for 9-bit masks (list lookup beats the int.bit_count call)
POPCNT = [bin(i).count('1') for i in range(512)]
# single-bit mask -> digit (1..9); 0 unused
DIGIT = [0] * 512
for _d in range(1, 10):
    DIGIT[1 << (_d - 1)] = _d

# cell -> (row, col, box)
RCB = tuple((i // 9, i % 9, (i // 27) * 3 + (i % 9) // 3) for i in range(81))

# 27 units: 9 rows, 9 columns, 9 boxes; each a tuple of 9 cells.
UNITS = tuple(
    tuple(r * 9 + c for c in range(9)) for r in range(9)
) + tuple(
    tuple(r * 9 + c for r in range(9)) for c in range(9)
) + tuple(
    tuple((br * 3 + dr) * 9 + bc * 3 + dc for dr in range(3) for dc in range(3))
    for br in range(3) for bc in range(3)
)

# Peers of each cell: the 20 other cells sharing its row, column or box.
_PEERS = []
for _i in range(81):
    _r, _c = _i // 9, _i % 9
    _b = (_r // 3) * 3 + _c // 3
    _s = set()
    for _k in range(9):
        _s.add(_r * 9 + _k)
        _s.add(_k * 9 + _c)
    for _dr in range(3):
        for _dc in range(3):
            _s.add((_b // 3 * 3 + _dr) * 9 + (_b % 3) * 3 + _dc)
    _s.discard(_i)
    _PEERS.append(tuple(_s))
PEERS = tuple(_PEERS)

LCV_ASC = False  # most-constraining value first (measured faster than least-first)

# Below this many empty cells, hidden singles never change the search
# tree on the practice sets (measured), so skip the stats pass there
# and take the cheap MRV-only scan instead.
HIDDEN_MIN_EMPTIES = 32


def _mrv_scan(grid, rm, cm, bm, empt, _RCB=RCB, _FULL=FULL, _POPCNT=POPCNT):
    """Cheapest MRV pick: candidate count only, no hidden-single stats."""
    best_idx = -1
    best_cand = 0
    best_count = 10
    for idx in range(len(empt)):
        c = empt[idx]
        r, cc, b = _RCB[c]
        cand = _FULL & ~(rm[r] | cm[cc] | bm[b])
        cnt = _POPCNT[cand]
        if cnt < best_count:
            best_count = cnt
            best_idx = idx
            best_cand = cand
            if cnt == 2:
                break
    return best_idx, best_cand


def _propagate(grid, rm, cm, bm, empt, _RCB=RCB, _FULL=FULL, _UNITS=UNITS, _POPCNT=POPCNT, _DIGIT=DIGIT):
    """Naked (+ hidden) singles to fixpoint. `empt` trimmed in place.

    Returns (True, best_idx, best_cand): the MRV cell's index into `empt`
    and its candidate mask; or (False, -1, 0) on contradiction. The MRV
    comes from the final stats pass (current because no hidden single
    followed it), or from a cheap MRV-only scan when hidden is skipped.
    Cells assigned by hidden singles stay in `empt` until the next naked
    pass, which drops them (grid[c] check).
    """
    _fill = None
    while True:
        n = len(empt)
        changed = True
        while changed:
            changed = False
            i = 0
            while i < n:
                c = empt[i]
                if grid[c]:
                    n -= 1
                    empt[i] = empt[n]
                    continue
                r, cc, b = _RCB[c]
                cand = _FULL & ~(rm[r] | cm[cc] | bm[b])
                if not cand:
                    return False, -1, 0
                if cand & (cand - 1) == 0:
                    grid[c] = _DIGIT[cand]
                    rm[r] |= cand
                    cm[cc] |= cand
                    bm[b] |= cand
                    n -= 1
                    empt[i] = empt[n]
                    changed = True
                else:
                    i += 1
        del empt[n:]
        if len(empt) <= HIDDEN_MIN_EMPTIES:
            best_idx, best_cand = _mrv_scan(grid, rm, cm, bm, empt)
            return True, best_idx, best_cand
        # Stats pass: per-unit digit occurrence (for hidden singles) and
        # the MRV pick, in one scan over the remaining empty cells.
        once = [0] * 27
        twice = [0] * 27
        best_idx = -1
        best_cand = 0
        best_count = 10
        best_deg = 99
        if _fill is None:
            _fill = [_POPCNT[v] for v in rm] + \
                    [_POPCNT[v] for v in cm] + \
                    [_POPCNT[v] for v in bm]
        for idx in range(len(empt)):
            c = empt[idx]
            r, cc, b = _RCB[c]
            m = _FULL & ~(rm[r] | cm[cc] | bm[b])
            twice[r] |= once[r] & m
            once[r] |= m
            u = 9 + cc
            twice[u] |= once[u] & m
            once[u] |= m
            u = 18 + b
            twice[u] |= once[u] & m
            once[u] |= m
            cnt = _POPCNT[m]
            if cnt < best_count:
                best_count = cnt
                best_idx = idx
                best_cand = m
                best_deg = _fill[r] + _fill[9 + cc] + _fill[18 + b]
            elif cnt == best_count:
                _deg = _fill[r] + _fill[9 + cc] + _fill[18 + b]
                if _deg < best_deg:
                    best_deg = _deg
                    best_idx = idx
                    best_cand = m
        assigned = False
        for u in range(27):
            if u < 9:
                placed = rm[u]
            elif u < 18:
                placed = cm[u - 9]
            else:
                placed = bm[u - 18]
            h = once[u] & ~twice[u] & ~placed
            if not h:
                continue
            cells = _UNITS[u]
            while h:
                bit = h & -h
                h ^= bit
                for c in cells:
                    if grid[c]:
                        continue
                    r, cc, b = _RCB[c]
                    m = _FULL & ~(rm[r] | cm[cc] | bm[b])
                    if m & bit:
                        grid[c] = _DIGIT[bit]
                        rm[r] |= bit
                        cm[cc] |= bit
                        bm[b] |= bit
                        assigned = True
                        break
                else:
                    return False, -1, 0
        if not assigned:
            return True, best_idx, best_cand


def _search(grid, rm, cm, bm, empt, _FULL=FULL, _PEERS=PEERS, _RCB=RCB, _POPCNT=POPCNT):
    """Propagate, then branch on the MRV cell _propagate already picked."""
    ok, best_idx, best_cand = _propagate(grid, rm, cm, bm, empt)
    if not ok:
        return None
    if not empt:
        return grid
    c = empt[best_idx]
    r, cc, b = RCB[c]
    rest = empt[:]
    rest[best_idx] = rest[-1]
    rest.pop()
    m = best_cand
    if m & (m - 1):
        # LCV: rank candidate values by how many empty peers contain
        # them; try the least (or most) constraining first.
        _peer_cands = []
        for _p in _PEERS[c]:
            if not grid[_p]:
                _r2, _cc2, _b2 = _RCB[_p]
                _m = _FULL & ~(rm[_r2] | cm[_cc2] | bm[_b2])
                if _POPCNT[_m] == 2:
                    _peer_cands.append(_m)
        _scored = []
        _mm = m
        while _mm:
            _bit = _mm & -_mm
            _mm ^= _bit
            _cnt = 0
            for _pc in _peer_cands:
                if _pc & _bit:
                    _cnt += 1
            _scored.append((_cnt, _bit))
        _scored.sort(reverse=not LCV_ASC)
        _order = [_b for _, _b in _scored]
    else:
        _order = [m]
    for bit in _order:
        g2 = grid[:]
        g2[c] = DIGIT[bit]
        r2 = rm[:]
        r2[r] |= bit
        c2 = cm[:]
        c2[cc] |= bit
        b2 = bm[:]
        b2[b] |= bit
        solved = _search(g2, r2, c2, b2, rest[:])
        if solved is not None:
            return solved
    return None


def solve_line(line):
    """Solve one 81-digit grid (bytes). Returns 81 bytes, or None."""
    grid = [c - 48 for c in line]
    rm = [0] * 9
    cm = [0] * 9
    bm = [0] * 9
    empt = []
    for i, v in enumerate(grid):
        if v:
            bit = 1 << (v - 1)
            r, cc, b = RCB[i]
            rm[r] |= bit
            cm[cc] |= bit
            bm[b] |= bit
        else:
            empt.append(i)
    solved = _search(grid, rm, cm, bm, empt)
    if solved is None:
        return None
    return bytes(v + 48 for v in solved)


def solve_batch(data):
    """data: input file bytes. Returns output file bytes."""
    lines = data.split(b"\n")
    n = int(lines[0])
    out = []
    for k in range(n):
        solved = solve_line(lines[1 + k])
        if solved is None:
            # Should not happen (every grid has exactly one solution);
            # echo the input so the output shape stays valid.
            out.append(lines[1 + k])
        else:
            out.append(solved)
    return b"\n".join(out) + b"\n"


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        # Grader layout: the only file in the input dir, same id out to
        # the output dir. Under the process driver the mounts are
        # stand-in env vars; under docker they are /input and /output.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = os.listdir(in_dir)
        name = names[0]
        in_path = os.path.join(in_dir, name)
        # The answer file is <id>.out for input <id>.in.
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        out_path = os.path.join(out_dir, out_name)
    with open(in_path, "rb") as f:
        data = f.read()
    result = solve_batch(data)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(result)


if __name__ == "__main__":
    main(sys.argv)
