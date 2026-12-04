# The 64-Grid Sudoku Sprint

Fast pure-Python Sudoku solver for the make.fun bounty
`u-ziyang-jin-the-64-grid-sudoku-sprint-3dd6ea5a`.

`main.py` reads a batch from `/input/<id>.in` (first line N, then N lines
of 81 digits, 0 = empty) and writes the N solved grids to
`/output/<id>.out`. Method: bitmask propagation of naked singles +
hidden singles, then MRV backtracking with copy-on-branch. Standard
library only; runs under Python 3.13.

Local check against the kit's public examples:

```
python3 main.py <input.in> <output.out>
```

## License

MIT — see LICENSE.
