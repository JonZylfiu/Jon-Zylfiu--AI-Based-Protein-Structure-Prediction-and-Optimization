# Protein Structure Prediction on the 2D HP Lattice

Simulated Annealing, Beam Search and a hybrid of the two (Beam Search, then SA
from its best folds) for folding protein sequences on a 2D square lattice, with
an experimental comparison on sequences of 50–300 residues.

## How to run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest              # correctness tests
.venv/bin/python main.py      # experiments: ~20 minutes, writes results/
```

To fold your own sequence with all three algorithms:

```bash
.venv/bin/python main.py --sequence ACDEFGHIKLMNPQRSTVWY --beam-width 50 --sa-iterations 10000
```

| Option | Meaning | Default |
|---|---|---|
| `--sequence` | Amino acid sequence (one-letter codes); its length is the protein length | none: run the experiments |
| `--beam-width` | Beam Search width B (its computational budget) | 50 |
| `--sa-iterations` | SA iteration budget | 10000 |
| `--sa-starts` | Hybrid: number of SA runs K, one from each of the K best Beam Search folds | 5 |
| `--hybrid-sa-iterations` | Hybrid: SA iterations I per run | 2000 |
| `--seed` | Random seed for SA and the hybrid | 0 |
| `--hh`, `--hp`, `--pp` | Contact energies for H-H, H-P and P-P pairs | −1, 0, 0 |

For each algorithm it prints the energy, whether the fold is valid, the
candidates explored (valid and invalid), pruned folds (Beam Search and the
hybrid), SA runs and iterations used (hybrid), time, peak
memory, and the fold both as moves (`R`, `U`, `L`, `D` per bond) and as
coordinates. It also saves plots to `results/custom_fold_beam.png`,
`results/custom_fold_sa.png`, `results/custom_fold_hybrid.png` and
`results/custom_convergence.png`. Invalid letters or parameters give a short
error message. The hybrid uses `--beam-width`, `--sa-starts`,
`--hybrid-sa-iterations` and `--seed`.

The input is amino acid letters, not H/P letters: `H` is histidine, which is
polar, so `--sequence HHPP` becomes `PPHH` (P is proline, which is hydrophobic).

| Path | Contents |
|---|---|
| `shared/encoding.py` | Amino acid → H/P conversion |
| `shared/lattice.py` | Fold validity, straight fold, pivot move, fold as moves |
| `shared/energy.py` | Energy function |
| `shared/metrics.py` | Time, memory and candidate counting decorator |
| `shared/visualization.py` | Fold plot and comparison charts |
| `sa/simulated_annealing.py` | Simulated Annealing |
| `beam/beam_search.py` | Beam Search |
| `hybrid/hybrid_search.py` | Hybrid: Beam Search, then SA from its best folds |
| `experiments.py` | Experiment runner |
| `main.py` | Command line: run the experiments or fold one sequence |
| `tests/test_project.py` | Correctness tests |
| `results/` | Generated CSV, summary table and plots |
| `data/proteinas_test.csv` | Dataset: 4,000 protein sequences, 50–300 residues |

---

## 1. Problem description

A protein is a chain of amino acids that folds into a 3D shape. Predicting that
shape from the sequence is hard because the number of possible shapes grows
exponentially with the length of the chain, so exhaustive search is impossible
even for short proteins. The goal of this project is to search that space
efficiently and find a low-energy structure for a given sequence, using two
different algorithms and a hybrid of them, and to compare all three on solution
quality and cost.

## 2. HP model and protein representation

We use the **2D Hydrophobic-Polar (HP) lattice model**, a standard simplified
model of protein folding.

**Sequence.** Each amino acid is reduced to one of two types
(`shared/encoding.py`):

| Type | Amino acids |
|---|---|
| H (hydrophobic) | G A P V L I M F Y W |
| P (polar) | S T C N Q K H R D E |

Any other letter, or an empty sequence, is rejected with an error.

**Structure.** A fold is a list of `(x, y)` integer coordinates, one per
residue, in sequence order. Example: `HPPH` folded into a square is
`[(0, 0), (1, 0), (1, 1), (0, 1)]`.

**Validity** (`is_valid_fold` in `shared/lattice.py`). A fold is valid when:

1. it has one coordinate per residue,
2. consecutive residues are exactly one grid step apart (Manhattan distance 1),
   so the chain is connected, and
3. no two residues occupy the same cell (checked by comparing the number of
   distinct coordinates with the chain length).

All three algorithms only ever keep valid folds; invalid candidates are counted and
discarded.

## 3. Energy / fitness function

The energy follows the structure suggested in the assignment
(`shared/energy.py`):

```
E(S) = E_interaction + E_collision + E_structure
```

| Term | Definition | Default weight |
|---|---|---|
| E_interaction | Sum over pairs of residues that are lattice neighbours but **not** consecutive in the chain (`|i - j| > 1`). H-H pairs score `hh`, H-P pairs `hp`, P-P pairs `pp`. | hh = −1, hp = 0, pp = 0 |
| E_collision | `collision` × number of residue pairs sharing a cell | 10 |
| E_structure | `compactness` × radius of gyration | 0 |

The weights live in the `EnergyParams` dataclass, so they can be changed as an
input. With the default parameters (`STANDARD_HP`) and a valid fold, the
collision and structure terms are zero, and the function reduces to the
standard HP energy:

```
E = −(number of non-consecutive H-H contacts)
```

Lower energy is better: a fold with more H residues touching each other has a
"hydrophobic core", which is what real proteins form in water. Consecutive
residues are always neighbours, so they are excluded; otherwise every fold
would get the same free contacts. Each contact is counted once by only looking
right and up from each residue.

Examples (all in the tests): `HPPH` as a square has E = −1; `HH` has E = 0;
`HHHH` as a square has E = −1 (only residues 0 and 3 count).

## 4. Simulated Annealing

`sa/simulated_annealing.py`. SA is a local search that sometimes accepts worse
solutions, so it can escape local optima.

1. **Start** from the straight chain `(0,0), (1,0), …, (n−1,0)` (energy 0),
   or from a given complete fold (`start=`, used by the hybrid). A start fold
   that is incomplete or invalid is rejected with an error.
2. **Neighbour move (pivot move):** pick a random residue `k` between 1 and
   n−2 and rotate every residue after it by 90° (clockwise or anticlockwise,
   chosen at random) around residue `k`. The chain stays connected by
   construction; it may overlap itself, so the result is checked with
   `is_valid_fold` and rejected if invalid.
3. **Acceptance (Metropolis rule):** a valid candidate with energy change Δ is
   accepted if Δ ≤ 0, otherwise with probability `exp(−Δ / T)`.
4. **Cooling:** geometric, `T ← α·T`, from `T0 = 2.0` to `Tf = 0.01` over
   exactly `max_iterations` steps, with `α = (Tf / T0)^(1 / max_iterations)`.
   So `max_iterations` is the computational budget, and a larger budget means
   slower cooling.
5. **Result:** the best fold seen during the whole run.

At T = 2 a move that loses one contact (Δ = +1) is accepted with probability
e^(−0.5) ≈ 0.61 (exploration); at T = 0.01 it is effectively never accepted
(exploitation). The run is reproducible: the same `seed` gives the same result.

**Why SA fits this problem:** the energy landscape has many local optima (a
fold can be stuck with no improving move), and SA's random acceptance of worse
moves lets it climb out of them. It needs only O(n) memory and works on any
length.

## 5. Beam Search

`beam/beam_search.py`. Beam Search builds the fold one residue at a time and
keeps only the best B partial folds at each step.

1. **Start:** residue 0 at `(0, 0)`, residue 1 at `(1, 0)`.
2. **Expand:** for every partial fold in the beam, try placing the next residue
   in each of the 4 neighbouring cells of the last residue. A cell that is
   already occupied is rejected immediately (counted as invalid).
3. **Evaluate:** score each new partial fold with the energy of the residues
   placed so far. Ties are broken by the area of the fold's bounding box
   (smaller = more compact, which leaves more room for future contacts).
4. **Select:** sort the children and keep the best B (`beam_width`). The rest
   are counted as `pruned`.
5. **Repeat** until all n residues are placed and return the best complete
   fold.

If every fold in the beam were trapped (no free neighbour), the search raises
an error and asks for a wider beam, rather than return an incomplete fold. This
never happened in our experiments (B = 50), but it can happen with very narrow
beams: a random search found a 36-residue sequence that traps a beam of
width 2 (it is in the tests; width 3 folds it).

**Why Beam Search fits this problem:** the fold is naturally built residue by
residue, and the partial energy is a useful guide, since contacts made early are
never lost. Keeping B candidates instead of one avoids the worst mistakes of a
greedy search, while the fixed width keeps the cost polynomial. It is
deterministic, so one run is enough.

**Weakness of the heuristic:** the partial energy is short-sighted. It only
counts contacts that already exist, so it cannot see that a slightly worse
prefix may leave H residues free to form more contacts later. Such a prefix can
be pruned, and the optimum lost with it. The bounding-box tie-break (prefer
compact folds) reduces this but does not remove it; a wider beam does.

## 6. Hybrid: Beam Search + Simulated Annealing

`hybrid/hybrid_search.py`. The hybrid runs the two existing algorithms one
after the other; it adds no new search logic.

```python
hybrid_search(sequence, beam_width=50, num_sa_starts=5, sa_iterations=2_000, seed=None)
```

1. **Phase 1, Beam Search** (`beam_search`, unchanged): builds complete folds
   with width B (`beam_width`). Besides returning its best fold, it keeps its
   last beam (`final_beam`): up to B complete, valid folds, best first.
2. **Phase 2, selection:** the best K (`num_sa_starts`) folds of that beam are
   the SA starting points. If the beam holds fewer than K folds (very short
   sequences, or B < K), SA runs once per fold, so K never exceeds the folds
   available. SA is not run on every fold Beam Search generated: only on these.
3. **Phase 3, SA** (`simulated_annealing`, unchanged except for the optional
   `start` fold): from each selected fold, run SA for I (`sa_iterations`)
   iterations with the same pivot moves, Metropolis rule and cooling as plain
   SA. Each run gets its own seed, drawn from the hybrid's seed, so the whole
   hybrid is reproducible.
4. **Result:** the best fold over all SA runs, tracked across runs (a test
   checks a case where the third of four runs is the best). Each SA run keeps
   the best fold it visits, including its start, so the hybrid is never worse
   than Beam Search with the same B (also tested).

The hybrid reports `sa_runs` (number of SA runs) and `sa_iterations` (SA
iterations actually used), and they are saved in `results/results.csv` for
every run (1 and 10,000 for plain SA, 0 for Beam Search).

Both phases are called without their timing decorator (`__wrapped__`), so the
hybrid is timed and measured once as a whole and both phases add to the same
candidate counters. Its convergence history is Beam Search's curve followed by
every SA point that beats the best fold found so far.

**Why combining might help.** Beam Search decides on partial folds and never
revisits a decision (§5). SA can change any part of a complete fold, including
the first residues, and can accept worse moves to leave the fold Beam Search
ended in. In the other direction, plain SA spends much of its budget just
making a straight chain compact; starting from a compact Beam Search fold skips
that.

**Why it might not.** On a compact fold most pivot moves cause an overlap, and
a pivot move rotates the whole tail, which is a large change for a compact
fold.

**Budget.** Every SA run stops after exactly I iterations, so the SA phase
costs K·I iterations, about K·I·n operations, on top of one Beam Search run.
Doubling K or I doubles the SA phase's time. In the experiments B = 50 (the
same as Beam Search), K = 5 and I = 2,000, so the SA phase uses 10,000
iterations, the same as one plain SA run. One hybrid run therefore costs about
one Beam Search run plus one SA run. The SA temperatures are the same as plain
SA (T0 = 2.0, Tf = 0.01); they were not tuned for the hybrid.

**Diversity of the starting folds.** The folds in the final beam can never be
duplicates or rotated/mirrored copies of each other (§7), but they can be
almost identical. We measured this: for n ≥ 100, all 50 folds of the final beam
share their first moves (at n = 300, the first 282 of 299), and the 5 best
differ from the best fold in only a few moves (1–6 at n = 300, at most 19 in
the n ≥ 100 proteins we checked). We tried a simple diversity rule:
after the best fold, pick each next start as the beam fold whose moves differ
most from the starts already picked. Over all 18 proteins × 3 seeds it
improved Beam Search's energy by 1 contact in total, against 3 for simply
taking the 5 best: no measurable benefit. The final beam simply contains no
very different folds to choose from (at most 3–20 differing moves for
n ≥ 100, with one exception), and making the beam itself more diverse would
mean changing Beam Search. So the hybrid keeps the simpler rule (the K best
folds).

## 7. Search-space reduction

**Size of the space.** After the first bond is fixed, each further residue has
at most 3 directions (it cannot go back onto the previous residue), so there
are at most 3^(n−2) folds: about 10^23 for n = 50 and 10^142 for n = 300. (The
number of non-overlapping folds is smaller, roughly 2.64^n, but still far too
large to enumerate.)

| Technique | Used in | Effect |
|---|---|---|
| Reject invalid folds immediately | All three | An overlapping candidate is never scored or expanded, so no work is spent on its descendants. |
| Fixed beam width B | Beam Search | Only B folds survive each level, so the work per level is bounded by 4B candidates instead of growing ×3 each level. This changes the cost from exponential, O(3^n), to polynomial, O(n²B). |
| Symmetry breaking | Beam Search | Residue 0 is fixed at the origin (removes translations), the first bond points right (removes the 4 rotations), and the first turn must go up (removes the mirror image). Every fold has 8 equivalent copies under rotation and reflection; we explore only one of them. |
| No duplicate states | Beam Search | Each child is its parent plus one new cell, and different parents differ, so the beam can never contain the same fold twice. No duplicate check is needed. |
| Best-so-far, fixed budget | SA | SA visits exactly `max_iterations` candidates, regardless of n. |
| Search near good folds only | Hybrid | Phase 1 uses all of Beam Search's reductions; phase 2 searches only around the K best complete folds, K·I candidates in total. |

**Measured effect** (from the experiments below): at n = 300, Beam Search
generated 58,820 candidates and pruned about 20,000 valid partial folds, out of
a space of about 10^142, i.e. it examined a fraction of roughly 10^−137 of the
space. SA examined 10,000 candidates per run, and the hybrid 68,820 (Beam
Search's 58,820 plus 10,000 in its SA phase).

**Is pruning safe?** With a beam wider than the whole space, Beam Search is
exhaustive. The test `test_wide_beam_matches_brute_force` checks that, for an
8-residue sequence, an unpruned beam finds the same optimum as trying every
possible walk. So the beam width is the only source of approximation.

## 8. Local improvement

The **pivot move** in SA is the local improvement mechanism: a rotation of part
of the chain around one residue. It always keeps the chain connected; overlaps
are detected by `is_valid_fold` and the move is rejected, so the current fold
is always valid. Improving moves are always accepted, and the best fold is kept,
so the final structure is never worse than any fold SA visited.

Plain Beam Search does not apply local improvement to its result. The hybrid
(§6) does: its SA phase is a local improvement of Beam Search's best complete
folds.

## 9. Time and space complexity

Notation: n = sequence length, B = beam width, I = SA iterations.

### Beam Search

Per level (one new residue), for each of at most B partial folds:

- build the set of occupied cells: O(n)
- try 4 directions; each valid child is a copy of the fold: O(n)

That gives at most 3B valid children per level (one direction always points
back at the previous residue), each scored once by the sort key: energy O(n)
(each residue looks up 2 neighbours in a hash map) plus bounding box O(n).
Sorting 3B children costs O(B log B).

- **Time:** n levels × O(B·n + B log B) = **O(n²·B)** (for log B < n).
- **Space:** the children of one level, 3B folds of n cells: **O(n·B)**.
- **Candidates generated:** about 4·B·(n−2); for B = 50, n = 300 that is
  59,600, matching the measured 58,820 (the first levels hold fewer than B
  folds).

**Effect of B.** Time and memory grow linearly with B. B = 1 is a greedy
search; B ≥ 3^(n−2) is an exhaustive search. A wider beam keeps more
alternatives and gets better or equal energy, at proportionally higher cost.

### Simulated Annealing

Per iteration: pivot move O(n), validity check O(n), energy O(n), all three
linear in n. Everything else is O(1).

- **Time:** **O(I·n)**. It does not depend on the temperatures: cooling
  changes which moves are accepted, not how much each step costs.
- **Space:** current, candidate and best fold: **O(n)**.

**Effect of iterations and cooling.** More iterations cost linearly more time
but let the temperature fall more slowly, giving more time to explore at high T
and to refine at low T. Cooling too fast makes SA behave like a greedy descent
that freezes in a local optimum; cooling too slowly wastes the budget accepting
bad moves.

### Hybrid

Phase 1 is one Beam Search run; phase 2 is K SA runs of I iterations, one after
the other.

- **Time:** O(n²·B) + K·O(I·n) = **O(n²·B + K·I·n)**.
- **Space:** **O(n·B)**: the beam phase dominates. The K start folds take
  O(K·n) ≤ O(n·B) and each SA run needs O(n).
- **Candidates generated:** Beam Search's ≈ 4·B·(n−2) plus exactly K·I (K is
  capped at the number of folds in the final beam).

**Effect of B, K and I.** A larger B gives better starts at O(n²·B) cost; K and
I set the SA budget linearly. With the settings used (K·I = 10,000), the hybrid
costs about one Beam Search run plus one SA run.

### Trade-off

Beam Search's cost grows with n² but its quality scales well. SA's cost per run
is linear in n and fixed by the budget, but with a fixed budget its quality per
residue drops as n grows. The hybrid pays for both: its cost is Beam Search's
plus K SA runs, and it can only be as good as or better than Beam Search. The
measurements below confirm all three.

## 10. Experimental methodology

- **Data:** the first 3 proteins of each length 50, 100, 150, 200, 250 and 300
  in `data/proteinas_test.csv` (18 proteins), converted to H/P.
- **Beam Search:** B = 50, one run per protein (deterministic).
- **Simulated Annealing:** I = 10,000, T0 = 2.0, Tf = 0.01, 5 runs per protein
  with seeds 0–4 (SA is random). We report the mean over seeds and the best
  seed.
- **Hybrid:** B = 50, K = 5 starts, I = 2,000 SA iterations per start (the
  same T0 and Tf), 5 runs per protein with seeds 0–4, reported like SA. Its
  time, memory and candidates include both phases.
- **Metrics** (`shared/metrics.py`): final energy, wall-clock time
  (`perf_counter`), peak Python memory (`tracemalloc`), candidates generated
  (valid and invalid), pruned folds (Beam Search), and a convergence history:
  the best energy so far against the number of candidates explored. Every
  returned fold is checked again with `is_valid_fold`.
- **Aggregation:** each value in the table is the mean over the 3 proteins of
  that length.
- **Environment:** one run on a Mac, Python 3.15. `tracemalloc` slows Python
  code down noticeably (about 3× for both Beam Search and SA in a separate
  check); it is on for all three algorithms, so the comparison is fair, but
  absolute times are higher than without it.

Everything is reproducible with `python main.py`. All 198 runs are in
`results/results.csv`, one row each, including the predicted structure in the
`fold` column (one move letter per bond, starting at `(0, 0)`) and the SA
budget used (`sa_runs`, `sa_iterations`). The table is in `results/summary.md`.
Running the experiments twice gave identical energies, candidate counts and
folds for all 198 runs; only the times change between runs.

## 11. Results and comparison

| Length | Beam E | SA mean E | SA best E | Hybrid mean E | Hybrid best E | Beam time (s) | SA time (s, one run) | Hybrid time (s, one run) | Beam candidates | SA candidates | Hybrid candidates | SA valid moves | Beam memory (KiB) | SA memory (KiB) | Hybrid memory (KiB) | Search space | All valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | −16.3 | −12.4 | −13.7 | −16.3 | −16.3 | 0.34 | 1.02 | 1.49 | 8,820 | 10,000 | 18,820 | 33% | 116 | 16 | 106 | 10^23 | yes |
| 100 | −40.3 | −26.7 | −30.3 | −40.5 | −40.7 | 1.29 | 2.00 | 3.43 | 18,822 | 10,000 | 28,822 | 28% | 202 | 38 | 203 | 10^47 | yes |
| 150 | −58.0 | −37.1 | −42.3 | −58.0 | −58.0 | 3.72 | 3.59 | 6.59 | 28,821 | 10,000 | 38,821 | 27% | 283 | 57 | 287 | 10^71 | yes |
| 200 | −72.3 | −42.7 | −48.0 | −72.4 | −72.7 | 5.45 | 4.10 | 9.83 | 38,814 | 10,000 | 48,814 | 25% | 372 | 81 | 369 | 10^94 | yes |
| 250 | −89.7 | −51.3 | −60.0 | −89.7 | −89.7 | 8.37 | 5.14 | 13.69 | 48,821 | 10,000 | 58,821 | 25% | 447 | 97 | 446 | 10^118 | yes |
| 300 | −107.0 | −52.5 | −59.3 | −107.1 | −107.3 | 11.99 | 6.32 | 18.12 | 58,820 | 10,000 | 68,820 | 24% | 527 | 118 | 524 | 10^142 | yes |

![Energy vs length](results/energy_vs_length.png)
![Time vs length](results/time_vs_length.png)

Best folds found for TEST_P00183 (50 residues, black = H, white = P):

![Beam Search fold](results/fold_beam.png)
![SA fold](results/fold_sa.png)
![Hybrid fold](results/fold_hybrid.png)

Convergence on the longest protein, TEST_P00357 (n = 300), Beam Search, and SA
and the hybrid with seed 0:

![Convergence](results/convergence.png)

### Observations

- **Validity:** all 198 returned folds (18 Beam Search, 90 SA, 90 hybrid) are
  valid.
- **Solution quality:** Beam Search reaches the lowest energy at every length,
  and the gap grows with length: −16.3 vs −13.7 (SA best) at n = 50, −107.0 vs
  −59.3 at n = 300. Per protein, Beam Search is strictly better than the best
  of 5 SA runs on 17 of 18 proteins and ties on one (TEST_P00183, both −13).
- **SA variability:** the best of 5 seeds is 1.3–8.7 energy units better than
  the mean, so a single SA run is noticeably less reliable.
- **Time scaling matches the analysis:** from n = 100 to n = 300 (3× longer),
  Beam Search takes 9.3× longer (n² predicts 9×, as O(n²·B) says) and SA 3.2×
  longer (linear, as O(I·n) predicts). The smallest sizes are left out of this
  ratio because fixed overheads dominate them. The two curves cross around
  n = 150: below it Beam Search is faster, above it a single SA run is faster.
- **Comparable budget:** at n = 300, the 5 SA runs together evaluate 50,000
  candidates, close to Beam Search's 58,820, and take about 32 s, 2.6× Beam
  Search's 12.0 s. Their best result is still only −59.3 against −107.0, so
  giving SA a similar (or larger) budget did not close the gap.
- **Memory** grows roughly linearly with n for all three, as predicted (a fixed
  interpreter overhead makes the small sizes look relatively larger). Beam
  Search holds up to 3B partial folds at once, so it uses about 4.5–7× more
  memory than SA. The hybrid uses about the same memory as Beam Search, since
  its SA phase needs only O(n). Small differences (e.g. 106 vs 116 KiB at
  n = 50) are measurement noise: the first run of each algorithm on a protein
  includes 10–50 KiB of one-time Python allocations (three identical Beam
  Search runs in a row measured 182, 111 and 111 KiB), and Beam Search always
  runs first.
- **Why SA falls behind on long chains:** a pivot move rotates the whole tail,
  so on a compact fold it usually causes an overlap. The share of valid moves
  falls from 33% to 24% as n grows, so most of the budget is wasted, and 10,000
  iterations are few for a space of 10^142 folds. Beam Search instead builds a
  compact core from the start, guided by the partial energy and the
  bounding-box tie-break.
- **Convergence:** SA improves very fast at first (about −20 within the first
  few hundred candidates) and then slows down as the fold becomes compact and
  most pivot moves overlap; it ends at −62 after 10,000 candidates. Beam
  Search improves almost steadily, roughly one contact per 500 candidates,
  because each level adds one residue, and reaches −115 after
  58,820 candidates. The two curves measure different things until the end:
  Beam Search's value is the energy of an incomplete fold (only the residues
  placed so far), so it only becomes the final energy at the last level. SA
  converges sooner but to a much worse energy. The hybrid's curve is Beam
  Search's curve up to 58,820 candidates, then its SA phase adds 10,000
  candidates; with seed 0 it finds no better fold, so the curve stays flat at
  −115 (the Beam Search line is hidden under it).

### Hybrid

- **Quality:** the hybrid is never worse than Beam Search, by construction,
  and in the experiments it is almost never better. The best of its 5 seeds
  beats Beam Search on 3 of 18 proteins (TEST_P00426, TEST_P00950 and
  TEST_P00357), each time by one contact (−1); on the other 15 it equals it.
  Over all 90 hybrid runs, 5 improve on Beam Search. The mean over proteins
  changes by at most 0.4 (e.g. −107.0 → −107.3 for the best seed at n = 300),
  which is why the hybrid's line lies on top of Beam Search's in the energy
  plot.
- **Compared with plain SA:** with the same SA budget (10,000 iterations), the
  hybrid is far better than SA at every length (−107.1 against −52.5 mean at
  n = 300). Almost all of that comes from the Beam Search starting point, not
  from the SA phase.
- **Cost:** one hybrid run takes about one Beam Search run plus one SA run
  (18.1 s against 12.0 + 6.3 s at n = 300), so it is 1.5× (n = 300) to 4.4×
  (n = 50) slower than Beam Search alone, for a gain of at most one contact on
  a few proteins.
- **Why the SA phase rarely helps:** the Beam Search folds are already
  compact, and on a compact fold most pivot moves overlap. In the hybrid's SA
  phase only 34% (n = 50) to 19% (n = 300) of the moves are valid, fewer than
  in plain SA (33% to 24%), which starts from a straight chain. The valid moves
  that remain rotate a whole tail, so they usually break more contacts than
  they make, and the 5 starts come from the same beam and are similar to each
  other.

## 12. Limitations and conclusions

### Limitations

- The 2D HP model is a strong simplification: real proteins are 3D, have 20
  amino acid types and many more interactions. The H/P assignment of some
  residues (e.g. G, P, C) is debatable.
- The true optimal energy of the dataset proteins is unknown, so we can compare
  the algorithms with each other but not measure their distance to the optimum
  (only checked by brute force for an 8-residue sequence).
- Only 3 proteins per length and one machine; parameters (B = 50, I = 10,000,
  T0, Tf) were chosen once and not tuned.
- The effect of B and I is analysed theoretically but not measured with a
  parameter sweep. The convergence curve is plotted for one protein only.
- SA uses only pivot moves; it has no small local moves (corner or crankshaft
  moves), which work better on compact folds.
- The hybrid was run with one setting only (K = 5, I = 2,000, the same
  temperatures as plain SA) in the main experiments. A different split of the
  SA budget or a lower starting temperature might do better; this was not
  measured. Picking more varied starts from the final beam was tried and did
  not help (§6), because the final beam itself has little variety.
- Beam Search can still prune away the partial fold that leads to the optimum,
  since early decisions are never revisited and the partial energy cannot
  see contacts that will only form later (§5).
- Times include `tracemalloc` overhead, and peak memory includes one-time
  allocations on the first run of each algorithm per protein (10–50 KiB), which
  matters only for the smallest sizes.
- Optional structural constraints (e.g. fixed positions) are not supported.

### Conclusions

All three algorithms always produce valid structures and explore only a tiny
fraction of an exponentially large space. On this problem, **Beam Search gives
clearly better structures**, especially for long proteins, at a cost that grows
with n². **Simulated Annealing is cheaper per run and its cost grows only
linearly**, but with pivot moves and a fixed budget its quality falls behind as
the protein gets longer, and running it several times does not close the gap.
For short sequences the two are close; for long sequences, building the fold
incrementally with a bounded beam is the more effective strategy.

**The hybrid is never worse than Beam Search and is much better than plain SA,
but it adds little to Beam Search:** one extra contact on 3 of 18 proteins, at
1.5–4.4× the time. Its strength comes from the Beam Search phase. With pivot
moves as the only neighbourhood, SA cannot do much to an already compact fold,
so on this problem the extra SA cost is hard to justify.
