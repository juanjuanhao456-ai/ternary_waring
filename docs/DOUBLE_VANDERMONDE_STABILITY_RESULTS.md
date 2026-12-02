# Double Vandermonde Stability Benchmark Results

## Scope

This document archives the formal medium-scale stability benchmark for the
frozen Double Vandermonde sparse solver.  The benchmark used global seed 2030
and contained 300 independently seeded synthetic cases:

- degrees 3 through 8, with 50 cases per degree;
- five structures: `shared_b`, `shared_c`, `l_shape`, `fully_distinct`, and
  `random_sparse`;
- ten cases per degree and structure;
- four `normal`, three `closer_nodes`, and three `weight_imbalance` cases in
  each degree/structure group.

The benchmark measured the already-frozen solver.  It was not used to tune or
modify the optimization algorithms.

## Overall results

| Metric | Result |
|---|---:|
| Total cases | 300 |
| Solver success | 297/300 (99.0%) |
| Selected grid matches planted grid | 288/300 (96.0%) |
| Recovered nnz matches planted nnz | 293/300 (97.67%) |
| Support recovery evaluable | 276/300 |
| Support recovered when evaluable | 276/276 (100%) |

Here, planted nnz means the number of active coefficients used by the
synthetic generator.  It is not asserted to be the theoretical minimum Waring
rank.

## Results by degree

| Degree | Success |
|---:|---:|
| 3 | 50/50 (100%) |
| 4 | 49/50 (98%) |
| 5 | 48/50 (96%) |
| 6 | 50/50 (100%) |
| 7 | 50/50 (100%) |
| 8 | 50/50 (100%) |

Degrees 6 through 8 produced no failures.  Within the tested range, degree
growth is therefore not the main observed bottleneck.

## Results by difficulty

| Difficulty | Success |
|---|---:|
| `normal` | 120/120 (100%) |
| `weight_imbalance` | 90/90 (100%) |
| `closer_nodes` | 87/90 (96.67%) |

All three failures occurred in `closer_nodes` cases.  Their common feature was
a configuration with three nearby nodes, which worsened numerical conditioning
and prevented any searched grid from meeting the residual tolerance.  This is
evidence of a close-node conditioning limitation, not a broad instability with
increasing degree.

## Structural recovery interpretation

The selected grid differed from the planted grid in 12 cases.  A grid mismatch
alone is not a solver failure: multiple Double Vandermonde grids can represent
the same polynomial, and the automatic search intentionally prefers a sparser
feasible representation before residual refinements.

There were seven recovered-nnz mismatches.  Five were successful,
residual-accurate decompositions with fewer active terms than the planted
construction.  These are valid, more sparse exact representations and should
not be counted as errors.  The other nnz mismatches occurred in unsuccessful
cases and therefore do not represent accepted decompositions.

Support recovery was evaluated only when the selected grid and node matching
made a direct comparison meaningful.  All 276 evaluable cases recovered the
planted support exactly after accounting for node permutations.  Non-evaluable
support cases remain separate from residual success and must not automatically
be interpreted as support failures.

## Frozen-version decision

The benchmark supports retaining the current solver as frozen and validated:

- overall success was 99.0%;
- all normal and weight-imbalance cases succeeded;
- all evaluable supports were recovered;
- the observed failures form a narrow close-node conditioning pattern;
- no evidence indicates a mandatory correction to the current solver
  mathematics.

Accordingly, no frozen solver component should be changed in response to this
benchmark alone.

## Future work

The following items are future work, not required fixes for the frozen version:

- deeper conditioning diagnostics for close-node and large-node degeneracy;
- optional parameter bounds or regularization;
- additional initialization strategies for ill-conditioned node
  configurations;
- larger-scale experiments beyond the present 300-case suite.
