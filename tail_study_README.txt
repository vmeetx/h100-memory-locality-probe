tail_study.py: definitions and tests

PURPOSE
Descriptive study of the tail of the latency distribution on one run's cold axis. It fits no model.

INPUT
<run_dir>/data.tsv (15 tab-separated columns, exact header required):
  run_id, axis, gpu_uuid, chunk, window, page4k, line, sm, warm_sm, rep, load_level, cycles,
  ran, smid_actual, seq
Cells are keyed on smid_actual, the SM the kernel itself read, not on sm, the SM the host requested.

FILTERS
  1. axis == "cold"
  2. ran == 1
Each filter's drop count is printed and written to tail_study.json's "filter_counts".

DEFINITIONS
  line  = (chunk, window, page4k, line)
  page  = (chunk, window, page4k)
  cell  = (smid_actual, line) = (smid_actual, chunk, window, page4k, line)
  lat   = cycles
  Cell median = median(lat) over ALL reps of that cell, no exclusion.
  Cell class  = "lo" if median < 657 else "hi".
  Ambiguous cell = |median - 657| <= 25.
  Hop bins (DESCRIPTIVE ONLY, never used to drop rows): lo<640, hi in [640,840], tail>840.

THRESHOLDS
  HOP_LO_MAX = 640
  HOP_HI_LO, HOP_HI_HI = 640, 840
  HOP_TAIL_MIN = 840
  CELL_MIDPOINT = 657          (midpoint of the pooled modes, ~566 and ~748)
  AMBIGUOUS_BAND = 25
  PERSIST_MIN_REPS = 8
  BURST_MULTIPLIER = 3
  SPLIT_HALF_MIN_REPS = 10
  SPLIT_HALF_FIRST_N = 5
  HIST_BIN_WIDTH = 20
  ADDITIVE_SHIFT_REFERENCE = 182   (comparison reference only, ~748-566; never a cutoff)
  LINE_AGREEMENT_N_LINES = 4

TESTS
  A. Pooled summary: 20-cycle histogram of lat; per-hop-bin count/share/mean; pooled tail rate;
     per-SM tail fraction (min/median/max/observed std across SMs vs the mean expected binomial
     std sqrt(p(1-p)/n_i), n_i = that SM's own row count).
  B. Persistence: cells with >= 8 reps. Dispersion index = Var(z_i) across qualifying cells,
     where z_i = (tail_proportion_i - p) / sqrt(p(1-p)/n_i) (p = pooled tail rate, n_i = that
     cell's own rep count — this handles varying n_i without requiring a single common n).
     ~1 under pure binomial chance; >1 = overdispersion (persistence/clumping).
     Lag-1 autocorrelation: all adjacent (tail_indicator[i], tail_indicator[i+1]) pairs, reps
     ordered by seq within each qualifying cell, pooled across cells into one Pearson r.
  C. Independence from side: tail rate among hops belonging to lo-classed cells vs hi-classed
     cells, two-proportion z-test (pooled-variance z, two-sided p-value via math.erfc, no scipy).
  D. Additive shift: 20-cycle histogram of lat restricted to TAIL hops (>840) only, split by the
     hop's cell's class (lo/hi); difference of the two means, reported against the 182-cycle
     reference gap (not tested against a threshold — just reported alongside it).
  E. Time and place: tail rate by seq decile (percentile rank of seq WITHIN each (smid_actual,
     rep) launch, bucketed 0-9); tail rate by chunk; tail rate by SM; burstiness = fraction of
     launches (smid_actual, rep pairs) whose own tail rate exceeds 3x the pooled tail rate.
  F. Line agreement within a page: for each (smid_actual, chunk, window, page4k) group with
     exactly 4 distinct lines, do all 4 lines' classes agree? Fraction reported against the
     chance level p_hi^4 + (1-p_hi)^4 under independent draws (p_hi = pooled fraction of CELLS,
     not hops, classed "hi"). Lines are not pooled in any other test.
  G. Label stability: fraction of ambiguous cells; reps-per-cell (min/median/max); for cells with
     >= 10 reps, the fraction whose "first 5 reps" median-rule label disagrees with the "all reps"
     label (split-half check).

OUTPUT
  <outdir>/tail_study.md    summary, the numbers of every test, the thresholds and the filter counts.
  <outdir>/tail_study.json  the same numbers as structured JSON.

RUN
  python3 tail_study.py <run_dir> --outdir OUTDIR [--sample-sms N]
  --sample-sms N restricts the input to the first N distinct smid_actual values, for a quick pass.
