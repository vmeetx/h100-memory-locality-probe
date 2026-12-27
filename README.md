# h100-memory-locality-probe

A timing probe for the memory layout of the NVIDIA H100. An H100 has two memory partitions, and a streaming
multiprocessor (SM) reaches one of them faster than the other. The probe times single loads from a chosen SM to find
out which partition an address belongs to, and an analyzer tries to fit the address hash that decides it.

## Status

- The probe implements four measurements (`cold`, `twosm`, `atomic`, `chase`) and three controls.
- The address hash has not been confirmed on hardware. No measurement data is included here.
- The analyzer is tested on synthetic data only.

## Results

Latencies in cycles on an H100, next to the values from the DGNA paper
([arXiv 2607.19922](https://arxiv.org/abs/2607.19922)):

| Load | This probe | DGNA |
|---|---|---|
| DRAM, two modes of the cold latencies | about 566 and 748 | about 554 (local) and 728 (remote) |
| L2, repeated load of one line | 271 and 307 (two runs) | about 295 (local) |

- The two modes come from a full `cold` sweep over all 132 SMs in October 2026.
- The L2 loads come from two later runs, on 30 November 2026, at 1995 MHz. Another process was on the GPU at the start
  of the run that gave 307.
- Before each sweep the probe checks that the flush works: the median of 64 cold loads from SM 0 has to be at least
  450 cycles. It was 729 in the run that gave 271. These 64 loads are not sorted into local and remote.
- `CTRL_L1`, the control that checks that `ld.global.cg` bypasses L1, failed in the October runs. Its kernel was fixed
  and it passed in both November runs: a repeated `ld.global.ca` took 45 cycles. The code was tidied after that and has
  not been run on an H100 since.

## Requirements

- An H100 (sm_90), CUDA 12.x with `nvcc` and `cuobjdump`, and NVML
- Python 3 with numpy; `tail_study.py` also needs pandas

## Build and check

```sh
nvcc -O3 -arch=sm_90 -std=c++17 xor_probe_v2.cu -o xor_probe_v2 -lcuda -lnvidia-ml
bash check_sass.sh ./xor_probe_v2
python3 test_analyzer.py
```

`check_sass.sh` reads the compiled machine code. It checks that the timed loads were not optimized away, that the
address is fetched before the start clock, and that the loaded value is used before the stop clock. It matches text
patterns and is not a proof.

## Run

A short run on two SMs:

```sh
./xor_probe_v2 --outdir results --axis cold --sms 0,64 --chunks 4 --windows-per-chunk 1 --reps 5 --seed 1
python3 analyze_xor.py --outdir results/analysis results/cold_*/
```

All axes, at three load levels with three repetitions each:

```sh
bash run_matrix.sh <gpu index>
python3 analyze_xor.py --outdir results/analysis results/*_*/
```

The `twosm` axis needs `--warm-sms` with two SMs from opposite sides, taken from the `sm_side.tsv` of a cold run.
`run_matrix.sh` does not pass it, so its `twosm` runs stop with an error.

| Axis | What is timed |
|---|---|
| `cold` | The first load of each sampled line after an L2 flush |
| `twosm` | A load from one SM after another SM has brought the line into L2 |
| `atomic` | An atomic add of 0 on a warm line (on a cold line with `--atomic-cold`) |
| `chase` | A pointer chase within a page, for several chain lengths |

| Control | What it shows |
|---|---|
| `ctrl_flush` | The flush evicts lines that were just loaded |
| `ctrl_double` | The second of two loads of a line is faster. The program stops before the sweep if this fails |
| `ctrl_tlb` | The cost of a first touch with a cold TLB entry |

Each run writes `data.tsv` and `meta.json`. `meta.json` contains the host name and the GPU UUID, and its
`source_sha256` field is a placeholder.

## Analysis

`analyze_xor.py` does the following:

1. Splits the cold latencies into two groups and labels every (page, SM) pair near or far.
2. Fits `label(page, SM) = home(page) XOR side(SM)`.
3. Fits the page bit as an XOR of address bits on half of the pages and tests it on the other half, next to the formula
   from DGNA.

It writes `summary.md`, `report.json`, `hash.json` and `sm_side.tsv`. The acceptance checks are blocked when the data
cannot be real latencies or when the controls fail.

`tail_study.py` describes slow outliers on the cold axis; its definitions are in `tail_study_README.txt`.
`smside_census.cu` and `smside_census.h` report which side a launch ran on, given an `sm_side.tsv`.

## Limits

- The low address bits are known only within a 2 MiB page. Higher bits appear as one unknown constant per page.
- The SM sweep is not repeated in reverse order, so a slow drift across the sweep would not be detected.
- The timing includes a few cycles for the instructions that order the clock reads.
