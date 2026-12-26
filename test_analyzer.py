#!/usr/bin/env python3
"""Tests for analyze_xor.py on synthetic data. Needs numpy only.

Run: python3 test_analyzer.py
"""
import random
import sys
from collections import defaultdict

import numpy as np

import analyze_xor as ax

COLS = len(ax.COLS)
assert COLS == 15, f"expected 15 columns, analyze_xor.COLS has {COLS}"


def home_fn(window, page4k):
    """Planted GF(2)-linear hash: home(page) = b12 ^ b13 of the offset within the chunk."""
    offset = window * 65536 + page4k * 4096
    return ((offset >> 12) & 1) ^ ((offset >> 13) & 1)


def make_rows(axis, chunk, window, page4k, line, sm, warm_sm, rep, load_level, cycles, ran, smid_actual, seq):
    return (f"run1\t{axis}\tGPU-test\t{chunk}\t{window}\t{page4k}\t{line}\t{sm}\t{warm_sm}\t{rep}\t"
            f"{load_level}\t{cycles:.1f}\t{ran}\t{smid_actual}\t{seq}")


def build_arr(rows):
    return ax.as_struct([r.split("\t") for r in rows])


def planted_dataset(n_chunks=2, n_pages=16, n_lines=1, n_sms=4, n_reps=5, seed=1, side_override=None,
                     label_shift=0):
    """Synthetic cold-axis data with label(page, sm) = home(page) ^ side(sm) and Gaussian noise around 300 or 500
    cycles, plus ctrl_flush rows. side_override sets the side map. label_shift gives each sample the label of the
    sample `label_shift` positions earlier in its launch."""
    rng = random.Random(seed)
    side = side_override if side_override is not None else {sm: sm % 2 for sm in range(n_sms)}
    base_items = []   # the full (page, line) grid
    for c in range(n_chunks):
        for w in range(1):
            for p in range(n_pages):
                h = home_fn(w, p)
                for line in range(n_lines):
                    base_items.append((c, w, p, line, h))
    rows = []
    for sm in range(n_sms):
        s = side[sm]
        for rep in range(n_reps):
            # Each launch gets its own order, as in xor_probe_v2.cu. With one common order, a fixed shift would only
            # relabel the pages and still fit rank 1.
            items = list(base_items)
            rng.shuffle(items)
            for seq, (c, w, p, line, h) in enumerate(items):
                src = seq - label_shift
                true_lab = items[src][4] ^ s if 0 <= src < len(items) else (h ^ s)
                mu = 300 if true_lab == 0 else 500
                cyc = rng.gauss(mu, 5)
                rows.append(make_rows("cold", c, w, p, line, sm, sm, rep, 0, cyc, 1, sm, seq))
    # ctrl_flush: all should classify high (miss) against the cold distribution
    for i in range(50):
        cyc = rng.gauss(700, 10)
        rows.append(make_rows("ctrl_flush", 0, 0, 0, 0, 0, 0, i, 0, cyc, 1, 0, i))
    return rows


def run_pipeline(rows, outdir_tag):
    arr = build_arr(rows)
    report = {}
    report["degenerate_axes"] = ax.degeneracy_check(arr)
    report["l7_smid"] = ax.check_l7_smid(arr)
    report["gate_floor"] = ax.check_gate_floor(arr)
    report["controls"] = ax.check_controls(arr)
    page_sm_label, purities = ax.per_page_sm_labels(arr, "cold")
    rank1 = ax.rank1_gf2_fit(page_sm_label) if page_sm_label else None
    hash_report = ax.hash_fit(page_sm_label, rank1["home"]) if rank1 else None
    return arr, report, rank1, hash_report


FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def test_constant_data():
    print("\n=== Test 1: constant data (all 2.0 cycles) -> flagged as degenerate ===")
    rows = []
    seq = 0
    for c in range(2):
        for p in range(4):
            for sm in range(2):
                for rep in range(5):
                    rows.append(make_rows("cold", c, 0, p, 0, sm, sm, rep, 0, 2.0, 1, sm, seq))
                    seq += 1
    arr, report, rank1, hash_report = run_pipeline(rows, "constant")
    degenerate = report["degenerate_axes"]
    check("constant data flagged DEGENERATE", len(degenerate) > 0, f"degenerate_axes={degenerate}")
    gf = report["gate_floor"]
    check("GATE_FLOOR catches it too (all below 20 cyc)",
          gf["checked"] > 0 and gf["below_floor"] == gf["checked"], f"gate_floor={gf}")


def test_planted_truth():
    print("\n=== Test 2: planted truth (synthetic rank-1 hash + noise) -> recovers exactly ===")
    rows = planted_dataset(seed=42)
    arr, report, rank1, hash_report = run_pipeline(rows, "planted")
    check("not flagged degenerate", len(report["degenerate_axes"]) == 0)
    check("rank-1 mismatch rate is 0", rank1["mismatch_rate"] == 0.0, f"rate={rank1['mismatch_rate']}")
    check("side sizes are 2/2 (of 4 SMs)", sorted(rank1["side_sizes"].values()) == [2, 2],
          f"sides={rank1['side_sizes']}")
    check("held-out hash accuracy == 1.0", hash_report["test_accuracy"] == 1.0,
          f"acc={hash_report['test_accuracy']}")
    check("b12^b13 (the planted truth) scores 1.0 on held-out pages",
          hash_report["b12_xor_b13_test_accuracy"] == 1.0,
          f"acc={hash_report['b12_xor_b13_test_accuracy']}")


def test_shuffled_labels_null():
    print("\n=== Test 3: shuffled labels null -> accuracy near 0.5 ===")
    # Each SM's column of labels is permuted across pages independently, so no home(page) explains all SMs.
    # Permuting only the side bits would keep the rank-1 structure.
    n_sms = 8
    true_side = {sm: sm % 2 for sm in range(n_sms)}
    rows = planted_dataset(n_sms=n_sms, seed=7, side_override=true_side)
    arr = build_arr(rows)
    page_sm_label, _ = ax.per_page_sm_labels(arr, "cold")

    pages = sorted(set(k[:3] for k in page_sm_label.keys()))
    sms = sorted(set(k[3] for k in page_sm_label.keys()))
    rng = np.random.RandomState(99)
    scrambled_label = {}
    for sm in sms:
        col_pages = list(pages)
        perm = col_pages.copy()
        rng.shuffle(perm)
        for src_pg, dst_pg in zip(col_pages, perm):
            src_key = (*src_pg, sm)
            dst_key = (*dst_pg, sm)
            if src_key in page_sm_label:
                maj, purity, n = page_sm_label[src_key]
                scrambled_label[dst_key] = (maj, purity, n)

    rank1_scrambled = ax.rank1_gf2_fit(scrambled_label)
    hash_scrambled = ax.hash_fit(scrambled_label, rank1_scrambled["home"])
    acc = hash_scrambled["test_accuracy"]
    check("shuffled-label accuracy is near chance (0.30-0.70)", 0.30 <= acc <= 0.70, f"acc={acc:.3f}")
    check("shuffled-label mismatch rate is NOT ~0 (rank 1 does not fit)",
          rank1_scrambled["mismatch_rate"] > 0.05, f"rate={rank1_scrambled['mismatch_rate']:.4f}")


def test_grouping_unrelated_to_hash():
    print("\n=== Test 4: SM grouping unrelated to the page hash ===")
    # The latency depends only on a grouping of SMs that has nothing to do with the page hash.
    n_sms = 9
    rng = random.Random(13)
    rows = []
    sm_group = {sm: (0 if sm < 6 else 1) for sm in range(n_sms)}
    seq_counter = defaultdict(int)
    for c in range(2):
        for p in range(16):
            h = home_fn(0, p)
            for sm in range(n_sms):
                g = sm_group[sm]
                lab = g
                mu = 300 if lab == 0 else 500
                for rep in range(5):
                    cyc = rng.gauss(mu, 8)
                    seq = seq_counter[(sm, rep)]
                    seq_counter[(sm, rep)] += 1
                    rows.append(make_rows("cold", c, 0, p, 0, sm, sm, rep, 0, cyc, 1, sm, seq))
    arr, report, rank1, hash_report = run_pipeline(rows, "sm_group")
    # A rank-1 fit finds this grouping too: rank 1 alone does not show that the split is the memory side.
    recovered_side = {int(k): v for k, v in rank1["side"].items()}
    matches_true_home_structure = all(
        (sm_group[sm] == 0) == (recovered_side.get(sm, -1) == recovered_side.get(0, -1))
        for sm in range(n_sms)
    )
    check("rank-1 fit recovers the SM grouping",
          matches_true_home_structure, f"side={rank1['side']}")
    acc = hash_report["test_accuracy"] if hash_report else float("nan")
    print(f"    hash_fit test accuracy: {acc:.3f} (not meaningful here: the data has no page hash)")


def test_inverted_wide_gap():
    print("\n=== Test 5: gap too wide and ctrl_double inverted -> rejected ===")
    # Two modes about 451 cycles apart, one common mixture for all SMs, and ctrl_double inverted (first < second).
    rng = random.Random(55)
    rows = []
    seq_counter = defaultdict(int)
    n_sms = 4
    for c in range(2):
        for p in range(8):
            for sm in range(n_sms):
                for rep in range(5):
                    cyc = rng.gauss(718, 20) if rng.random() < 0.6 else rng.gauss(1169, 20)
                    seq = seq_counter[(sm, rep)]
                    seq_counter[(sm, rep)] += 1
                    rows.append(make_rows("cold", c, 0, p, 0, sm, sm, rep, 0, cyc, 1, sm, seq))
    for i in range(30):
        rows.append(make_rows("ctrl_double", 0, 0, 0, 0, 0, 0, i, 0, rng.gauss(17, 3), 1, 0, 2 * i))
        rows.append(make_rows("ctrl_double", 0, 0, 0, 0, 0, 0, i, 0, rng.gauss(812, 30), 1, 0, 2 * i + 1))
    for i in range(50):
        rows.append(make_rows("ctrl_flush", 0, 0, 0, 0, 0, 0, i, 0, rng.gauss(700, 50), 1, 0, i))
    arr = build_arr(rows)
    gmm = {}
    fit = ax.fit_axis_gmm(arr, "cold")
    if fit:
        gmm["cold"] = fit
    report = {"gmm": {k: {kk: vv for kk, vv in v.items() if kk not in ("labels", "rows")} for k, v in gmm.items()}}
    cold_gap = report["gmm"].get("cold", {}).get("gap", float("nan"))
    mu_lo = report["gmm"].get("cold", {}).get("mu_lo", float("nan"))
    mu_hi = report["gmm"].get("cold", {}).get("mu_hi", float("nan"))
    a1_pass = (not np.isnan(mu_lo) and 500 <= mu_lo <= 680 and not np.isnan(mu_hi) and 650 <= mu_hi <= 820
               and not np.isnan(cold_gap) and 130 <= cold_gap <= 250)
    check("A1 range check fails (gap and means outside the physical range)",
          not a1_pass, f"mu_lo={mu_lo:.1f} mu_hi={mu_hi:.1f} gap={cold_gap:.1f}")
    ctrl = ax.check_controls(arr)
    first = ctrl.get("ctrl_double_first_mean", float("nan"))
    second = ctrl.get("ctrl_double_second_mean", float("nan"))
    inverted = (not np.isnan(first)) and (not np.isnan(second)) and (first - second) < 200
    check("ctrl_double is detected as inverted",
          inverted, f"first_mean={first:.1f} second_mean={second:.1f}")


def test_shifted_labels_flags_invalid():
    print("\n=== Test 6: shifted labels -> shift test flags the run ===")
    # Each sample carries the label of a neighbouring sample; the shift test has to detect it.
    rows = planted_dataset(n_sms=4, n_reps=5, seed=21, label_shift=-1)
    arr = build_arr(rows)
    result = ax.check_shift_test(arr, "cold")
    check("a shifted pairing fits better than the aligned one",
          result["run_invalid_if_shift_wins"], f"per_shift_mismatch_rate={result['per_shift_mismatch_rate']}")


def main():
    test_constant_data()
    test_planted_truth()
    test_shuffled_labels_null()
    test_grouping_unrelated_to_hash()
    test_inverted_wide_gap()
    test_shifted_labels_flags_invalid()
    print(f"\n{'='*60}")
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        sys.exit(1)
    print("ALL CHECKS PASSED")
    sys.exit(0)


if __name__ == "__main__":
    main()
