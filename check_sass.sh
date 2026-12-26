#!/bin/bash
# Checks the SASS of xor_probe_v2 before a run.
# GATE_SASS:  the timed loads and atomics survived compilation.
# GATE_ORDER: the address is fetched before the start clock, and the timed result is consumed before the stop clock.
# Usage: bash check_sass.sh <binary>
#
# Instruction operands are split and compared by register number, so UR6 is not taken for R6 and a destination is
# not taken for a source. The parser tests itself first. GATE_ORDER is a text-pattern check, not a dataflow proof.
set -u
BIN="${1:-}"
if [ -z "$BIN" ] || [ ! -f "$BIN" ]; then
    echo "usage: $0 <binary>"
    exit 1
fi
if ! command -v cuobjdump >/dev/null 2>&1; then
    echo "check_sass.sh: cuobjdump not found on PATH"
    exit 1
fi
PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
    echo "check_sass.sh: no python3/python found on PATH"
    exit 1
fi

SASS_FILE="$(mktemp)"
cuobjdump -sass "$BIN" > "$SASS_FILE" 2>/dev/null
if [ ! -s "$SASS_FILE" ]; then
    echo "check_sass.sh: cuobjdump produced no output for $BIN"
    rm -f "$SASS_FILE"
    exit 1
fi

"$PY" - "$SASS_FILE" <<'PYEOF'
import re
import sys

sass_path = sys.argv[1]
with open(sass_path, encoding="utf-8", errors="replace") as f:
    sass = f.read()

# ── Operand parsing ──────────────────────────────────────────────────────────
def operands_of(line):
    """Operands of a SASS line. Drops cuobjdump's /*0020*/ offset marker and an optional predicate prefix, then splits
    on commas outside brackets."""
    line = re.sub(r'^\s*/\*[0-9a-fA-F]+\*/\s*', '', line.strip())
    line = re.sub(r'^\s*@!?P\d+\s+', '', line.strip())
    line = line.rstrip(';').strip()
    parts = line.split(None, 1)
    if len(parts) < 2:
        return []
    operand_str = parts[1]
    operands, depth, cur = [], 0, ''
    for ch in operand_str:
        if ch in '[(':
            depth += 1
        elif ch in '])':
            depth -= 1
        if ch == ',' and depth == 0:
            operands.append(cur)
            cur = ''
        else:
            cur += ch
    if cur:
        operands.append(cur)
    return [o.strip() for o in operands]

_REG_RE = re.compile(r'(?<![A-Za-z])R(\d+)(\.64)?\b')

def _reads_reg(operand_text, reg_num):
    """True if operand_text reads R<reg_num>. Rn.64 is a pair and reads both Rn and Rn+1. Uniform registers (URn)
    do not match."""
    for m in _REG_RE.finditer(operand_text):
        n = int(m.group(1))
        is64 = bool(m.group(2))
        if n == reg_num:
            return True
        if is64 and n == reg_num - 1:
            return True
    return False

def consumes_as_source(line, reg_name):
    """True if `line` reads reg_name (such as "R6") in any operand but the first, which is the destination."""
    reg_num = int(reg_name[1:])
    ops = operands_of(line)
    if len(ops) < 2:
        return False
    return any(_reads_reg(o, reg_num) for o in ops[1:])

def dest_reg(line):
    """Destination register of a load, or None if the first operand is not a plain register."""
    ops = operands_of(line)
    if not ops:
        return None
    m = re.match(r'^(R\d+)\b', ops[0].strip())
    return m.group(1) if m else None

def dest_reg_atom(line):
    """Destination register of an ATOM/ATOMG: the first operand after the predicate destinations. None if it is RZ or
    not a general register."""
    ops = operands_of(line)
    idx = 0
    while idx < len(ops) and re.match(r'^P(T|\d+)$', ops[idx].strip()):
        idx += 1
    if idx >= len(ops):
        return None
    m = re.match(r'^(R\d+)$', ops[idx].strip())
    return m.group(1) if m else None


def self_test():
    cases = [
        ("LDG.E.64.CONSTANT R2, desc[UR6][R2.64]", "R6", False,
         "UR6 is a uniform register, not R6"),
        ("IMAD.MOV.U32 R9, RZ, RZ, RZ", "R9", False,
         "R9 is the destination"),
        ("IADD3 R10, R6, R4, RZ", "R6", True,
         "R6 is a source"),
    ]
    ok = True
    print("== check_sass.sh self-test ==")
    for line, reg, expected, why in cases:
        got = consumes_as_source(line, reg)
        status = "OK" if got == expected else "SELF-TEST FAIL"
        print(f"  [{status}] consumes_as_source({line!r}, {reg!r}) = {got} (expected {expected}: {why})")
        if got != expected:
            ok = False
    return ok

# ATOM (generic) and ATOMG (global) match; ATOMS (shared memory) and REDG (no return value) do not.
ATOM_PATTERN = r'\bATOMG?(\.|\s)'

def self_test_atom_regex():
    cases = [
        ("ATOMG.E.ADD.STRONG.GPU PT, R2, desc[UR6][R2.64], RZ ;", True,
         "ATOMG matches"),
        ("ATOM.E.ADD.STRONG.GPU PT, R2, [R2.64], RZ ;", True,
         "ATOM matches"),
        ("ATOMS.CAST.SPIN R3, [R0], R2, R3 ;", False,
         "ATOMS is a shared-memory atomic"),
        ("REDG.E.ADD.STRONG.GPU desc[UR6][R2.64], R5 ;", False,
         "REDG returns no value"),
    ]
    ok = True
    print("== check_sass.sh ATOM-regex self-test ==")
    for line, expected, why in cases:
        got = bool(re.search(ATOM_PATTERN, line))
        status = "OK" if got == expected else "SELF-TEST FAIL"
        print(f"  [{status}] re.search(ATOM_PATTERN, {line!r}) -> {got} (expected {expected}: {why})")
        if got != expected:
            ok = False
    return ok

def self_test_atom_dest():
    ok = True
    print("== check_sass.sh ATOM-destination self-test ==")

    line1 = "ATOMG.E.ADD.STRONG.GPU PT, R2, desc[UR6][R2.64], RZ ;"
    got1 = dest_reg_atom(line1)
    status1 = "OK" if got1 == "R2" else "SELF-TEST FAIL"
    print(f"  [{status1}] dest_reg_atom({line1!r}) = {got1!r} (expected 'R2': skip predicate dest PT, "
          f"take the next operand)")
    if got1 != "R2":
        ok = False

    line2 = "ATOMG.E.ADD.STRONG.GPU PT, RZ, desc[UR6][R2.64], RZ ;"
    got2 = dest_reg_atom(line2)
    status2 = "OK" if got2 is None else "SELF-TEST FAIL"
    print(f"  [{status2}] dest_reg_atom({line2!r}) = {got2!r} (expected None: RZ is a discarded "
          f"result, not a GPR destination)")
    if got2 is not None:
        ok = False

    # The search starts after the atom line, so its own address registers are not taken for a consumer.
    consumer_line = "ISETP.NE.U32.AND P1, PT, R2, -0x1, PT ;"
    between = [line1, consumer_line]
    reg = got1
    consumer = None
    for l in between[1:]:   # strictly after index 0 (the atom line itself)
        if reg and consumes_as_source(l, reg):
            consumer = l
            break
    status3 = "OK" if consumer == consumer_line else "SELF-TEST FAIL"
    print(f"  [{status3}] consumer search over [atom_line, ISETP] for {reg!r} -> {consumer!r} "
          f"(expected the ISETP line, not the atom line)")
    if consumer != consumer_line:
        ok = False
    return ok

if not self_test():
    print("\ncheck_sass.sh: SELF-TEST FAILED, aborting.")
    sys.exit(1)
print()
if not self_test_atom_regex():
    print("\ncheck_sass.sh: ATOM-REGEX SELF-TEST FAILED, aborting.")
    sys.exit(1)
print()
if not self_test_atom_dest():
    print("\ncheck_sass.sh: ATOM-DESTINATION SELF-TEST FAILED, aborting.")
    sys.exit(1)
print()

# ── Per-function attribution ─────────────────────────────────────────────────────────────────
def extract_function(name):
    out = []
    in_fn = False
    for line in sass.splitlines():
        if re.match(r'^\s*Function\s*:', line):
            in_fn = name in line
            continue
        if in_fn:
            out.append(line)
    return out

FAIL = False

print("== GATE_SASS: survival (>=1 LDG.E.STRONG.GPU, or ATOM for the atomic kernel) ==")
for k in ("k_flush", "k_hog", "k_pin_time_loads", "k_pin_time_double"):
    block = extract_function(k)
    n = sum(1 for l in block if "LDG.E.STRONG.GPU" in l)
    print(f"  {k}: {n} LDG.E.STRONG.GPU")
    if n < 1:
        print(f"  GATE_SASS FAIL: {k} has 0 LDG.E.STRONG.GPU")
        FAIL = True

block = extract_function("k_pin_chase")
n_chase = sum(1 for l in block if "LDG.E.STRONG.GPU" in l)
print(f"  k_pin_chase: {n_chase} LDG.E.STRONG.GPU")
# One untimed load in the loop and one timed load after it, so exactly two sites.
if n_chase != 2:
    print(f"  GATE_SASS FAIL: k_pin_chase expected exactly 2 LDG.E.STRONG.GPU sites "
          f"(one untimed loop-body load, one timed_ldcg call outside the loop) — found {n_chase}.")
    FAIL = True

block = extract_function("k_pin_time_atomic")
n_atom = sum(1 for l in block if re.search(ATOM_PATTERN, l))
print(f"  k_pin_time_atomic: {n_atom} ATOM/ATOMG")
if n_atom < 1:
    if any("REDG" in l for l in block):
        print("  atomic demoted to REDG (result unused, no return value, cannot be timed)")
    print("  GATE_SASS FAIL: k_pin_time_atomic has 0 ATOM/ATOMG instructions")
    FAIL = True

print("\n== GATE_ORDER: address LDG before first CS2R; timed LDG/ATOM + its "
      "consumer, both between the two CS2R reads ==")

def check_order(name, op_pattern, require_addr_fetch_before=True, dest_fn=dest_reg, discard_msg=None):
    global FAIL
    block = extract_function(name)
    cs2r_idx = [i for i, l in enumerate(block) if "CS2R" in l]
    if len(cs2r_idx) < 2:
        print(f"  {name}: could not find two CS2R lines (found {len(cs2r_idx)})")
        print(f"  GATE_ORDER FAIL: {name}")
        FAIL = True
        return
    l1, l2 = cs2r_idx[0], cs2r_idx[1]
    if require_addr_fetch_before:
        before = block[:l1]
        addr_ldg = [l for l in before if re.search(r'LDG\.E\.64', l)]
        if not addr_ldg:
            print(f"  {name}: no address-fetch LDG.E.64 found before the first CS2R")
            print(f"  GATE_ORDER FAIL: {name}")
            FAIL = True
            return
    between = block[l1:l2 + 1]
    op_line = None
    op_line_idx = None
    for i, l in enumerate(between):
        if re.search(op_pattern, l):
            op_line = l
            op_line_idx = i
            break
    if op_line is None:
        print(f"  {name}: no {op_pattern} instruction between the first two CS2R reads")
        print(f"  GATE_ORDER FAIL: {name}")
        print("  --- offending region ---")
        for l in between:
            print("   ", l)
        print("  ------------------------")
        FAIL = True
        return
    reg = dest_fn(op_line)
    if reg is None:
        if discard_msg:
            print(f"  {name}: {discard_msg}: {op_line.strip()}")
            print(f"  GATE_ORDER FAIL: {name}")
        else:
            print(f"  {name}: could not extract a destination register from: {op_line.strip()}")
            print(f"  GATE_ORDER FAIL: {name} (line could not be parsed)")
        FAIL = True
        return
    consumer = None
    for l in between[op_line_idx + 1:]:
        if consumes_as_source(l, reg):
            consumer = l
            break
    if consumer is None:
        print(f"  {name}: dest reg {reg} from '{op_line.strip()}' has no "
              f"consumer before the second CS2R")
        print(f"  GATE_ORDER FAIL: {name}")
        print("  --- offending region ---")
        for l in between:
            print("   ", l)
        print("  ------------------------")
        FAIL = True
        return
    print(f"  {name}: OK ({op_pattern} -> {reg} -> consumed by: {consumer.strip()})")

for k in ("k_pin_time_loads", "k_pin_time_double"):
    check_order(k, r'LDG\.E\.STRONG\.GPU')
check_order("k_pin_time_atomic", ATOM_PATTERN, dest_fn=dest_reg_atom,
            discard_msg="result discarded or not a GPR: cannot be consumed")
# k_pin_chase takes each address from the previous load, so it has no separate address fetch.
check_order("k_pin_chase", r'LDG\.E\.STRONG\.GPU', require_addr_fetch_before=False)

print()
if FAIL:
    print("check_sass.sh: FAIL")
    sys.exit(1)
print("check_sass.sh: all gates passed.")
sys.exit(0)
PYEOF
RC=$?
rm -f "$SASS_FILE"
exit $RC
