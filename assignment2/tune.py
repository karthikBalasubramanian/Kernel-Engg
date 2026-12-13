"""Your autotuner's search space and rules (Problem 12). a2.py::tune imports this file on your laptop.

space() yields (family, sizes) pairs: family "k6" takes BM, BN, BK, TM, TN; family "k7" takes BM, BN, BK, WM, WN,
WNITER, TM, TN (see kernels/). check() says whether one configuration keeps every rule: return None if it does, or a
short name for the first rule it breaks. a2.py counts the configurations each rule removed and prints the counts, so
name your rules well; your report needs them.

a2.py also refuses, on its own, sizes that cannot compile or would read outside the matrices, and tells you if your
check() let one through. It does not know about registers: that rule is yours to write.
"""
from itertools import product

SMEM_LIMIT = 48 * 1024       # 49,152 bytes static __shared__ per block
SM_REGS = 65536              # 32-bit registers per SM on H100
REG_DATA_LIMIT = 160         # max (acc + regM + regN) floats/thread (from Problem 9: 152 -> 185 regs, 0 spill; 288 -> 255 regs + spill)
REG_OVERHEAD = 32            # extra registers for pointers, loop counters, indices


def space():
    # Kernel 6: 2D block tiling + float4 vectorized loads
    for BM, BN, BK, TM, TN in product(
        [32, 64, 128],       # BM
        [32, 64, 128, 256],  # BN
        [8, 16, 32],         # BK
        [4, 8, 16],          # TM
        [4, 8, 16],          # TN
    ):
        yield "k6", dict(BM=BM, BN=BN, BK=BK, TM=TM, TN=TN)

    # Kernel 7: warp tiling + float4 vectorized loads
    for BM, BN, BK, WM, WN, WNITER, TM, TN in product(
        [64, 128],           # BM
        [64, 128],           # BN
        [8, 16, 32],         # BK
        [32, 64],            # WM
        [32, 64],            # WN
        [1, 2, 4],           # WNITER
        [4, 8],              # TM
        [4, 8],              # TN
    ):
        yield "k7", dict(BM=BM, BN=BN, BK=BK, WM=WM, WN=WN, WNITER=WNITER, TM=TM, TN=TN)


def check(fam, p):
    BM, BN, BK, TM, TN = p["BM"], p["BN"], p["BK"], p["TM"], p["TN"]

    # 1. Vectorization alignment (float4 = 4 floats)
    if BM % 4 or BN % 4 or BK % 4 or TN % 4 or (fam == "k6" and TM % 4):
        return "vector"

    # 2. Divisibility & warp geometry
    if fam == "k6":
        if BM % TM or BN % TN:
            return "divides"
        nt = (BM // TM) * (BN // TN)
        acc_m, acc_n = TM, TN
    else:
        WM, WN, WNITER = p["WM"], p["WN"], p["WNITER"]
        if BM % WM or BN % WN or WN % WNITER:
            return "divides"
        per = 32 * TM * TN * WNITER
        if (WM * WN) % per or WM * WN < per:
            return "warp"
        wmiter = (WM * WN) // per
        if WM % wmiter:
            return "warp"
        wsubm, wsubn = WM // wmiter, WN // WNITER
        if wsubm % TM or wsubn % TN or (wsubm // TM) * (wsubn // TN) != 32:
            return "warp"
        nt = 32 * (BM // WM) * (BN // WN)
        acc_m, acc_n = wmiter * TM, WNITER * TN

    # 3. Threads per block
    if not (32 <= nt <= 1024 and nt % 32 == 0):
        return "threads"

    # 4. Static shared memory limit (48 KB = 49,152 bytes)
    if (BM * BK + BK * BN) * 4 > SMEM_LIMIT:
        return "shared memory"

    # 5. Per-thread register estimate (from Problem 9: avoids 255-reg cliff & spills)
    reg_data = acc_m * acc_n + acc_m + acc_n
    if reg_data > REG_DATA_LIMIT:
        return "registers"

    # 6. Per-SM register budget with __launch_bounds__(nt) (avoids Problem 10(d) spill disaster)
    if nt * (reg_data + REG_OVERHEAD) > SM_REGS:
        return "sm registers"

    return None
