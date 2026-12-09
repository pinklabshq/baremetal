// smstop sm leaves streaming mode, so the predicated load after it faults.
// check_streaming.sh must report this function.
.arch armv9.2-a+sme2
.text
.globl _after_smstop
_after_smstop:
    smstart sm
    smstop sm
    ptrue p0.s
    ld1w { z0.s }, p0/z, [x0]
    ret
