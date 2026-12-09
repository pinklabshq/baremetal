// SVE instructions between the smstart that enters streaming mode and the
// smstop that leaves it: the one form check_streaming.sh must accept.
.arch armv9.2-a+sme2
.text
.globl _streaming
_streaming:
    smstart sm
    ptrue p0.s
    ld1w { z0.s }, p0/z, [x0]
    addsvl x0, x0, #1
    smstop sm
    ret
