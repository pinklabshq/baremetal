// smstart za turns on ZA alone and does not enter streaming mode, so the SVE
// instructions after it fault. check_streaming.sh must report this function.
.arch armv9.2-a+sme2
.text
.globl _za_only
_za_only:
    smstart za
    ptrue p0.s
    ld1w { z0.s }, p0/z, [x0]
    smstop za
    ret
