; out[i] = fma(a, x[i], y[i]) for float buffers out (0), x (1), y (2) and the
; scalar a (3), written by hand as the code of _agc.main: the run splices these
; bytes over the host kernel's _agc.main and keeps its constant program. No
; bounds check: the host dispatches exactly n threads.
;
; Uniforms hold what the host kernel's layout puts there: the base addresses
; of out, x and y in u0, u1 and u2, and a in u8.

sr 160                                  ; r1 = the grid position i
; unk0=0x1 and unk1=0x1 are copied from the compiler's first load; what they
; mean is unconfirmed (flipping either changed no output).
ld.wait r0, u1, r1 unk0=0x1 unk1=0x1    ; r0 = x[i]
ld.wait r2, u2, r1                      ; r2 = y[i]
ffma r0, u8, r2                         ; r0 = a * r0 + r2, rounded once
st r0, u0                               ; out[i] = r0
stop
