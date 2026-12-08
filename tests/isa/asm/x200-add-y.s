; addr-off-1 with the index offset written as 200: out[i] = x[i + 200] + y[i]
unk_03000700000000000000 unk1=0xc000000004000
stop
.pad 50
sr 160
iadd 200
ld.wait r0, u1, r128? unk1=0x1
ld.wait r2, u2, r1
fadd r0, r2
st r0, u0
stop
