; saxpy-f32 with the first load reading y: out[i] = fmaf(a, y[i], y[i])
unk_03000700000000000000 unk1=0xc000000004000
stop
.pad 50
sr 160
ld.wait r0, u2, r1 unk0=0x1 unk1=0x1
ld.wait r2, u2, r1
ffma r0, u8, r2
st r0, u0
stop
