; error: 14: unk0=01 has a leading zero; write unk0=1, or 0x for hex
; saxpy-f32 with a third load, its unk0 written as 01

unk_03000700000000000000 unk1=0xc000000004000
stop
.pad 50

; main program
sr 160
ld.wait r0, u1, r1 unk0=0x1 unk1=0x1
ld.wait r2, u2, r1
ffma r0, u8, r2
st r0, u0
ld.wait r0, u1, r1 unk0=01 unk1=0x1
stop
