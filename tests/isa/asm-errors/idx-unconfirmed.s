; error: 6: ld idx r128 is unconfirmed (confirm rows cover r0 to r63); write r128? to emit it as it stands
unk_03000700000000000000 unk1=0xc000000004000
stop
.pad 50
sr 160
ld.wait r0, u1, r128
