// In a one-row INT16 projection q5 and q6 hold the first two weight
// vectors across pixels. Keep the MAC order for both chips. The final
// two lanes must never load from the next input or weight block.
.macro nomi_proj16_first isa, x, w
    \isa\().vld.128.ip q0, \x, 16
    \isa\().vsmulas.s16.qacc.ld.incp q1, \w, q5, q0, 0
    \isa\().vsmulas.s16.qacc.ld.incp q2, \w, q6, q0, 1
.endm

.macro nomi_proj16_middle isa, w
    .irp lane,2,4
        \isa\().vsmulas.s16.qacc.ld.incp q1, \w, q1, q0, \lane
        \isa\().vsmulas.s16.qacc.ld.incp q2, \w, q2, q0, (\lane+1)
    .endr
.endm

.macro nomi_proj16_next isa, x, w
    nomi_proj16_middle \isa, \w
    \isa\().vsmulas.s16.qacc.ld.incp q1, \w, q1, q0, 6
    \isa\().vsmulas.s16.qacc.ld.incp q0, \x, q2, q0, 7
    \isa\().vld.128.ip q2, \w, 16
    \isa\().vsmulas.s16.qacc.ld.incp q1, \w, q1, q0, 0
2:  \isa\().vsmulas.s16.qacc.ld.incp q2, \w, q2, q0, 1
.endm

.macro nomi_proj16_last isa, w
    nomi_proj16_middle \isa, \w
    \isa\().vsmulas.s16.qacc q1, q0, 6
    \isa\().vsmulas.s16.qacc q2, q0, 7
.endm
