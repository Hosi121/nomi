// One dense filter row contains 16*k + {1,3,5,9} taps. The filter
// cursor advances by exactly this amount, including across row boundaries.
.macro nomi_unaligned_vector isa, input
    \isa\().ld.128.usar.ip q4, \input, 16
    \isa\().ld.128.usar.ip q5, \input, 0
    \isa\().src.q q0, q4, q5
.endm

.macro nomi_odd_row isa, input, weights, tiles, tail, tmp
    \isa\().vld.128.ip q1, \weights, 16
    \isa\().vld.128.ip q2, \weights, 16
    .ifc \isa,ee
        loopnez \tiles, .Lodd_done\@
    .else
        esp.lp.setup 0, \tiles, .Lodd_last\@
    .endif
    nomi_unaligned_vector \isa, \input
    nomi_mac14
    \isa\().vsmulas.s8.qacc.ld.incp q1, \weights, q1, q0, 14
.Lodd_last\@:
    \isa\().vsmulas.s8.qacc.ld.incp q2, \weights, q2, q0, 15
.Lodd_done\@:
    nomi_unaligned_vector \isa, \input
    .ifc \isa,ee
        bnei \tail, 1, .Lodd_more\@
    .else
        li \tmp, 1
        bne \tail, \tmp, .Lodd_more\@
    .endif
    // A one-tap tail preloads one extra weight vector. The caller
    // checks the final padding and we rewind before the next row.
    \isa\().vsmulas.s8.qacc q1, q0, 0
    addi \weights, \weights, -16
    j .Lodd_end\@
.Lodd_more\@:
    \isa\().vsmulas.s8.qacc.ld.incp q1, \weights, q1, q0, 0
    .ifc \isa,ee
        bnei \tail, 3, .Lodd_long\@
    .else
        li \tmp, 3
        bne \tail, \tmp, .Lodd_long\@
    .endif
    \isa\().vsmulas.s8.qacc q2, q0, 1
    \isa\().vsmulas.s8.qacc q1, q0, 2
    j .Lodd_end\@
.Lodd_long\@:
    \isa\().vsmulas.s8.qacc.ld.incp q2, \weights, q2, q0, 1
    \isa\().vsmulas.s8.qacc.ld.incp q1, \weights, q1, q0, 2
    .ifc \isa,ee
        bnei \tail, 5, .Lodd_nine\@
    .else
        li \tmp, 9
        beq \tail, \tmp, .Lodd_nine\@
    .endif
    \isa\().vsmulas.s8.qacc q2, q0, 3
    \isa\().vsmulas.s8.qacc q1, q0, 4
    j .Lodd_end\@
.Lodd_nine\@:
    .irp lane,3,5
        \isa\().vsmulas.s8.qacc.ld.incp q2, \weights, q2, q0, \lane
        \isa\().vsmulas.s8.qacc.ld.incp q1, \weights, q1, q0, (\lane+1)
    .endr
    \isa\().vsmulas.s8.qacc q2, q0, 7
    \isa\().vsmulas.s8.qacc q1, q0, 8
.Lodd_end\@:
.endm
