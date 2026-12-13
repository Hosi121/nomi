// q4..q7 hold the first four depthwise weights throughout the strip.
// Each final pixel load steps directly to the next window. The ninth
// weight load resets the cursor to the fifth weight for the next pixel.
.macro nomi_depth3_taps isa, row0, row1, row2, channels, weights, step
    \isa\().vld.128.xp q0, \row0, \channels
    \isa\().vmulas.s8.qacc.ld.xp q1, \row0, \channels, q0, q4
    \isa\().vmulas.s8.qacc.ld.xp q0, \row0, \step, q1, q5
    \isa\().vmulas.s8.qacc.ld.xp q1, \row1, \channels, q0, q6
    \isa\().vmulas.s8.qacc.ld.xp q0, \row1, \channels, q1, q7
    \isa\().vld.128.ip q2, \weights, 16
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, 16, q0, q2
    \isa\().vld.128.xp q0, \row1, \step
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, 16, q0, q2
    \isa\().vld.128.xp q0, \row2, \channels
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, 16, q0, q2
    \isa\().vld.128.xp q0, \row2, \channels
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, -64, q0, q2
    \isa\().vld.128.xp q0, \row2, \step
    \isa\().vmulas.s8.qacc q0, q2
.endm

// The first n-1 activation loads advance one pixel each. The last
// activation and weight loads step to the start of the next visible row,
// including any clipped columns. No reads beyond the final tap.
.macro nomi_depth_row isa, n, x, w, channels, xstep, wstep
    \isa\().vld.128.xp q0, \x, \channels
    \isa\().vld.128.ip q1, \w, 16
    .rept \n - 2
        \isa\().vmulas.s8.qacc.ld.xp q0, \x, \channels, q0, q1
        \isa\().vld.128.ip q1, \w, 16
    .endr
    \isa\().vmulas.s8.qacc.ld.xp q0, \x, \xstep, q0, q1
    \isa\().vld.128.xp q1, \w, \wstep
9:  \isa\().vmulas.s8.qacc q0, q1
.endm
