// q4..q7 hold the first four depthwise weights throughout the strip.
// Each post-incremented row cursor addresses only its own three pixels.
.macro nomi_depth3_taps isa, row0, row1, row2, channels, weights
    \isa\().vld.128.xp q0, \row0, \channels
    \isa\().vmulas.s8.qacc.ld.xp q1, \row0, \channels, q0, q4
    \isa\().vmulas.s8.qacc.ld.ip q0, \row0, 0, q1, q5
    \isa\().vmulas.s8.qacc.ld.xp q1, \row1, \channels, q0, q6
    \isa\().vmulas.s8.qacc.ld.xp q0, \row1, \channels, q1, q7
    \isa\().vld.128.ip q2, \weights, 16
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, 16, q0, q2
    \isa\().vld.128.ip q0, \row1, 0
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, 16, q0, q2
    \isa\().vld.128.xp q0, \row2, \channels
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, 16, q0, q2
    \isa\().vld.128.xp q0, \row2, \channels
    \isa\().vmulas.s8.qacc.ld.ip q2, \weights, 16, q0, q2
    \isa\().vld.128.ip q0, \row2, 0
    \isa\().vmulas.s8.qacc q0, q2
.endm
