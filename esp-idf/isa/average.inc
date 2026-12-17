// q2 holds a vector of ones. Each pair of loads advances a row cursor
// by exactly one vector. No speculative loads cross the last channel.
.macro nomi_four_taps isa, first, second, next, rewind
    \isa\().vld.128.xp q0, \first, \next
    \isa\().vmulas.s8.qacc.ld.xp q1, \first, \rewind, q0, q2
    \isa\().vmulas.s8.qacc.ld.xp q0, \second, \next, q1, q2
    \isa\().vmulas.s8.qacc.ld.xp q1, \second, \rewind, q0, q2
    \isa\().vmulas.s8.qacc q1, q2
.endm
