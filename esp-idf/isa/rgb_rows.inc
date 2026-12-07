// Each row contains three RGB pixels, nine taps feeding sixteen output lanes.
// The first two filter vectors survive across pixels. Taps 7 and 8 fetch the
// next row's first pair in reverse register order; the final row stops at tap 8.
.macro nomi_rgb_row isa, input, pitch_adjust, weights, even, odd, first, second, more
    // Both loads set the rotation from the address before incrementing.
    // After the second load of a nonterminal row, input points at the next row.
    \isa\().ld.128.usar.ip q4, \input, 16
    .if \more
        \isa\().ld.128.usar.xp q5, \input, \pitch_adjust
    .else
        \isa\().ld.128.usar.ip q5, \input, 0
    .endif
    \isa\().src.q q0, q4, q5
    \isa\().vsmulas.s8.qacc.ld.incp \even, \weights, \first, q0, 0
    \isa\().vsmulas.s8.qacc.ld.incp \odd, \weights, \second, q0, 1
    .irp lane,2,4
        \isa\().vsmulas.s8.qacc.ld.incp \even, \weights, \even, q0, \lane
        \isa\().vsmulas.s8.qacc.ld.incp \odd, \weights, \odd, q0, (\lane+1)
    .endr
    \isa\().vsmulas.s8.qacc.ld.incp \even, \weights, \even, q0, 6
    .if \more
        \isa\().vsmulas.s8.qacc.ld.incp \odd, \weights, \odd, q0, 7
        \isa\().vsmulas.s8.qacc.ld.incp \even, \weights, \even, q0, 8
    .else
        \isa\().vsmulas.s8.qacc \odd, q0, 7
        \isa\().vsmulas.s8.qacc \even, q0, 8
    .endif
.endm

.macro nomi_rgb_rows isa, input, pitch_adjust, weights, first, second
    nomi_rgb_row \isa, \input, \pitch_adjust, \weights, q1, q2, \first, \second, 1
    nomi_rgb_row \isa, \input, \pitch_adjust, \weights, q2, q1, q2, q1, 1
    nomi_rgb_row \isa, \input, \pitch_adjust, \weights, q1, q2, q1, q2, 0
.endm
