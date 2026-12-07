// Complete the last two MACs of a nonterminal row while fetching the next
// row's first filter pair. The caller has already applied any clipped gaps.
.macro nomi_strip_next isa, input, weights
    \isa\().vsmulas.s8.qacc.ld.incp q1, \weights, q1, q0, 14
    \isa\().vsmulas.s8.qacc.ld.incp q2, \weights, q2, q0, 15
    \isa\().vld.128.ip q0, \input, 16
    \isa\().vsmulas.s8.qacc.ld.incp q1, \weights, q1, q0, 0
    \isa\().vsmulas.s8.qacc.ld.incp q2, \weights, q2, q0, 1
.endm

// The full path has exactly three input rows and contiguous filter rows.
// Both paths enter the terminal row with the same operands and stop loading
// weights at its final pair.
.macro nomi_strip_rows isa, tiles, rows, input, weights, input_gap, weight_gap, full
    nomi_strip_first
    .if \full
        .rept 2
            nomi_strip_tiles \tiles
            add \input, \input, \input_gap
            nomi_strip_next \isa, \input, \weights
        .endr
        nomi_strip_tiles \tiles
    .else
.Lstrip_row\@:
        nomi_strip_tiles \tiles
        addi \rows, \rows, -1
        beqz \rows, .Lstrip_final\@
        add \input, \input, \input_gap
        add \weights, \weights, \weight_gap
        nomi_strip_next \isa, \input, \weights
        j .Lstrip_row\@
.Lstrip_final\@:
    .endif
    \isa\().vsmulas.s8.qacc q1, q0, 14
    \isa\().vsmulas.s8.qacc q2, q0, 15
.endm
