// Reduce a complete window at stride two. The channel loop steps each row
// cursor by one vector across all horizontal taps. Advancing one more pixel
// after the last channel lands on the next window. No speculative reads.
.macro nomi_pool_line isa, load, row, step, rewind, kernel, first
    \isa\().\load q1, \row, \step
    .if \kernel == 3
        \isa\().\load q2, \row, \step
        \isa\().vmax.s8 q1, q1, q2
    .endif
    \isa\().\load q2, \row, \rewind
    .if \first
        \isa\().vmax.s8 q0, q1, q2
    .else
        \isa\().vmax.s8 q0, q0, q1
        \isa\().vmax.s8 q0, q0, q2
    .endif
.endm

.macro nomi_pool isa, name, kernel, unit, x, dst, pitch, ch, pixels, y, z, blocks, rewind
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    .ifc \isa,ee
        entry sp, 16
        movi \rewind, \unit
        srli \blocks, \ch, (3 + (\unit / 16))
    .else
        li \rewind, \unit
        srli \blocks, \ch, (3 + (\unit / 16))
    .endif
    add \y, \x, \pitch
    sub \rewind, \rewind, \ch
    .if \kernel == 3
        add \z, \y, \pitch
        sub \rewind, \rewind, \ch
    .endif
1:  .ifc \isa,ee
        loopnez \blocks, 3f
    .else
        esp.lp.setup 0, \blocks, 2f
    .endif
    .if \unit == 16
        nomi_pool_line \isa, vld.128.xp, \x, \ch, \rewind, \kernel, 1
        nomi_pool_line \isa, vld.128.xp, \y, \ch, \rewind, \kernel, 0
        .if \kernel == 3
            nomi_pool_line \isa, vld.128.xp, \z, \ch, \rewind, \kernel, 0
        .endif
2:      \isa\().vst.128.ip q0, \dst, 16
    .else
        nomi_pool_line \isa, vld.l.64.xp, \x, \ch, \rewind, \kernel, 1
        nomi_pool_line \isa, vld.l.64.xp, \y, \ch, \rewind, \kernel, 0
        .if \kernel == 3
            nomi_pool_line \isa, vld.l.64.xp, \z, \ch, \rewind, \kernel, 0
        .endif
2:      \isa\().vst.l.64.ip q0, \dst, 8
    .endif
3:  add \x, \x, \ch
    add \y, \y, \ch
    .if \kernel == 3
        add \z, \z, \ch
    .endif
    addi \pixels, \pixels, -1
    bnez \pixels, 1b
    .ifc \isa,ee
        retw
    .else
        ret
    .endif
    .size \name, .-\name
.endm
