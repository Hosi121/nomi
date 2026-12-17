// With an odd number of 8-channel groups, input and output
// addresses stay 8-byte aligned. Weights retain their natural alignment.
.macro nomi_depth3_weights isa, w, partial
    .irp q,q4,q5,q6,q7
        .if \partial == 8
            \isa\().vld.l.64.ip \q, \w, 8
        .else
            \isa\().vld.128.ip \q, \w, 16
        .endif
    .endr
.endm

.macro nomi_depth3_input isa, partial, x, step
    .if \partial == 8
        \isa\().vld.l.64.xp q0, \x, \step
    .else
        \isa\().vld.l.64.ip q0, \x, 8
        \isa\().vld.h.64.xp q0, \x, \step
    .endif
.endm

// Load a visible activation and accumulate it while advancing
// the weight stream by one tap (or rewinding by four taps).
.macro nomi_depth3_pair isa, partial, row, stride, w, delta=1
    nomi_depth3_input \isa, \partial, \row, \stride
    .if \partial == 8
        \isa\().vmulas.s8.qacc q0, q2
        \isa\().vld.l.64.ip q2, \w, (8 * \delta)
    .else
        \isa\().vmulas.s8.qacc.ld.ip q2, \w, (16 * \delta), q0, q2
    .endif
.endm

// The first four weights stay in q4..q7. Rewind the cursor after
// fetching weight nine, without touching the next channel block.
.macro nomi_depth3_partial isa, partial, row0, row1, row2, channels, w, step
    nomi_depth3_input \isa, \partial, \row0, \channels
    \isa\().vmulas.s8.qacc q0, q4
    nomi_depth3_input \isa, \partial, \row0, \channels
    \isa\().vmulas.s8.qacc q0, q5
    nomi_depth3_input \isa, \partial, \row0, \step
    \isa\().vmulas.s8.qacc q0, q6
    nomi_depth3_input \isa, \partial, \row1, \channels
    \isa\().vmulas.s8.qacc q0, q7
    .if \partial == 8
        \isa\().vld.l.64.ip q2, \w, 8
    .else
        \isa\().vld.128.ip q2, \w, 16
    .endif
    nomi_depth3_pair \isa, \partial, \row1, \channels, \w
    nomi_depth3_pair \isa, \partial, \row1, \step, \w
    nomi_depth3_pair \isa, \partial, \row2, \channels, \w
    nomi_depth3_pair \isa, \partial, \row2, \channels, \w, -4
    nomi_depth3_input \isa, \partial, \row2, \step
    \isa\().vmulas.s8.qacc q0, q2
.endm

// The P4 pixel loop ends on the last store, including for split pairs.
.macro nomi_depth3_store isa, partial, out, stride
    .if \partial == 16
        \isa\().vst.l.64.ip q0, \out, 8
    .endif
1:  .if \partial == 8
        \isa\().vst.l.64.xp q0, \out, \stride
    .elseif \partial == 16
        \isa\().vst.h.64.xp q0, \out, \stride
    .else
        \isa\().vst.128.xp q0, \out, \stride
    .endif
.endm

// q4..q7 hold the first four depthwise weights throughout the strip.
// Each final pixel load steps directly to the next window. The ninth
// weight load resets the cursor to the fifth weight for the next pixel.
.macro nomi_depth3_taps isa, row0, row1, row2, channels, weights, step, dtype=s8, rows=3
    \isa\().vld.128.xp q0, \row0, \channels
    \isa\().vmulas.\dtype\().qacc.ld.xp q1, \row0, \channels, q0, q4
    \isa\().vmulas.\dtype\().qacc.ld.xp q0, \row0, \step, q1, q5
    \isa\().vmulas.\dtype\().qacc.ld.xp q1, \row1, \channels, q0, q6
    \isa\().vmulas.\dtype\().qacc.ld.xp q0, \row1, \channels, q1, q7
    \isa\().vld.128.ip q2, \weights, 16
    .if \rows == 2
        // Top or bottom border: load the sixth weight and rewind.
        \isa\().vmulas.\dtype\().qacc.ld.ip q2, \weights, -16, q0, q2
        \isa\().vld.128.xp q0, \row1, \step
    .else
        \isa\().vmulas.\dtype\().qacc.ld.ip q2, \weights, 16, q0, q2
        \isa\().vld.128.xp q0, \row1, \step
        \isa\().vmulas.\dtype\().qacc.ld.ip q2, \weights, 16, q0, q2
        \isa\().vld.128.xp q0, \row2, \channels
        \isa\().vmulas.\dtype\().qacc.ld.ip q2, \weights, 16, q0, q2
        \isa\().vld.128.xp q0, \row2, \channels
        \isa\().vmulas.\dtype\().qacc.ld.ip q2, \weights, -64, q0, q2
        \isa\().vld.128.xp q0, \row2, \step
    .endif
    \isa\().vmulas.\dtype\().qacc q0, q2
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

// Skip the third coefficient of a clipped row. Four taps always fit in
// q1, q2, q4, q5. S3 keeps both remaining taps in registers as well.
// P4 uses one of those registers for per-lane shifts.
.macro nomi_edge_weights isa, w, rows, cols
    \isa\().vld.128.ip q1, \w, 16
    \isa\().vld.128.ip q2, \w, (16 * (4 - \cols))
    \isa\().vld.128.ip q4, \w, 16
    \isa\().vld.128.ip q5, \w, (16 * (4 - \cols))
    .ifc \isa,ee
        .if \rows * \cols == 6
            ee.vld.128.ip q6, \w, 16
            ee.vld.128.ip q7, \w, 0
        .endif
    .endif
.endm

.macro nomi_edge_taps isa, x, w, c, down, step, rows, cols
    \isa\().vld.128.xp q0, \x, \c
    .if \cols == 3
        \isa\().vmulas.s8.qacc.ld.xp q0, \x, \c, q0, q1
        \isa\().vmulas.s8.qacc.ld.xp q0, \x, \down, q0, q2
    .else
        \isa\().vmulas.s8.qacc.ld.xp q0, \x, \down, q0, q1
        \isa\().vmulas.s8.qacc.ld.xp q0, \x, \c, q0, q2
    .endif
    .if \rows * \cols == 4
        \isa\().vmulas.s8.qacc.ld.xp q0, \x, \step, q0, q4
        \isa\().vmulas.s8.qacc q0, q5
    .else
        .if \cols == 3
            \isa\().vmulas.s8.qacc.ld.xp q0, \x, \c, q0, q4
        .else
            \isa\().vmulas.s8.qacc.ld.xp q0, \x, \down, q0, q4
        .endif
        \isa\().vmulas.s8.qacc.ld.xp q0, \x, \c, q0, q5
        .ifc \isa,ee
            ee.vmulas.s8.qacc.ld.xp q0, \x, \step, q0, q6
            ee.vmulas.s8.qacc q0, q7
        .else
            esp.vld.128.ip q7, \w, 16
            esp.vmulas.s8.qacc.ld.ip q7, \w, -16, q0, q7
            esp.vld.128.xp q0, \x, \step
            esp.vmulas.s8.qacc q0, q7
        .endif
    .endif
.endm
