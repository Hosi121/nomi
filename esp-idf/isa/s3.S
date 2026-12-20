    .section .text.nomi_sum16, "ax", @progbits
    .p2align 2
    .global nomi_sum16
    .type nomi_sum16, @function
nomi_sum16:
    entry sp, 16
    ee.zero.qacc
    movi a6, 1
    ee.movi.32.q q1, a6, 0
    loopnez a5, 1f
    ee.vld.128.xp q0, a3, a4
    ee.vsmulas.s8.qacc q0, q1, 0
1:  ee.st.qacc_l.l.128.ip a2, 16
    ee.st.qacc_l.h.32.ip a2, 16
    ee.st.qacc_h.l.128.ip a2, 16
    ee.st.qacc_h.h.32.ip a2, 0
    retw
    .size nomi_sum16, .-nomi_sum16

    .section .text.nomi_dot_s8, "ax", @progbits
    .p2align 2
    .global nomi_dot_s8
    .type nomi_dot_s8, @function
nomi_dot_s8:
    entry sp, 16
    ee.zero.accx
    movi a5, 0
    loopnez a4, 1f
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a3, 16
    ee.vmulas.s8.accx q0, q1
1:  ee.srs.accx a2, a5, 0
    retw
    .size nomi_dot_s8, .-nomi_dot_s8

// One output channel across a contiguous band of INT16 pixels. The bias
// includes the half-up increment and each accumulator prefix fits 40 bits.
    .section .text.nomi_point_s16, "ax", @progbits
    .p2align 2
    .global nomi_point_s16
    .type nomi_point_s16, @function
nomi_point_s16:
    entry sp, 16
    l32i a8, a2, 0
    l32i a9, a2, 4
    l32i a6, a2, 8
    l32i a7, a2, 12
    l32i a10, a2, 16
    l32i a11, a2, 20
    l32i a14, a2, 24
    l32i a15, a2, 28
    mov a12, a4
1:  wur.accx_0 a8
    wur.accx_1 a9
    mov a4, a12
    loopnez a6, 2f
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a4, 16
    ee.vmulas.s16.accx q0, q1
2:  ee.srs.accx a13, a7, 0
    clamps a13, a13, 15
    max a13, a13, a14
    s16i a13, a5, 0
    add a3, a3, a15
    add a5, a5, a10
    addi a11, a11, -1
    bnez a11, 1b
    retw
    .size nomi_point_s16, .-nomi_point_s16

    .section .text.nomi_dot_s16, "ax", @progbits
    .p2align 2
    .global nomi_dot_s16
    .type nomi_dot_s16, @function
nomi_dot_s16:
    entry sp, 16
    ee.zero.accx
    loopnez a4, 1f
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a3, 16
    ee.vmulas.s16.accx q0, q1
1:  rur.accx_0 a2
    rur.accx_1 a3
    sext a3, a3, 7
    retw
    .size nomi_dot_s16, .-nomi_dot_s16

    .section .text.nomi_mac16, "ax", @progbits
    .align 4
    .global nomi_mac16
    .type nomi_mac16, @function
// a2 = aligned 64-byte result, a3 = inputs, a4 = weights, a5 = safe tile count.
.macro nomi_mac12
    .irp lane,2,4,6,8,10,12
        ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, \lane
        ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, (\lane+1)
    .endr
.endm
.macro nomi_mac14
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 1
    nomi_mac12
.endm
.macro nomi_next_tile input
    nomi_mac14
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q0, \input, q2, q0, 15
    ee.vld.128.ip q2, a4, 16
.endm
.macro nomi_dense_row count, input=a3
    ee.vld.128.ip q0, \input, 16
    ee.vld.128.ip q1, a4, 16
    ee.vld.128.ip q2, a4, 16
    addi \count, \count, -1
    loopnez \count, 2f
    nomi_next_tile \input
2:  nomi_mac14
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
.endm
nomi_mac16:
    entry sp, 16
    ee.zero.qacc
    nomi_dense_row a5
    ee.st.qacc_l.l.128.ip a2, 16
    ee.st.qacc_l.h.32.ip a2, 16
    ee.st.qacc_h.l.128.ip a2, 16
    ee.st.qacc_h.h.32.ip a2, 4
    retw
    .size nomi_mac16, .-nomi_mac16

// One bounded group ending mid-vector. The last sixteen filter rows
// overlap the preceding group of taps. Leading zeros in a6 suppress
// the overlap without reading past either the input or the filter.
    .section .text.nomi_mac_suffix16, "ax", @progbits
    .align 4
    .global nomi_mac_suffix16
    .type nomi_mac_suffix16, @function
nomi_mac_suffix16:
    entry sp, 16
    ee.zero.qacc
    nomi_dense_row a5
    mov a4, a7
    ee.vld.128.ip q0, a6, 0
    ee.vld.128.ip q1, a4, 16
    ee.vld.128.ip q2, a4, 16
    nomi_mac14
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
    ee.st.qacc_l.l.128.ip a2, 16
    ee.st.qacc_l.h.32.ip a2, 16
    ee.st.qacc_h.l.128.ip a2, 16
    ee.st.qacc_h.h.32.ip a2, 4
    retw
    .size nomi_mac_suffix16, .-nomi_mac_suffix16

// Restore the parameter pointer on the last load. This keeps all four
// aligned loads in a single sequence without copying the pointer per pixel.
.macro nomi_load_bias
    ee.ld.qacc_l.l.128.ip a2, 16
    ee.ld.qacc_l.h.32.ip a2, 16
    ee.ld.qacc_h.l.128.ip a2, 16
    ee.ld.qacc_h.h.32.ip a2, -48
.endm

#include "projection16.inc"

// Each input vector feeds eight filters in parallel. The caller has
// bounded every partial sum, including the half-up bias, to 40 bits.
.macro nomi_s16_mac6
    .irp lane,0,2,4
        ee.vsmulas.s16.qacc.ld.incp q1, a4, q1, q0, \lane
        ee.vsmulas.s16.qacc.ld.incp q2, a4, q2, q0, (\lane+1)
    .endr
.endm
    .section .text.nomi_project_s16, "ax", @progbits
    .align 4
    .global nomi_project_s16
    .type nomi_project_s16, @function
nomi_project_s16:
    entry sp, 16
    l32i a6, a2, 80
    l32i a11, a2, 100
    l32i a12, a2, 104
    l32i a14, a2, 116
    l8ui a8, a2, 64
    ee.zero.q q4
    l32i a7, a2, 84
    addi a7, a7, -1
    l32i a13, a2, 96
    bnei a13, 1, .Lproject_rows
    slli a10, a7, 4
    sub a11, a11, a10
    addi a11, a11, -16
    ee.vld.128.ip q5, a4, 16
    ee.vld.128.ip q6, a4, 16
    mov a15, a4
1:  nomi_load_bias
    mov a4, a15
    nomi_proj16_first ee, a3, a4
    loopnez a7, 3f
    nomi_proj16_next ee, a3, a4
3:  nomi_proj16_last ee, a4
    ee.srcmb.s16.qacc q0, a8, 0
    beqz a14, 4f
    ee.vmax.s16 q0, q0, q4
4:  ee.vst.128.xp q0, a5, a12
    add a3, a3, a11
    addi a6, a6, -1
    bnez a6, 1b
    retw
.Lproject_rows:
    l32i a9, a2, 88
    l32i a10, a2, 92
    mov a15, a4
1:  mov a4, a15
    mov a14, a3
    nomi_load_bias
    l32i a13, a2, 96
3:  ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a4, 16
    ee.vld.128.ip q2, a4, 16
    loopnez a7, 2f
    nomi_s16_mac6
    ee.vsmulas.s16.qacc.ld.incp q1, a4, q1, q0, 6
    ee.vsmulas.s16.qacc.ld.incp q0, a3, q2, q0, 7
    ee.vld.128.ip q2, a4, 16
2:  nomi_s16_mac6
    ee.vsmulas.s16.qacc q1, q0, 6
    ee.vsmulas.s16.qacc q2, q0, 7
    add a3, a3, a9
    add a4, a4, a10
    addi a13, a13, -1
    bnez a13, 3b
    ee.srcmb.s16.qacc q0, a8, 0
    l32i a13, a2, 116
    beqz a13, 4f
    ee.vmax.s16 q0, q0, q4
4:  ee.vst.128.xp q0, a5, a12
    add a3, a14, a11
    addi a6, a6, -1
    bnez a6, 1b
    retw
    .size nomi_project_s16, .-nomi_project_s16

// Using a signed offset from the table midpoint avoids an XOR and
// preserves the upper endpoint after rounding the sample toward +infinity.
    .section .text.nomi_lookup_i16, "ax", @progbits
    .align 4
    .global nomi_lookup_i16
    .type nomi_lookup_i16, @function
nomi_lookup_i16:
    entry sp, 16
    addmi a2, a2, 2048
    loopnez a5, 1f
    l16si a6, a3, 0
    addi a6, a6, 16
    srai a6, a6, 5
    addx2 a6, a6, a2
    l16ui a6, a6, 0
    s16i a6, a4, 0
    addi a3, a3, 2
    addi a4, a4, 2
1:  retw
    .size nomi_lookup_i16, .-nomi_lookup_i16

// Eight-bit shifts only. The new low bytes are zero, including for
// negative samples. Narrowing keeps the high bytes after a saturating
// half-up increment so 0x7f80 through 0x7fff cannot wrap to -128.
    .section .text.nomi_widen_i8, "ax", @progbits
    .align 4
    .global nomi_widen_i8
    .type nomi_widen_i8, @function
nomi_widen_i8:
    entry sp, 16
    loopnez a4, 1f
    ee.zero.q q0
    ee.vld.128.ip q1, a2, 16
    ee.vzip.8 q0, q1
    ee.vst.128.ip q0, a3, 16
    ee.vst.128.ip q1, a3, 16
1:  retw
    .size nomi_widen_i8, .-nomi_widen_i8

    .section .rodata.nomi_half8, "a", @progbits
    .p2align 4
.Lnomi_half8:
    .short 128,128,128,128,128,128,128,128
    .section .text.nomi_narrow_i16, "ax", @progbits
    .align 4
    .global nomi_narrow_i16
    .type nomi_narrow_i16, @function
nomi_narrow_i16:
    entry sp, 16
    movi a6, .Lnomi_half8
    ee.vld.128.ip q2, a6, 0
    loopnez a4, 1f
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a2, 16
    ee.vadds.s16 q0, q0, q2
    ee.vadds.s16 q1, q1, q2
    ee.vunzip.8 q0, q1
    ee.vst.128.ip q1, a3, 16
1:  retw
    .size nomi_narrow_i16, .-nomi_narrow_i16

// q7 converts signed activations to compact table offsets before extraction.
    .section .rodata.nomi_lut_flip, "a", @progbits
    .p2align 4
.Lnomi_lut_flip:
    .fill 16, 1, 128

.macro nomi_prepare_lut
    movi a8, .Lnomi_lut_flip
    ee.vld.128.ip q7, a8, 0
.endm

// q0 holds the sixteen rounded outputs; a6 is the table, a5 the destination.
// a7 selects a word column (0..3) or the legacy compact table (5).
// Preserve q3..q6 (cached weights) and a11 (strip geometry).
// The last vector store of the linear case can be omitted on this path.
.macro nomi_lookup
    // call0 needs the return register in the current window. a13 is free
    // after the last product and the caller reloads it on the next pixel.
    mov a13, a0
    call0 .Lnomi_lookup_bytes
    mov a0, a13
.endm

    .section .text.nomi_lookup_bytes, "ax", @progbits
    .p2align 2
.macro nomi_lookup_word lane
        ee.movi.32.a q0, a7, \lane
        extui a8, a7, 0, 8
        extui a9, a7, 8, 8
        extui a10, a7, 16, 8
        extui a7, a7, 24, 8
        add a8, a8, a6
        add a9, a9, a6
        add a10, a10, a6
        add a7, a7, a6
        l8ui a8, a8, 0
        l8ui a9, a9, 0
        l8ui a10, a10, 0
        l8ui a7, a7, 0
        s8i a8, a5, 4*\lane
        s8i a9, a5, 4*\lane+1
        s8i a10, a5, 4*\lane+2
        s8i a7, a5, 4*\lane+3
.endm
.Lnomi_lookup_bytes:
    blti a7, 4, .Lbank_full
    ee.xorq q0, q0, q7
    nomi_lookup_word 2
    nomi_lookup_word 3
    nomi_lookup_word 0
    nomi_lookup_word 1

    addi a5, a5, 16
    ret.n


.Lnomi_lookup_half:
    blti a7, 4, .Lbank_half
    ee.xorq q0, q0, q7
    nomi_lookup_word 0
    nomi_lookup_word 1
    addi a5, a5, 8
    ret.n

// Each unsigned byte indexes a four-byte entry in one shared
// word bank. Read high offsets first, then overwrite low offsets in
// descending order so the gather never consumes a previously loaded word.
.macro nomi_gather_words indices, upper
    .irp lane,0,1,2,3
        ee.ldxq.32 \upper, \indices, a6, \lane, (\lane+4)
    .endr
    .irp lane,3,2,1,0
        ee.ldxq.32 \indices, \indices, a6, \lane, \lane
    .endr
    ee.vunzip.16 \indices, \upper
.endm

.macro nomi_store_lookup_pair lo, hi
    ee.vunzip.8 \lo, \hi
    bbsi a7, 0, 1f
    ee.vst.128.ip \lo, a5, 16
    ret.n
1:  ee.vst.128.ip \hi, a5, 16
    ret.n
.endm
.macro nomi_gather_bank
    ee.zero.q q7
    ee.vzip.8 q0, q7
    nomi_gather_words q0, q1
    nomi_gather_words q7, q2
.endm
.Lbank_full:
    nomi_gather_bank
    bbsi a7, 1, .Lhigh_pair
    nomi_store_lookup_pair q0, q7
.Lhigh_pair:
    nomi_store_lookup_pair q1, q2

// The 8-lane projection writes two words. Unzip the one group of
// eight records again to get columns 0/2 in q0 and 1/3 in q1.
.macro nomi_store_lookup_words reg, lane
    ee.movi.32.a \reg, a8, \lane
    ee.movi.32.a \reg, a9, (\lane+1)
    s32i a8, a5, 0
    s32i a9, a5, 4
    addi a5, a5, 8
    ret.n
.endm
.Lbank_half:
    ee.zero.q q7
    ee.vzip.8 q0, q7
    nomi_gather_words q0, q1
    ee.vunzip.8 q0, q1
    bbsi a7, 1, 2f
    bbsi a7, 0, 1f
    nomi_store_lookup_words q0, 0
1:  nomi_store_lookup_words q1, 0
2:  bbsi a7, 0, 3f
    nomi_store_lookup_words q0, 2
3:  nomi_store_lookup_words q1, 2

    .section .text.nomi_lut16, "ax", @progbits
    .p2align 2
    .global nomi_lut16
    .type nomi_lut16, @function
.macro nomi_lut_column low, high, selected
    loopnez a12, 1f
    ee.vld.128.ip q0, a3, 16
    nomi_gather_bank
    ee.vunzip.8 \low, \high
    ee.vst.128.ip \selected, a5, 16
1:  retw
.endm
nomi_lut16:
    entry sp, 16
    mov a12, a5
    mov a5, a4
    mov a14, a6
    mov a6, a2
    bgei a14, 4, .Lcompact_bulk
    // The selected column is common to every sixteen-byte chunk.
    bbsi a14, 1, .Lupper_columns
    bbsi a14, 0, .Lcolumn1
    nomi_lut_column q0, q7, q0
.Lcolumn1:
    nomi_lut_column q0, q7, q7
.Lupper_columns:
    bbsi a14, 0, .Lcolumn3
    nomi_lut_column q1, q2, q1
.Lcolumn3:
    nomi_lut_column q1, q2, q2
.Lcompact_bulk:
    nomi_prepare_lut
    loopnez a12, 1f
    ee.vld.128.ip q0, a3, 16
    mov a7, a14
    nomi_lookup
1:  retw
    .size nomi_lut16, .-nomi_lut16

// A null table with column 4 requests ReLU on the rounded signed bytes.
.macro nomi_linear_activation
    l32i a8, a2, 116
    beqz a8, .Lunclamped\@
    ee.zero.q q1
    ee.vmax.s8 q0, q0, q1
.Lunclamped\@:
.endm

.macro nomi_finish
    l8ui a8, a2, 64
    ee.srcmb.s8.qacc q0, a8, 0
    l32i a6, a2, 112
    beqz a6, .Llinear\@
    l32i a7, a2, 116
    nomi_lookup
    j .Lfinished\@
.Llinear\@:
    nomi_linear_activation
    ee.vst.128.ip q0, a5, 16
.Lfinished\@:
.endm

.macro nomi_project name, depthwise, strip=0, partial=0, wide=0
    .section .text.\name, "ax", @progbits
    .align 4
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    .if !\wide
        nomi_prepare_lut
    .endif
    .if \strip
        mov a14, a3
        mov a15, a4
    .endif
5:
    nomi_load_bias
    l32i a6, a2, 80
    l32i a11, a2, 88
    l32i a12, a2, 92
    .if \depthwise
        l32i a13, a2, 96
    .endif
3:  mov a9, a3
    mov a10, a4
    l32i a7, a2, 84
    .if \depthwise
        loopnez a7, 4f
        .if \partial
            ee.vld.l.64.ip q0, a3, 8
            .if \partial == 16
                ee.vld.h.64.ip q0, a3, 8
            .endif
            add a3, a3, a13
        .else
            ee.vld.128.xp q0, a3, a13
        .endif
        .if \partial == 8
            ee.vld.l.64.ip q1, a4, 8
        .else
            ee.vld.128.ip q1, a4, 16
        .endif
        .if \wide
            ee.vmulas.s16.qacc q0, q1
        .else
            ee.vmulas.s8.qacc q0, q1
        .endif
4:
    .else
        nomi_dense_row a7
    .endif
    add a3, a9, a11
    add a4, a10, a12
    addi a6, a6, -1
    bnez a6, 3b
    .if \wide
        l8ui a8, a2, 64
        ee.srcmb.s16.qacc q0, a8, 0
        l32i a8, a2, 116
        beqz a8, 7f
        ee.zero.q q1
        ee.vmax.s16 q0, q0, q1
7:      ee.vst.128.ip q0, a5, 16
    .elseif \partial
        l8ui a8, a2, 64
        ee.srcmb.s8.qacc q0, a8, 0
        nomi_linear_activation
        ee.vst.l.64.ip q0, a5, 8
        .if \partial == 16
            ee.vst.h.64.ip q0, a5, 8
        .endif
    .else
        nomi_finish
    .endif
    .if \strip
        l32i a8, a2, 108
        beq a5, a8, 6f
        l32i a8, a2, 100
        add a14, a14, a8
        mov a3, a14
        mov a4, a15
        l32i a8, a2, 104
        add a5, a5, a8
        j 5b
6:
    .endif
    retw
    .size \name, .-\name
.endm

nomi_project nomi_dense16, 0
nomi_project nomi_depth_strip16, 1, 1
nomi_project nomi_depth_s16, 1, 1, 0, 1
// For NHWC pitches divisible by 8 but not 16, the residual pixel step
// excludes the 8 or 16 bytes already consumed by the half-vector loads.
nomi_project nomi_depth_strip16_unaligned, 1, 1, 16
nomi_project nomi_depth_strip8, 1, 1, 8

#include "depth3.inc"

.macro nomi_depth3_kernel name, partial
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    nomi_depth3_weights ee, a4, \partial
    mov a15, a6
    l32i a12, a2, 96
    l32i a11, a2, 88
    l32i a14, a2, 100
    sub a14, a14, a12
    sub a14, a14, a12
    l8ui a6, a2, 64
    l32i a13, a2, 104
    .if \partial == 16
        // The low half loads already advanced the input by 8 bytes.
        addi a14, a14, -8
        addi a12, a12, -8
    .endif
    .if \partial
        addi a13, a13, 8
    .else
        addi a13, a13, 16
    .endif
    ee.zero.q q3
    l32i a8, a2, 116
    bnez a8, 1f
    // A max with -128 preserves all signed bytes on the linear path.
    movi a8, .Lnomi_lut_flip
    ee.vld.128.ip q3, a8, 0
1:  add a9, a3, a11
    add a10, a9, a11
    l32i a11, a7, 0
3:  loopnez a15, 2f
    nomi_load_bias
    .if \partial
        nomi_depth3_partial ee, \partial, a3, a9, a10, a12, a4, a14
    .else
        nomi_depth3_taps ee, a3, a9, a10, a12, a4, a14
    .endif
    ee.srcmb.s8.qacc q0, a6, 0
    ee.vmax.s8 q0, q0, q3
    nomi_depth3_store ee, \partial, a5, a13
2:  addi a11, a11, -1
    beqz a11, 4f
    l32i a8, a7, 4
    add a3, a3, a8
    add a9, a9, a8
    add a10, a10, a8
    l32i a8, a7, 8
    add a5, a5, a8
    j 3b
4:  retw
    .size \name, .-\name
.endm
// One call per 16-channel block shares the shift and clamp across
// all corners and sides. Each side keeps all six weights in registers.
.macro nomi_edge_run rows, cols
    nomi_edge_weights ee, a9, \rows, \cols
    l8ui a15, a2, 64
    .if \rows * \cols == 6
        l32i a9, a6, 8
        loopnez a9, 1f
    .endif
    nomi_load_bias
    nomi_edge_taps ee, a8, a9, a11, a12, a13, \rows, \cols
    ee.srcmb.s8.qacc q0, a15, 0
    ee.vmax.s8 q0, q0, q3
    ee.vst.128.xp q0, a10, a14
1:
.endm

    .section .text.nomi_depth3_edges16, "ax", @progbits
    .align 4
    .global nomi_depth3_edges16
    .type nomi_depth3_edges16, @function
nomi_depth3_edges16:
    entry sp, 16
    l32i a11, a2, 96
    ee.zero.q q3
    l32i a8, a2, 116
    bnez a8, .Ledge_next
    movi a8, .Lnomi_lut_flip
    ee.vld.128.ip q3, a8, 0
.Ledge_next:
    l32i a8, a6, 0
    l32i a10, a6, 4
    l8ui a9, a6, 24
    l32i a12, a6, 12
    l32i a13, a6, 16
    l32i a14, a6, 20
    add a8, a8, a3
    add a10, a10, a5
    add a9, a9, a4
    l8ui a15, a6, 26
    beqi a15, 3, .Ledge_horizontal
    l8ui a15, a6, 25
    beqi a15, 3, .Ledge_vertical
    nomi_edge_run 2, 2
    j .Ledge_done
.Ledge_horizontal:
    nomi_edge_run 2, 3
    j .Ledge_done
.Ledge_vertical:
    nomi_edge_run 3, 2
.Ledge_done:
    addi a6, a6, 28
    bne a6, a7, .Ledge_next
    retw
    .size nomi_depth3_edges16, .-nomi_depth3_edges16

nomi_depth3_kernel nomi_depth3_strip16, 0
nomi_depth3_kernel nomi_depth3_partial16, 16
nomi_depth3_kernel nomi_depth3_partial8, 8

// Unroll two to seven visible columns. Keep the depthwise row loop
// in hardware and reuse the shift and activation floor across pixels.
    .section .text.nomi_depth_rows16, "ax", @progbits
    .align 4
    .global nomi_depth_rows16
    .type nomi_depth_rows16, @function
nomi_depth_rows16:
    entry sp, 16
    ee.zero.q q3
    l32i a8, a2, 116
    bnez a8, 1f
    movi a8, .Lnomi_lut_flip
    ee.vld.128.ip q3, a8, 0
1:  l32i a7, a2, 80
    l32i a9, a2, 96
    l32i a10, a2, 88
    l32i a11, a2, 92
    l32i a12, a2, 100
    l32i a13, a2, 104
    addi a13, a13, 16
    mov a14, a4
    l8ui a15, a2, 64
    l32i a8, a2, 84
    .irp cols,2,3,4,5,6,7
        .if \cols != 7
            bnei a8, \cols, 3f
        .endif
1:      nomi_load_bias
        mov a4, a14
        loopnez a7, 2f
        nomi_depth_row ee, \cols, a3, a4, a9, a10, a11
2:      ee.srcmb.s8.qacc q0, a15, 0
        ee.vmax.s8 q0, q0, q3
        add a3, a3, a12
        ee.vst.128.xp q0, a5, a13
        addi a6, a6, -1
        bnez a6, 1b
        retw
3:
    .endr
    .size nomi_depth_rows16, .-nomi_depth_rows16

// Enter with lanes 0 and 1 accumulated and weights for lanes 2 and 3
// in q1/q2. Leave the final two MACs to the caller at the row boundary.
.macro nomi_tile_advance
    nomi_mac12
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a3, q2, q0, 15
    ee.vld.128.ip q2, a4, 16
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 1
.endm
.macro nomi_strip_tiles count, unroll=0
    .if \unroll
        .rept \unroll
            nomi_tile_advance
        .endr
    .else
        loopnez \count, .Lstrip_last_tile\@
        nomi_tile_advance
    .endif
.Lstrip_last_tile\@:
    nomi_mac12
.endm
.macro nomi_strip_first
    ee.vld.128.ip q0, a3, 16
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q4, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q5, q0, 1
.endm

#include "strip_rows.inc"

.macro nomi_spatial_pixels start, full
\start:
    nomi_load_bias
    .if !\full
        l32i a6, a2, 80
    .endif
    l32i a9, a2, 84
    addi a9, a9, -1
    nomi_strip_rows ee, a9, a6, a3, a4, a11, a12, \full
    nomi_finish
    .if \full
        beq a5, a12, .Lstrip_done
    .else
        l32i a8, a2, 108
        beq a5, a8, .Lstrip_done
    .endif
    add a3, a3, a14
    mov a4, a15
    l32i a8, a2, 104
    add a5, a5, a8
    j \start
.endm

// Carry two filter vectors across every output pixel of this strip. At a
// row boundary the last two MACs fetch the next row's first two vectors.
// The terminal row has no successor and performs plain MACs instead.
    .section .text.nomi_strip16, "ax", @progbits
    .align 4
    .global nomi_strip16
    .type nomi_strip16, @function
nomi_strip16:
    entry sp, 16
    nomi_prepare_lut
    l32i a14, a2, 100
    ee.vld.128.ip q4, a4, 16
    ee.vld.128.ip q5, a4, 16
    mov a15, a4
    l32i a12, a2, 92
    l32i a11, a2, 88
    bnez a12, .Lstrip_generic
    l32i a8, a2, 80
    beqi a8, 3, .Lstrip_three_setup
    nomi_spatial_pixels .Lstrip_generic, 0
.Lstrip_three_setup:
    l32i a12, a2, 108
    nomi_spatial_pixels .Lstrip_three, 1
.Lstrip_done:
    retw
    .size nomi_strip16, .-nomi_strip16

// Rust bounded the change of each accumulator within a row by 393215.
// Resume only when every current lane lies in [-131072, 131071]. Its
// signed value v after shifting by 17 must be -1 or 0. Sum v*(v+1)
// in ACCX: every term is nonnegative and only these two values vanish.
// SRCMB shifts QACC itself, so restore all 320 bits before continuing
// (ESP32-S3 Technical Reference Manual, EE.SRCMB.S8.QACC).
    .section .rodata.nomi_row_ones, "a", @progbits
    .p2align 4
.Lnomi_row_ones:
    .fill 16, 1, 1
.Lnomi_half_ones:
    .fill 8, 2, 1

// ACCX holds every prefix of the signed sum and then of the sum of
// squares. The caller restricts halfword rows to fewer than 512 samples.
.macro nomi_row_moments name, dtype, ones
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    movi a5, \ones
    ee.vld.128.ip q1, a5, 0
    mov a5, a2
    movi a6, 0
    ee.zero.accx
    loopnez a3, 1f
    ee.vld.128.ip q0, a5, 16
    ee.vmulas.\dtype\().accx q0, q1
1:  ee.srs.accx a7, a6, 0
    s32i a7, a4, 0
    ee.zero.accx
    loopnez a3, 2f
    ee.vld.128.ip q0, a2, 16
    ee.vmulas.\dtype\().accx q0, q0
2:  rur.accx_0 a2
    rur.accx_1 a3
    sext a3, a3, 7
    retw
    .size \name, .-\name
.endm
nomi_row_moments nomi_moments_s8, s8, .Lnomi_row_ones
nomi_row_moments nomi_moments_s16, s16, .Lnomi_half_ones

// Keep each FP32 multiplication and addition separate, including the
// half-unit before floor. No conversion can exceed signed 32-bit range.
.macro nomi_normalize name, bytes, bound, load, store
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    lsi f0, a6, 0
    lsi f1, a6, 4
    lsi f2, a6, 8
    lsi f3, a6, 12
    movi a8, 1
    float.s f4, a8, 1
    loopnez a7, 1f
    \load a8, a2, 0
    \load a9, a3, 0
    \load a10, a4, 0
    .if \bytes == 1
        sext a8, a8, 7
        sext a9, a9, 7
        sext a10, a10, 7
    .endif
    float.s f5, a8, 0
    float.s f6, a9, 0
    float.s f7, a10, 0
    sub.s f5, f5, f0
    mul.s f6, f6, f2
    mul.s f7, f7, f3
    mul.s f5, f5, f1
    addi a2, a2, \bytes
    mul.s f5, f5, f6
    addi a3, a3, \bytes
    add.s f5, f5, f7
    addi a4, a4, \bytes
    add.s f5, f5, f4
    floor.s a8, f5, 0
    clamps a8, a8, \bound
    \store a8, a5, 0
    addi a5, a5, \bytes
1:  retw
    .size \name, .-\name
.endm
nomi_normalize nomi_norm_s8, 1, 7, l8ui, s8i
nomi_normalize nomi_norm_s16, 2, 15, l16si, s16i

    .section .text.nomi_checked_strip16, "ax", @progbits
    .align 4
    .global nomi_checked_strip16
    .type nomi_checked_strip16, @function
nomi_checked_strip16:
    entry sp, 80
    nomi_prepare_lut
    movi a8, .Lnomi_row_ones
    ee.vld.128.ip q6, a8, 0
    mov a15, a4
    l32i a14, a2, 100
    l32i a11, a2, 88
    l32i a12, a2, 92
    l32i a8, a2, 84
    slli a8, a8, 4
    sub a11, a11, a8
    slli a8, a8, 4
    sub a12, a12, a8
.Lchecked_pixel:
    nomi_load_bias
    l32i a6, a2, 80
    mov a9, a3
.Lchecked_row:
    l32i a7, a2, 84
    nomi_dense_row a7, a9
    addi a6, a6, -1
    beqz a6, .Lchecked_final
    mov a10, sp
    ee.st.qacc_l.l.128.ip a10, 16
    ee.st.qacc_l.h.32.ip a10, 16
    ee.st.qacc_h.l.128.ip a10, 16
    ee.st.qacc_h.h.32.ip a10, -48
    movi a8, 17
    ee.srcmb.s8.qacc q0, a8, 0
    ee.zero.accx
    ee.vmulas.s8.accx q0, q0
    ee.vmulas.s8.accx q0, q6
    movi a8, 0
    ee.srs.accx a7, a8, 0
    bnez a7, .Lchecked_retry
    ee.ld.qacc_l.l.128.ip a10, 16
    ee.ld.qacc_l.h.32.ip a10, 16
    ee.ld.qacc_h.l.128.ip a10, 16
    ee.ld.qacc_h.h.32.ip a10, 0
    add a9, a9, a11
    add a4, a4, a12
    j .Lchecked_row
.Lchecked_final:
    nomi_finish
    l32i a8, a2, 108
    beq a5, a8, .Lchecked_done
    add a3, a3, a14
    mov a4, a15
    l32i a8, a2, 104
    add a5, a5, a8
    j .Lchecked_pixel
.Lchecked_done:
    movi a2, 1
    retw
.Lchecked_retry:
    movi a2, 0
    retw
    .size nomi_checked_strip16, .-nomi_checked_strip16


    .section .text.nomi_prefix16, "ax", @progbits
    .p2align 2
    .global nomi_prefix16
    .type nomi_prefix16, @function
nomi_prefix16:
    entry sp, 16
    nomi_load_bias
    l32i a7, a2, 84
    nomi_dense_row a7
    ee.st.qacc_l.l.128.ip a5, 16
    ee.st.qacc_l.h.32.ip a5, 16
    ee.st.qacc_h.l.128.ip a5, 16
    ee.st.qacc_h.h.32.ip a5, 0
    retw
    .size nomi_prefix16, .-nomi_prefix16

    .section .text.nomi_join16, "ax", @progbits
    .p2align 2
    .global nomi_join16
    .type nomi_join16, @function
.macro nomi_run_segment input, offset
    l32i a7, a9, \offset
    addi a7, a7, -1
    loopnez a7, 2f
    nomi_next_tile \input
2:
.endm
nomi_join16:
    entry sp, 32
    nomi_prepare_lut
    mov a15, a4
    // The descriptor holds four initialized entries, with null cursors
    // for unused inputs. All four cursors survive the activation lookup.
    s32i a3, sp, 0
    l32i a12, a3, 8
    l32i a14, a3, 16
    l32i a11, a3, 24
    l32i a3, a3, 0
    l32i a8, a2, 84
    bnez a8, .Ljoin_three
.Ljoin_pixel:
    nomi_load_bias
    mov a4, a15
    l32i a9, sp, 0
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a4, 16
    ee.vld.128.ip q2, a4, 16
    nomi_run_segment a3, 4
    nomi_next_tile a12
    nomi_run_segment a12, 12
    beqz a14, .Ljoin_finish
    nomi_next_tile a14
    nomi_run_segment a14, 20
    beqz a11, .Ljoin_finish
    nomi_next_tile a11
    nomi_run_segment a11, 28
.Ljoin_finish:
    nomi_mac14
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
    nomi_finish
    l32i a8, a2, 108
    beq a5, a8, .Ljoin_end
    l32i a8, a2, 104
    add a5, a5, a8
    j .Ljoin_pixel
// Three one-tile inputs are frequent in high-resolution feature maps.
// Avoid the three zero-trip hardware loops on this path.
.Ljoin_three:
    nomi_load_bias
    mov a4, a15
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a4, 16
    ee.vld.128.ip q2, a4, 16
    nomi_next_tile a12
    nomi_next_tile a14
    nomi_mac14
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
    nomi_finish
    l32i a8, a2, 108
    beq a5, a8, .Ljoin_end
    l32i a8, a2, 104
    add a5, a5, a8
    j .Ljoin_three
.Ljoin_end:
    l32i a8, sp, 0
    s32i a3, a8, 0
    s32i a12, a8, 8
    s32i a14, a8, 16
    s32i a11, a8, 24
    retw
    .size nomi_join16, .-nomi_join16

.macro nomi_binary name, instruction
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    loopnez a5, 2f
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a3, 16
    \instruction q2, q0, q1
1:  ee.vst.128.ip q2, a4, 16
2:  retw
    .size \name, .-\name
.endm
nomi_binary nomi_add_i8, ee.vadds.s8
nomi_binary nomi_max_i8, ee.vmax.s8

#include "max_pool.inc"
nomi_pool ee, nomi_pool2_16, 2, 16, a2, a3, a4, a5, a6, a7, a8, a9, a10
nomi_pool ee, nomi_pool2_8,  2,  8, a2, a3, a4, a5, a6, a7, a8, a9, a10
nomi_pool ee, nomi_pool3_16, 3, 16, a2, a3, a4, a5, a6, a7, a8, a9, a10
nomi_pool ee, nomi_pool3_8,  3,  8, a2, a3, a4, a5, a6, a7, a8, a9, a10

#include "average.inc"
// Quarter scale with ties towards positive infinity. Start every signed
// accumulator at two before shifting the four-pixel sum right by two.
    .section .text.nomi_quarters, "ax", @progbits
    .p2align 2
    .global nomi_quarters
    .type nomi_quarters, @function
nomi_quarters:
    entry sp, 16
    add a7, a2, a4
    srli a8, a5, 4
    movi a9, 16
    sub a9, a9, a5
    movi a10, 257
    slli a11, a10, 16
    or a10, a10, a11
    .irp lane,0,1,2,3
        ee.movi.32.q q2, a10, \lane
    .endr
    movi a4, 2
    ee.movi.32.q q3, a4, 0
1:  loopnez a8, 2f
    ee.zero.qacc
    ee.vsmulas.s8.qacc q2, q3, 0
    nomi_four_taps ee, a2, a7, a5, a9
    ee.srcmb.s8.qacc q0, a4, 0
    ee.vst.128.ip q0, a3, 16
2:  add a2, a2, a5
    add a7, a7, a5
    addi a6, a6, -1
    bnez a6, 1b
    retw
    .size nomi_quarters, .-nomi_quarters

// Start with one maximum per byte lane. Four pairwise reductions
// leave the maximum signed score in the first byte.
    .section .text.nomi_softmax_peak, "ax", @progbits
    .p2align 2
    .global nomi_softmax_peak
    .type nomi_softmax_peak, @function
nomi_softmax_peak:
    entry sp, 16
    ee.vld.128.ip q0, a2, 16
    addi a3, a3, -1
    loopnez a3, 1f
    ee.vld.128.ip q1, a2, 16
    ee.vmax.s8 q0, q0, q1
1:  .rept 4
        ee.vunzip.8 q0, q1
        ee.vmax.s8 q0, q0, q1
    .endr
    ee.movi.32.a q0, a2, 0
    sext a2, a2, 7
    retw
    .size nomi_softmax_peak, .-nomi_softmax_peak

// A byte subtraction modulo 256 is the exact distance to the peak.
// Sum from left to right, with one FP32 rounding at each addition.
    .section .text.nomi_softmax_sum, "ax", @progbits
    .p2align 2
    .global nomi_softmax_sum
    .type nomi_softmax_sum, @function
nomi_softmax_sum:
    entry sp, 16
    movi a6, 0
    wfr f0, a6
    loopnez a4, 1f
    l8ui a6, a2, 0
    sub a6, a5, a6
    extui a6, a6, 0, 8
    addx4 a6, a6, a3
    lsi f1, a6, 0
    addi a2, a2, 1
    add.s f0, f0, f1
1:  rfr a2, f0
    retw
    .size nomi_softmax_sum, .-nomi_softmax_sum

    .section .text.nomi_softmax_write, "ax", @progbits
    .p2align 2
    .global nomi_softmax_write
    .type nomi_softmax_write, @function
nomi_softmax_write:
    entry sp, 16
    lsi f0, a7, 0
    lsi f1, a7, 4
    lsi f2, a7, 8
    movi a8, 127
    loopnez a5, 1f
    l8ui a9, a2, 0
    sub a9, a6, a9
    extui a9, a9, 0, 8
    addx4 a9, a9, a3
    lsi f3, a9, 0
    addi a2, a2, 1
    mul.s f3, f3, f0
    mul.s f3, f3, f1
    add.s f3, f3, f2
    trunc.s a9, f3, 0
    min a9, a9, a8
    s8i a9, a4, 0
    addi a4, a4, 1
1:  retw
    .size nomi_softmax_write, .-nomi_softmax_write

// Apply a channel multiplier to every pixel. PReLU scales only the negative
// part and shifts the nonnegative part with saturating doublings.
// Reserve the hardware loop for channels when the shift is 0, 1 or 2.
.macro nomi_scale_rows doubles
.Lscale_row\@:
    mov a13, a4
    .if \doubles > 2
        mov a6, a12
    .else
        loop a12, .Lscale_next\@
    .endif
.Lscale_block\@:
    nomi_load_bias
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a13, 16
    .if \doubles >= 0
        ee.vmax.s8 q2, q0, q4
        ee.vmin.s8 q0, q0, q4
        .if \doubles > 2
            loop a11, 1f
            ee.vadds.s8 q2, q2, q2
1:
        .else
            .rept \doubles
                ee.vadds.s8 q2, q2, q2
            .endr
        .endif
    .endif
    ee.vmulas.s8.qacc q0, q1
    ee.srcmb.s8.qacc q3, a9, 0
    .if \doubles >= 0
        ee.vadds.s8 q3, q3, q2
    .endif
    ee.vst.128.ip q3, a5, 16
.Lscale_next\@:
    .if \doubles > 2
        addi a6, a6, -1
        bnez a6, .Lscale_block\@
    .endif
    addi a10, a10, -1
    bnez a10, .Lscale_row\@
    retw
.endm

    .section .text.nomi_scale_i8, "ax", @progbits
    .p2align 2
    .global nomi_scale_i8
    .type nomi_scale_i8, @function
nomi_scale_i8:
    entry sp, 16
    l8ui a9, a2, 64
    l32i a12, a2, 80
    l32i a10, a2, 84
    l32i a11, a2, 88
    ee.zero.q q4
    bltz a11, .Lscale_mul
    beqz a11, .Lscale_identity
    beqi a11, 1, .Lscale_double
    beqi a11, 2, .Lscale_four
    nomi_scale_rows 3
.Lscale_four:
    nomi_scale_rows 2
.Lscale_mul:
    nomi_scale_rows -1
.Lscale_identity:
    nomi_scale_rows 0
.Lscale_double:
    nomi_scale_rows 1
    .size nomi_scale_i8, .-nomi_scale_i8

    .section .text.nomi_range_i8, "ax", @progbits
    .align 4
    .global nomi_range_i8
    .type nomi_range_i8, @function
nomi_range_i8:
    entry sp, 16
    mov a5, a2
    ee.vld.128.ip q0, a5, 16
    ee.vld.128.ip q1, a5, 16
    loopnez a4, 1f
    ee.vld.128.ip q2, a3, 16
    ee.vmin.s8 q0, q0, q2
    ee.vmax.s8 q1, q1, q2
1:  ee.vst.128.ip q0, a2, 16
    ee.vst.128.ip q1, a2, 16
    retw
    .size nomi_range_i8, .-nomi_range_i8

    .section .text.nomi_weight_sums, "ax", @progbits
    .align 4
    .global nomi_weight_sums
    .type nomi_weight_sums, @function
// Two signed vectors of filter sums. Each pass visits at most 4096 taps.
.macro nomi_sum_sign instruction
    mov a6, a2
    ee.zero.qacc
    loopnez a3, 1f
    ee.vld.128.ip q1, a6, 0
    \instruction q1, q1, q0
    ee.vsmulas.s8.qacc q1, q2, 0
    add a6, a6, a4
1:  ee.st.qacc_l.l.128.ip a5, 16
    ee.st.qacc_l.h.32.ip a5, 16
    ee.st.qacc_h.l.128.ip a5, 16
    ee.st.qacc_h.h.32.ip a5, 16
.endm
nomi_weight_sums:
    entry sp, 16
    ee.zero.q q0
    ee.zero.q q2
    movi a7, 1
    ee.movi.32.q q2, a7, 0
    nomi_sum_sign ee.vmax.s8
    nomi_sum_sign ee.vmin.s8
    retw
    .size nomi_weight_sums, .-nomi_weight_sums

#include "rgb_rows.inc"

    .section .text.nomi_rgb_strip16, "ax", @progbits
    .p2align 2
    .global nomi_rgb_strip16
    .type nomi_rgb_strip16, @function
nomi_rgb_strip16:
    entry sp, 16
    nomi_prepare_lut
    l32i a14, a3, 0
    l32i a11, a3, 4
    addi a11, a11, -16
    l32i a5, a3, 12
    ee.vld.128.ip q3, a4, 16
    ee.vld.128.ip q6, a4, 16
    mov a15, a4
    l32i a8, a2, 112
    beqz a8, .Lrgb_dense
1:  nomi_load_bias
    mov a12, a14
    mov a4, a15
    nomi_rgb_rows ee, a12, a11, a4, q3, q6
    nomi_finish
    l32i a8, a3, 16
    beq a5, a8, 2f
    l32i a8, a3, 8
    add a14, a14, a8
    l32i a8, a3, 20
    add a5, a5, a8
    j 1b
2:  retw
.Lrgb_dense:
    // With no lookup, q7 can hold the signed floor across the strip.
    // The setup above loaded -128. A ReLU changes the floor to zero.
    l32i a7, a2, 116
    beqz a7, 3f
    ee.zero.q q7
3:  l32i a7, a3, 8
    l32i a8, a3, 20
    l32i a9, a3, 16
    sub a9, a9, a5
    add a9, a9, a8
    addi a8, a8, 16
    quou a9, a9, a8
    l8ui a10, a2, 64
    loopnez a9, 4f
    nomi_load_bias
    mov a12, a14
    mov a4, a15
    nomi_rgb_rows ee, a12, a11, a4, q3, q6
    ee.srcmb.s8.qacc q0, a10, 0
    ee.vmax.s8 q0, q0, q7
    add a14, a14, a7
    ee.vst.128.xp q0, a5, a8
4:  retw
    .size nomi_rgb_strip16, .-nomi_rgb_strip16

// An output pitch of 8 mod 16 alternates between the two halves of a
// vector. Write only the live halves and keep the gap to the next pixel.
// The caller handles non-linear lookup tables separately.
.macro nomi_image_strip name, bytes
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    nomi_prepare_lut
    l32i a14, a3, 0
    l32i a11, a3, 4
    addi a11, a11, -16
    l32i a5, a3, 12
    ee.vld.128.ip q3, a4, 16
    ee.vld.128.ip q6, a4, 16
    mov a15, a4
    l32i a7, a3, 8
    l32i a8, a3, 20
    l32i a9, a3, 16
    l32i a6, a3, 32
    l32i a13, a2, 116
    beqz a13, 1f
    ee.zero.q q7
1:  l8ui a10, a2, 64
2:  nomi_load_bias
    mov a12, a14
    mov a4, a15
    nomi_rgb_rows ee, a12, a11, a4, q3, q6, \bytes
    ee.srcmb.s8.qacc q0, a10, 0
    ee.vmax.s8 q0, q0, q7
    ee.vst.l.64.ip q0, a5, 8
    beqi a6, 8, 3f
    ee.vst.h.64.ip q0, a5, 8
3:  beq a5, a9, 4f
    add a5, a5, a8
    add a14, a14, a7
    j 2b
4:  retw
    .size \name, .-\name
.endm
nomi_image_strip nomi_gray_strip, 3
nomi_image_strip nomi_rgb_partial, 9

#include "odd_row.inc"

// Interior 1x1 and 3x3 windows with an odd input or output pitch.
// A direct load is allowed only if both aligned vectors lie in the input.
    .section .text.nomi_unaligned_strip, "ax", @progbits
    .p2align 2
    .global nomi_unaligned_strip
    .type nomi_unaligned_strip, @function
nomi_unaligned_strip:
    entry sp, 16
    l32i a14, a3, 0
    l32i a5, a3, 12
    l32i a10, a3, 28
    srli a11, a10, 4
    extui a10, a10, 0, 4
    mov a15, a4
.Lodd_pixel:
    nomi_load_bias
    mov a4, a15
    mov a12, a14
    l32i a9, a3, 24
    l32i a8, a3, 4
.Lodd_row:
    mov a13, a12
    nomi_odd_row ee, a13, a4, a11, a10, a6
    add a12, a12, a8
    addi a9, a9, -1
    bnez a9, .Lodd_row
    l8ui a8, a2, 64
    ee.srcmb.s8.qacc q0, a8, 0
    l32i a6, a2, 112
    beqz a6, .Lodd_linear
    l32i a7, a2, 116
    nomi_gather_bank
    bbsi a7, 1, .Lodd_high
    ee.vunzip.8 q0, q7
    bbci a7, 0, .Lodd_store
    ee.orq q0, q7, q7
    j .Lodd_store
.Lodd_high:
    ee.vunzip.8 q1, q2
    bbsi a7, 0, .Lodd_three
    ee.orq q0, q1, q1
    j .Lodd_store
.Lodd_three:
    ee.orq q0, q2, q2
    j .Lodd_store
.Lodd_linear:
    nomi_linear_activation
.Lodd_store:
    l32i a6, a3, 32
    beqi a6, 16, .Lodd_full
    // Partial blocks own only the last one or three channels.
    ee.movi.32.a q0, a7, 0
    s8i a7, a5, 0
    beqi a6, 1, .Lodd_partial
    extui a8, a7, 8, 8
    s8i a8, a5, 1
    extui a8, a7, 16, 8
    s8i a8, a5, 2
.Lodd_partial:
    add a5, a5, a6
    j .Lodd_next
.Lodd_full:
    extui a6, a5, 0, 4
    bnez a6, .Lodd_bytes
    ee.vst.128.ip q0, a5, 16
    j .Lodd_next
.Lodd_bytes:
    .irp lane,0,1,2,3
        ee.movi.32.a q0, a7, \lane
        s8i a7, a5, (4*\lane)
        .irp i,1,2,3
            extui a8, a7, (8*\i), 8
            s8i a8, a5, (4*\lane+\i)
        .endr
    .endr
    addi a5, a5, 16
.Lodd_next:
    l32i a8, a3, 16
    beq a5, a8, .Lodd_exit
    l32i a8, a3, 8
    l32i a7, a3, 20
    add a14, a14, a8
    add a5, a5, a7
    j .Lodd_pixel
.Lodd_exit:
    retw
    .size nomi_unaligned_strip, .-nomi_unaligned_strip

// Direct 2x2 and 3x3 strips for 8 inputs and 16 outputs, or 16 inputs and 8 outputs.
.macro nomi_small_strip name, ic, oc, side
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    nomi_prepare_lut
    l32i a14, a3, 0
    l32i a5, a3, 12
    mov a15, a4
5:  nomi_load_bias
    mov a12, a14
    mov a4, a15
    l32i a8, a3, 4
    movi a13, \side
3:  mov a9, a12
    .if \ic == 16
        movi a7, \side
        nomi_dense_row a7, a9
    .else
        ee.ld.128.usar.ip q4, a9, 16
        ee.ld.128.usar.ip q5, a9, 0
        ee.src.q q0, q4, q5
        ee.vld.128.ip q1, a4, 16
        ee.vld.128.ip q2, a4, 16
        nomi_mac14
        .if \side == 2
            ee.vsmulas.s8.qacc q1, q0, 14
            ee.vsmulas.s8.qacc q2, q0, 15
        .else
            ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 14
            ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, 15
            ee.src.q q0, q5, q5
            .irp lane,0,2,4
                ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, \lane
                ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, (\lane+1)
            .endr
            ee.vsmulas.s8.qacc q1, q0, 6
            ee.vsmulas.s8.qacc q2, q0, 7
        .endif
    .endif
    add a12, a12, a8
    addi a13, a13, -1
    bnez a13, 3b
    .if \oc == 8
        l8ui a8, a2, 64
        ee.srcmb.s8.qacc q0, a8, 0
        l32i a6, a2, 112
        beqz a6, .Lhalflinear\@
        l32i a7, a2, 116
        mov a13, a0
        call0 .Lnomi_lookup_half
        mov a0, a13
        j .Lhalfend\@
.Lhalflinear\@:
        nomi_linear_activation
        ee.movi.32.a q0, a7, 0
        s32i a7, a5, 0
        ee.movi.32.a q0, a7, 1
        s32i a7, a5, 4
        addi a5, a5, 8
.Lhalfend\@:
    .else
        nomi_finish
    .endif
    l32i a8, a3, 8
    add a14, a14, a8
    l32i a8, a3, 16
    bne a5, a8, 5b
    retw
    .size \name, .-\name
.endm
nomi_small_strip nomi_8in_strip16, 8, 16, 3
nomi_small_strip nomi_16in_strip8, 16, 8, 3
nomi_small_strip nomi_8in_2x2_strip16, 8, 16, 2
nomi_small_strip nomi_16in_2x2_strip8, 16, 8, 2

// The Q8 variant adds 127 times its last sample to recover the one
// coefficient that can exceed a signed byte. Round only the final sum.
.macro nomi_bilinear name, bits
    .section .text.\name,"ax",@progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    l32i a6, a5, 0
    l32i a7, a5, 4
    l32i a8, a5, 8
    l32i a9, a5, 12
    ee.movi.32.q q0, a4, 0
    movi a10, \bits
    movi a11, -1
    ee.movi.32.q q6, a11, 0
    ee.movi.32.q q6, a11, 1
    ee.movi.32.q q6, a11, 2
    ee.movi.32.q q6, a11, 3
    .if \bits == 8
        movi a11, -128
        extui a11, a11, 0, 15 // bytes -128 and +127
    .else
        movi a11, -32
    .endif
    ee.movi.32.q q7, a11, 0
    loopnez a3, 1f
    ee.zero.qacc
    ee.vsmulas.s8.qacc.ld.incp q1, a6, q6, q7, 0
    ee.vsmulas.s8.qacc.ld.incp q2, a7, q1, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q3, a8, q2, q0, 1
    ee.vsmulas.s8.qacc.ld.incp q4, a9, q3, q0, 2
    ee.vsmulas.s8.qacc q4, q0, 3
    .if \bits == 8
        ee.vsmulas.s8.qacc q4, q7, 1
    .endif
    ee.srcmb.s8.qacc q1, a10, 0
    ee.vst.128.ip q1, a2, 16
1:  retw
    .size \name, .-\name
.endm
nomi_bilinear nomi_bilinear_q6, 6
nomi_bilinear nomi_bilinear_q8, 8

// Interleave two byte planes. Keep both source rotations inside one row.
    .section .text.nomi_interleave,"ax",@progbits
    .p2align 2
    .global nomi_interleave
    .type nomi_interleave, @function
nomi_interleave:
    entry sp, 16
    srli a10, a6, 4
    extui a11, a2, 0, 4
1:  mov a8, a2
    mov a9, a3
    bnez a11, 3f
    loopnez a10, 2f
    ee.vld.128.ip q0, a8, 16
    ee.vld.128.ip q1, a9, 16
    ee.vzip.8 q0, q1
    ee.vst.128.ip q0, a4, 16
    ee.vst.128.ip q1, a4, 16
2:  j 5f
3:  loopnez a10, 5f
    ee.ld.128.usar.ip q2, a8, 16
    ee.ld.128.usar.ip q3, a8, 0
    ee.src.q q0, q2, q3
    ee.ld.128.usar.ip q4, a9, 16
    ee.ld.128.usar.ip q5, a9, 0
    ee.src.q q1, q4, q5
    ee.vzip.8 q0, q1
    ee.vst.128.ip q0, a4, 16
    ee.vst.128.ip q1, a4, 16
5:  bbci a6, 3, 6f
    ee.ld.128.usar.ip q2, a8, 0
    ee.ld.128.usar.ip q3, a9, 0
    ee.src.q q0, q2, q2
    ee.src.q q1, q3, q3
    ee.vzip.8 q0, q1
    ee.vst.128.ip q0, a4, 16
6:  add a2, a2, a7
    add a3, a3, a7
    addi a5, a5, -1
    bnez a5, 1b
    retw
    .size nomi_interleave, .-nomi_interleave

    .section .text.nomi_copy_rows, "ax", @progbits
    .p2align 2
    .global nomi_copy_rows
    .type nomi_copy_rows, @function
nomi_copy_rows:
    entry sp, 16
1:  mov a8, a2
    mov a9, a3
    loopnez a4, 2f
    ee.vld.128.xp q0, a8, a6
    ee.vst.128.xp q0, a9, a7
2:  addi a2, a2, 16
    addi a3, a3, 16
    addi a5, a5, -1
    bnez a5, 1b
    retw
    .size nomi_copy_rows, .-nomi_copy_rows

// Maximum sum of squares over three consecutive NHWC pixels. Maintain the two
// preceding pixel energies in registers; extra windows crossing a row boundary
// only make the upper bound more conservative. Graph validation bounds sums.
// Save the maximum squared norm of one pixel (1x1) or three neighbors (3x3).
.macro nomi_energy_scan name, triple
    .section .text.\name, "ax", @progbits
    .align 4
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    .if \triple
        movi a5, 0
        movi a6, 0
    .endif
    movi a7, 0
    movi a8, 0
1:  ee.zero.accx
    loopnez a4, 2f
    ee.vld.128.ip q0, a2, 16
    ee.vmulas.s8.accx q0, q0
2:  ee.srs.accx a9, a8, 0
    .if \triple
        add a10, a5, a6
        add a10, a10, a9
        maxu a7, a7, a10
        mov a5, a6
        mov a6, a9
    .else
        maxu a7, a7, a9
    .endif
    addi a3, a3, -1
    bnez a3, 1b
    mov a2, a7
    retw
    .size \name, .-\name
.endm
nomi_energy_scan nomi_pixel_energy, 0
nomi_energy_scan nomi_three_pixel_energy, 1

    .section .text.nomi_weight_squares, "ax", @progbits
    .align 4
    .global nomi_weight_squares
    .type nomi_weight_squares, @function
nomi_weight_squares:
    entry sp, 16
    ee.zero.qacc
    loopnez a3, 1f
    ee.vld.128.ip q0, a2, 16
    ee.vmulas.s8.qacc q0, q0
1:  ee.st.qacc_l.l.128.ip a4, 16
    ee.st.qacc_l.h.32.ip a4, 16
    ee.st.qacc_h.l.128.ip a4, 16
    ee.st.qacc_h.h.32.ip a4, 0
    retw
    .size nomi_weight_squares, .-nomi_weight_squares

// All taps within a single input row are contiguous. Carry the input cursor
// forward from the last vector and keep the strip geometry across pixels.
.macro nomi_point_store
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
    ee.srcmb.s8.qacc q0, a7, 0
    ee.vmax.s8 q0, q0, q7
    ee.vst.128.xp q0, a5, a13
.endm

.macro nomi_point_kernel name, partial
    .section .text.\name, "ax", @progbits
    .align 4
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    nomi_prepare_lut
    l32i a11, a2, 84
    l32i a12, a2, 100
    slli a8, a11, 4
    sub a12, a12, a8
    l32i a14, a2, 108
    ee.vld.128.ip q4, a4, 16
    ee.vld.128.ip q5, a4, 16
    addi a11, a11, -1
    mov a15, a4
    .if !\partial
        l32i a8, a2, 112
        beqz a8, .Lpoint_dense\@
        l32i a7, a2, 116
        blti a7, 4, .Lpoint_bank\@
    .endif
5:  nomi_load_bias
    nomi_strip_first
    nomi_strip_tiles a11
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
    .if \partial
        l8ui a8, a2, 64
        ee.srcmb.s8.qacc q0, a8, 0
        nomi_linear_activation
        l32i a8, a2, 96
        blti a8, 8, .Lpartial_short\@
        // An output pitch of 4 mod 8 alternates between 8- and 4-byte
        // alignment. Use word stores for a misaligned full block.
        bbsi a5, 2, .Lpartial_words\@
        ee.vst.l.64.ip q0, a5, 8
        beqi a8, 8, .Lpartial_done\@
        ee.vst.h.64.ip q0, a5, 8
        j .Lpartial_done\@
.Lpartial_words\@:
        .irp lane,0,1,2,3
            ee.movi.32.a q0, a8, \lane
            s32i a8, a5, (4*\lane)
        .endr
        addi a5, a5, 16
        j .Lpartial_done\@
.Lpartial_short\@:
        ee.movi.32.a q0, a9, 0
        beqi a8, 1, .Lpartial_byte\@
        beqi a8, 2, .Lpartial_half\@
        s32i a9, a5, 0
        j .Lpartial_advance\@
.Lpartial_half\@:
        s16i a9, a5, 0
        j .Lpartial_advance\@
.Lpartial_byte\@:
        s8i a9, a5, 0
.Lpartial_advance\@:
        add a5, a5, a8
.Lpartial_done\@:
    .else
        nomi_finish
    .endif
    beq a5, a14, 6f
    add a3, a3, a12
    mov a4, a15
    l32i a8, a2, 104
    add a5, a5, a8
    j 5b
6:  retw
    .if !\partial
// The word gather preserves the shift, column, strides and loop count.
// Keep a0 across the strip, and call the known lookup layout directly.
.Lpoint_bank\@:
    mov a10, a6
    mov a6, a8
    mov a14, a0
    l8ui a8, a2, 64
    l32i a9, a2, 104
.Lbank_pixel\@:
    nomi_load_bias
    mov a4, a15
    nomi_strip_first
    nomi_strip_tiles a11
    add a3, a3, a12
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
    ee.srcmb.s8.qacc q0, a8, 0
    call0 .Lbank_full
    add a5, a5, a9
    addi a10, a10, -1
    bnez a10, .Lbank_pixel\@
    mov a0, a14
    retw
// A floor of -128 leaves linear outputs unchanged. Keep the floor,
// common shift and both strides across the entire strip.
.Lpoint_dense\@:
    l32i a13, a2, 104
    addi a13, a13, 16
    l8ui a7, a2, 64
    l32i a8, a2, 116
    beqz a8, .Lpoint_floor\@
    ee.zero.q q7
.Lpoint_floor\@:
    beqz a11, .Lpoint_single\@
    bnez a12, .Lpoint_pixel\@
    .irp extra,1,3
        beqi a11, \extra, .Lpoint_tiles\@_\extra
    .endr
.Lpoint_pixel\@:
    nomi_load_bias
    mov a4, a15
    nomi_strip_first
    nomi_strip_tiles a11
    add a3, a3, a12
    nomi_point_store
    addi a6, a6, -1
    bnez a6, .Lpoint_pixel\@
    retw
.Lpoint_single\@:
    addi a12, a12, 16
    loopnez a6, .Lpoint16_done\@
    nomi_load_bias
    mov a4, a15
    ee.vld.128.xp q0, a3, a12
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q4, q0, 0
    ee.vsmulas.s8.qacc.ld.incp q2, a4, q5, q0, 1
    nomi_mac12
    nomi_point_store
.Lpoint16_done\@:
    retw
// Contiguous tiles advance the input to the next pixel. Unroll
// the channel loop and use the hardware loop for pixels.
    .irp extra,1,3
.Lpoint_tiles\@_\extra:
        loopnez a6, 2f
        nomi_load_bias
        mov a4, a15
        nomi_strip_first
        nomi_strip_tiles a11, \extra
        nomi_point_store
2:      retw
    .endr
    .endif
    .size \name, .-\name
.endm
nomi_point_kernel nomi_point_strip16, 0
nomi_point_kernel nomi_point_partial16, 1

// Pair each eight-byte input with eight rows of 8 or 16 output weights.
// Adjacent pixels can alternate between 16-byte and 8-byte alignment.
.macro nomi_point8in name, partial
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    nomi_prepare_lut
    l32i a11, a2, 96
    srli a11, a11, 3
    l32i a12, a2, 104
    l32i a14, a2, 108
    mov a15, a4
5:  nomi_load_bias
    mov a4, a15
    loopnez a11, 4f
    ee.vld.l.64.ip q0, a3, 8
    .if \partial == 8
        .irp lane,0,2,4
            ee.vld.l.64.ip q1, a4, 8
            ee.vld.l.64.ip q2, a4, 8
            ee.vsmulas.s8.qacc q1, q0, \lane
            ee.vsmulas.s8.qacc q2, q0, (\lane+1)
        .endr
        ee.vld.l.64.ip q1, a4, 8
        ee.vld.l.64.ip q2, a4, 8
    .else
        ee.vld.128.ip q1, a4, 16
        ee.vld.128.ip q2, a4, 16
        .irp lane,0,2,4
            ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, \lane
            ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, (\lane+1)
        .endr
    .endif
    ee.vsmulas.s8.qacc q1, q0, 6
    ee.vsmulas.s8.qacc q2, q0, 7
4:  .if \partial
        l8ui a8, a2, 64
        ee.srcmb.s8.qacc q0, a8, 0
        nomi_linear_activation
        ee.vst.l.64.ip q0, a5, 8
        .if \partial == 16
            ee.vst.h.64.ip q0, a5, 8
        .endif
    .else
        nomi_finish
    .endif
    beq a5, a14, 6f
    add a5, a5, a12
    j 5b
6:  retw
    .size \name, .-\name
.endm
nomi_point8in nomi_point8in_strip16, 0
nomi_point8in nomi_point8in_partial16, 16
nomi_point8in nomi_point8in_partial8, 8

// Reduce one input channel into eight spatial outputs in channel order.
    .macro nomi_fp32_channel weight, fused
    ee.ldf.128.ip f11, f10, f9, f8, a8, 16
    .if \fused
    madd.s f0, \weight, f8
    madd.s f1, \weight, f9
    madd.s f2, \weight, f10
    madd.s f3, \weight, f11
    .else
    mul.s f8, \weight, f8
    mul.s f9, \weight, f9
    mul.s f10, \weight, f10
    mul.s f11, \weight, f11
    add.s f0, f0, f8
    add.s f1, f1, f9
    add.s f2, f2, f10
    add.s f3, f3, f11
    .endif
    ee.ldf.128.xp f11, f10, f9, f8, a8, a6
    .if \fused
    madd.s f4, \weight, f8
    madd.s f5, \weight, f9
    madd.s f6, \weight, f10
    madd.s f7, \weight, f11
    .else
    mul.s f8, \weight, f8
    mul.s f9, \weight, f9
    mul.s f10, \weight, f10
    mul.s f11, \weight, f11
    add.s f4, f4, f8
    add.s f5, f5, f9
    add.s f6, f6, f10
    add.s f7, f7, f11
    .endif
    .endm

// Add an ordered CHW projection to eight independent pixels at a time.
// a2 = output, a3 = source, a4 = weights, a5 = channels,
// a6 = input plane stride in bytes, a7 = eight-pixel strips.
    .macro nomi_fp32_project name, fused
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    // Consume the shortest prefix that reaches a 16-byte boundary.
    // The last row may end even before that boundary.
    neg a13, a4
    extui a13, a13, 2, 2
    minu a13, a13, a5
    sub a12, a5, a13
    srli a11, a12, 2
    extui a12, a12, 0, 2
    addi a6, a6, -16
.Lproject_strip\@:
    mov a8, a3
    mov a9, a4
    mov a10, a2
    ee.ldf.128.ip f3, f2, f1, f0, a10, 16
    ee.ldf.128.ip f7, f6, f5, f4, a10, 0
    loopnez a13, .Lproject_body\@
    lsip f12, a9, 4
    nomi_fp32_channel f12, \fused
.Lproject_body\@:
    loopnez a11, .Lproject_tail\@
    ee.ldf.128.ip f15, f14, f13, f12, a9, 16
    .irp weight,f12,f13,f14,f15
        nomi_fp32_channel \weight, \fused
    .endr
.Lproject_tail\@:
    loopnez a12, .Lproject_store\@
    lsip f12, a9, 4
    nomi_fp32_channel f12, \fused
.Lproject_store\@:
    ee.stf.128.ip f3, f2, f1, f0, a2, 16
    ee.stf.128.ip f7, f6, f5, f4, a2, 16
    addi a3, a3, 32
    addi a7, a7, -1
    bnez a7, .Lproject_strip\@
    retw
    .size \name, .-\name
    .endm

    nomi_fp32_project nomi_project8, 0
    nomi_fp32_project nomi_project8_fma, 1

// a2 = 64 accumulators, a3 = transposed filter rows, a4 = (offset,
// activation) pairs, a5 = number of pairs. Both buffers and the rows
// are 16-byte aligned. Advance along the filter only within a strip.
    .section .text.nomi_sparse64, "ax", @progbits
    .p2align 2
    .global nomi_sparse64
    .type nomi_sparse64, @function
nomi_sparse64:
    entry sp, 16
    movi a7, 8
    movi a6, 0
    srli a11, a5, 1
    extui a12, a5, 0, 1
.Lsparse_strip:
    mov a9, a4
    mov a10, a2
    ee.ldf.128.ip f3, f2, f1, f0, a10, 16
    ee.ldf.128.ip f7, f6, f5, f4, a10, 0
    loopnez a11, .Lsparse_tail
    ee.ldf.128.ip f15, f14, f13, f12, a9, 16
    rfr a8, f12
    add.n a8, a8, a3
    nomi_fp32_channel f13, 0
    rfr a8, f14
    add.n a8, a8, a3
    nomi_fp32_channel f15, 0
.Lsparse_tail:
    beqz a12, .Lsparse_store
    l32i.n a8, a9, 0
    lsi f12, a9, 4
    add.n a8, a8, a3
    nomi_fp32_channel f12, 0
.Lsparse_store:
    ee.stf.128.ip f3, f2, f1, f0, a2, 16
    ee.stf.128.ip f7, f6, f5, f4, a2, 16
    addi a3, a3, 32
    addi a7, a7, -1
    bnez a7, .Lsparse_strip
    retw
    .size nomi_sparse64, .-nomi_sparse64

// FP32 CHW 3x3. Keep partial sums across all input channels.
#include "../../kernels/esp/src/window3.inc"
.macro sample3 offset
    lsi f13, a10, \offset
.endm
.macro tap3 acc, weight
    mul.s f14, f1\weight, f13
    add.s f\acc, f\acc, f14
.endm

.macro skip_right3 label
    bbsi a7, 2, \label
.endm
.macro s3_strip3 step, size, left, right
    .irp i,0,1,2,3,4,5,6,7
        .if \i < \size
            lsi f\i, a2, (4*\i)
        .endif
    .endr
    mov a10, a3
    mov a11, a4
    mov a12, a6
.Lchannel3\@:
    loop a9, .Ladvance3\@
    lsi f10, a11, 0
    lsi f11, a11, 4
    lsi f12, a11, 8
    addi a11, a11, 12
    window3 \step, \size, \left, \right
    add a10, a10, a7
.Ladvance3\@:
    add a10, a10, a8
    add a11, a11, a5
    addi a12, a12, -1
    bnez a12, .Lchannel3\@
    .irp i,0,1,2,3,4,5,6,7
        .if \i < \size
            ssi f\i, a2, (4*\i)
        .endif
    .endr
    .if !\right
        addi a2, a2, (4*\size)
        addi a3, a3, (4*\size*\step-4*\left)
    .endif
.endm

// a2 = output row, a3 = first input tap, a4 = first filter tap.
// a5 points to [channels, row bytes, plane gap, tap rows, filter gap].
// Put the output width modulo four on the left strip. The right strip
// takes four or eight outputs after all full interior strips.
.macro s3_window3 name, step
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    l32i a6, a5, 0
    l32i a7, a5, 4
    l32i a8, a5, 8
    l32i a9, a5, 12
    l32i a5, a5, 16
    srli a13, a7, 2
    .if \step == 2
        addi a13, a13, 1
        srli a13, a13, 1
    .endif
    extui a14, a13, 0, 2
    srli a13, a13, 2
    addi a13, a13, -2
    .irp size,4,5,6
        bnez a14, 1f
        s3_strip3 \step, \size, 1, 0
        j 2f
1:      addi a14, a14, -1
    .endr
    s3_strip3 \step, 7, 1, 0
2:  srli a14, a13, 1
    beqz a14, 4f
3:  s3_strip3 \step, 8, 0, 0
    addi a14, a14, -1
    bnez a14, 3b
4:  bbsi a13, 0, 5f
    s3_strip3 \step, 4, 0, 1
    retw
5:  s3_strip3 \step, 8, 0, 1
    retw
    .size \name, .-\name
.endm
s3_window3 nomi_window3_s1, 1
s3_window3 nomi_window3_s2, 2

// Keep the first maximal FP32 score. a5 is the byte step between keys.
    .section .text.nomi_score_max, "ax", @progbits
    .p2align 2
    .global nomi_score_max
    .type nomi_score_max, @function
nomi_score_max:
    entry sp, 16
    wfr f0, a4
    loopnez a3, 1f
    lsxp f1, a2, a5
    olt.s b0, f0, f1
    movt.s f0, f1, b0
1:  rfr a2, f0
    retw
    .size nomi_score_max, .-nomi_score_max

/* Adapted from libm 0.2.16, origin: FreeBSD /usr/src/lib/msun/src/e_expf.c */
/*
 * Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
 */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */


// a2 = scores (and weights), a3 = count, a4 = scale, a5 = scaled max,
// a6 = {sum, stride bytes}, a7 = constants. Return the number of keys processed.
    .section .text.nomi_exp_prefix, "ax", @progbits
    .p2align 2
    .global nomi_exp_prefix
    .type nomi_exp_prefix, @function
nomi_exp_prefix:
    entry sp, 16
    wfr f0, a4
    wfr f1, a5
    const.s f2, 0
    lsi f3, a7, 0
    lsi f4, a7, 4
    lsi f5, a7, 8
    lsi f6, a7, 12
    lsi f7, a7, 16
    lsi f8, a7, 20
    const.s f9, 1
    l32i a11, a7, 24
    l32i a12, a7, 28
    l32i a14, a6, 4
    mov a8, a2
    mov a9, a2
    loopnez a3, .Lexp_done
    lsxp f10, a8, a14
    mul.s f10, f10, f0
    sub.s f10, f10, f1
    rfr a10, f10
    // Negative differences in [-54, -2^-13) take the main path.
    bltu a11, a10, .Lexp_done
    bltu a10, a12, .Lexp_tiny
    // At 0xbeb17218 and 0xbf851592 this chooses the neighboring
    // exponent. Both reductions give the same final FP32 value.
    mul.s f11, f10, f3
    add.s f11, f11, f4
    trunc.s a10, f11, 0
    float.s f11, a10, 0
    // k * LN2_HI is exact over these small integer exponents.
    madd.s f10, f11, f5
    mul.s f13, f11, f6
    mov.s f12, f10
    sub.s f10, f10, f13
    mul.s f14, f10, f10
    mul.s f15, f14, f8
    add.s f15, f15, f7
    mul.s f15, f14, f15
    sub.s f11, f10, f15
    // a = r*c, -d = c-2. Start at y = 1-d/4.
    mul.s f10, f10, f11
    add.s f14, f9, f9
    sub.s f11, f11, f14
    mul.s f15, f4, f4
    const.s f14, 1
    madd.s f14, f11, f15
    .rept 3
    const.s f15, 1
    madd.s f15, f11, f14
    madd.s f14, f15, f14
    .endr
    // q += y*(a-d*q), including the last rounding correction.
    mul.s f15, f10, f14
    madd.s f10, f11, f15
    madd.s f15, f10, f14
    sub.s f15, f15, f13
    add.s f15, f15, f12
    add.s f15, f15, f9
    rfr a13, f15
    slli a10, a10, 23
    add a10, a13, a10
    wfr f10, a10
.Lexp_store:
    ssxp f10, a9, a14
    add.s f2, f2, f10
.Lexp_done:
    ssi f2, a6, 0
    sub a2, a9, a2
    quou a2, a2, a14
    retw
.Lexp_tiny:
    // +0 is the maximum. A positive nonzero bit pattern, including
    // a NaN, belongs to the scalar remainder.
    beqz a10, .Lexp_zero
    bgez a10, .Lexp_done
.Lexp_zero:
    add.s f10, f10, f9
    j .Lexp_store
    .size nomi_exp_prefix, .-nomi_exp_prefix

// QK for depth 64. a2 = scores [keys, pitch], a3 = K, a4 = Q,
// a5 = shared K/Q plane stride in bytes, a6 = pitch in bytes,
// a7 = active groups of four queries. Both matrices are 16-byte aligned.
// Reduce two queries against four keys. The unused half of the Q load
// holds the two products, leaving eight separate sums in f0..f7.
.macro qk_mul key, q0, q1, m0, m1, s0, s1
    mul.s \m0, \q0, \key
    mul.s \m1, \q1, \key
    add.s \s0, \s0, \m0
    add.s \s1, \s1, \m1
.endm

.macro qk_pair q0, q1, m0, m1
    mov a12, a3
    mov a10, a2
.Lqk_keys\@:
    mov a8, a12
    mov a9, a4
    .irp reg, f0,f1,f2,f3,f4,f5,f6,f7
        const.s \reg, 0
    .endr
    loopnez a11, .Lqk_save\@
    ee.ldf.128.xp f11, f10, f9, f8, a8, a5
    ee.ldf.128.xp f15, f14, f13, f12, a9, a5
    qk_mul f8,  \q0, \q1, \m0, \m1, f0, f1
    qk_mul f9,  \q0, \q1, \m0, \m1, f2, f3
    qk_mul f10, \q0, \q1, \m0, \m1, f4, f5
    qk_mul f11, \q0, \q1, \m0, \m1, f6, f7
.Lqk_save\@:
    ssip f0, a10, 4
    ssxp f1, a10, a6
    ssip f2, a10, 4
    ssxp f3, a10, a6
    ssip f4, a10, 4
    ssxp f5, a10, a6
    ssip f6, a10, 4
    ssxp f7, a10, a6
    addi a12, a12, 16
    bne a12, a13, .Lqk_keys\@
    addi a2, a2, 8
.endm

    .section .text.nomi_qk64, "ax", @progbits
    .p2align 2
    .global nomi_qk64
    .type nomi_qk64, @function
nomi_qk64:
    entry sp, 16
    addi a6, a6, -4
    movi a11, 64
    add a13, a3, a5
.Lqk_queries:
    qk_pair f12, f13, f14, f15
    qk_pair f14, f15, f12, f13
    addi a4, a4, 16
    addi a7, a7, -1
    bnez a7, .Lqk_queries
    retw
    .size nomi_qk64, .-nomi_qk64
.purgem qk_pair
.purgem qk_mul

// Interleave eight zero halfwords before the BF16 lanes to expand them
// exactly. Transfer the two vectors to FP registers via an aligned local
// slot. Use independent, ordered products and additions for each row.
    .section .text.nomi_bf16_pair, "ax", @progbits
    .p2align 2
    .global nomi_bf16_pair
    .type nomi_bf16_pair, @function
    .macro ziprow source, sum
    ee.zero.q q0
    ee.vld.128.ip q1, \source, 16
    ee.vzip.16 q0, q1
    ee.vst.128.ip q0, a7, 16
    ee.vst.128.ip q1, a7, -16
    ee.ldf.128.ip f13, f12, f11, f10, a7, 16
    mul.s f10, f10, f2
    mul.s f11, f11, f3
    mul.s f12, f12, f4
    mul.s f13, f13, f5
    add.s \sum, \sum, f10
    add.s \sum, \sum, f11
    add.s \sum, \sum, f12
    add.s \sum, \sum, f13
    ee.ldf.128.ip f13, f12, f11, f10, a7, -16
    mul.s f10, f10, f6
    mul.s f11, f11, f7
    mul.s f12, f12, f8
    mul.s f13, f13, f9
    add.s \sum, \sum, f10
    add.s \sum, \sum, f11
    add.s \sum, \sum, f12
    add.s \sum, \sum, f13
    .endm
nomi_bf16_pair:
    entry sp, 48
    slli a6, a5, 4
    add.n a6, a4, a6
    mov.n a7, sp
    const.s f0, 0
    const.s f1, 0
    extui a8, a3, 0, 4
    loop a5, .Lbf_end
    bnez a8, .Lbf_scalar
    ee.ldf.128.ip f5, f4, f3, f2, a3, 16
    ee.ldf.128.ip f9, f8, f7, f6, a3, 16
    j .Lbf_dot
.Lbf_scalar:
    lsi f2, a3, 0
    lsi f3, a3, 4
    lsi f4, a3, 8
    lsi f5, a3, 12
    lsi f6, a3, 16
    lsi f7, a3, 20
    lsi f8, a3, 24
    lsi f9, a3, 28
    addi a3, a3, 32
.Lbf_dot:
    ziprow a4, f0
    ziprow a6, f1
.Lbf_end:
    ssi f0, a2, 0
    ssi f1, a2, 4
    retw
    .size nomi_bf16_pair, .-nomi_bf16_pair
.purgem ziprow

// Evaluate the sign bound for eight adjacent 3x3 convolutions.
// The FP32 patch and scale are already checked by ReluBand.

    .section .text.nomi_pack8, "ax", @progbits
    .p2align 2
    .global nomi_pack8
    .type nomi_pack8, @function
nomi_pack8:
    entry sp, 16
    wfr f8, a5
    addi a4, a4, -16
    loop a6, 1f
    ee.ldf.128.ip f3, f2, f1, f0, a3, 16
    ee.ldf.128.xp f7, f6, f5, f4, a3, a4
    .irp i, 0, 1, 2, 3, 4, 5, 6, 7
        mul.s f\i, f\i, f8
    .endr
    .irp i, 0, 1, 2, 3
        trunc.s a7, f\i, 0
        s16i a7, a2, 2*\i
    .endr
    .irp i, 4, 5, 6, 7
        trunc.s a8, f\i, 0
        s16i a8, a2, 2*\i
    .endr
    addi a2, a2, 16
1:  retw
    .size nomi_pack8, .-nomi_pack8

    // a5 is the number of eight-coefficient groups after the first.
    .section .text.nomi_screen8, "ax", @progbits
    .p2align 2
    .global nomi_screen8
    .type nomi_screen8, @function
nomi_screen8:
    entry sp, 32
    mov.n a8, a4
    mov.n a4, a2
    mov.n a7, a5
    ee.zero.qacc
    ee.vld.128.ip q5, a4, 16
    ee.vld.128.ip q6, a4, 16
    nomi_proj16_first ee, a3, a4
    loop a7, .Lscreen_end
    nomi_proj16_next ee, a3, a4
.Lscreen_end:
    nomi_proj16_last ee, a4
    ee.srcmb.s16.qacc q0, a8, 0
    mov.n a6, sp
    ee.vst.128.ip q0, a6, 0
    l16si a2, sp, 0
    .irp off,2,4,6,8,10,12,14
    l16si a5, sp, \off
    max a2, a2, a5
    .endr
    retw
    .size nomi_screen8, .-nomi_screen8

// Each pair table packs the positive and negative values of its even
// column at 0/128 and its odd column at 64/192. Nonmembers get a quiet NaN.
    .section .text.nomi_add_pair_prefixes, "ax", @progbits
    .p2align 2
    .global nomi_add_pair_prefixes
    .type nomi_add_pair_prefixes, @function
nomi_add_pair_prefixes:
    entry sp, 16
    movi a15, 511
    slli a15, a15, 22
.Lpair_outer:
    mov a7, a2
    add a9, a4, a5
    addmi a10, a3, 1024
    loop a5, .Lpair_end
    l8ui a11, a4, 0
    l8ui a12, a9, 0
    addi a4, a4, 1
    addi a9, a9, 1
    or a13, a11, a12
    bbci a13, 6, .Lpair_known
    wfr f0, a15
    wfr f1, a15
    wfr f2, a15
    wfr f3, a15
    j .Lpair_write
.Lpair_known:
    slli a11, a11, 4
    slli a12, a12, 4
    add a11, a11, a3
    add a12, a12, a10
    ee.ldf.128.ip f3, f2, f1, f0, a7, 0
    ee.ldf.128.ip f7, f6, f5, f4, a11, 0
    ee.ldf.128.ip f11, f10, f9, f8, a12, 0
    add.s f0, f0, f4
    add.s f1, f1, f5
    add.s f2, f2, f6
    add.s f3, f3, f7
    add.s f0, f0, f8
    add.s f1, f1, f9
    add.s f2, f2, f10
    add.s f3, f3, f11
.Lpair_write:
    ee.stf.128.ip f3, f2, f1, f0, a7, 16
.Lpair_end:
    mov a4, a9
    addmi a3, a3, 4096
    addi a6, a6, -1
    bnez a6, .Lpair_outer
    retw
    .size nomi_add_pair_prefixes, .-nomi_add_pair_prefixes

// Each row packs four 6-bit table indices. A product vector holds one
// value per query. Keep each lane's four additions in feature order.
    .macro nomi_add_interval source, bit, base, lanes
    extui a14, \source, \bit, 6
    .if \lanes == 4
        slli a14, a14, 4
        add a14, a14, \base
        ee.ldf.128.ip f7, f6, f5, f4, a14, 0
        add.s f0, f0, f4
        add.s f1, f1, f5
        add.s f2, f2, f6
        add.s f3, f3, f7
    .else
        slli a14, a14, 5
        add a14, a14, \base
        ee.ldf.128.ip f11, f10, f9, f8, a14, 16
        ee.ldf.128.ip f15, f14, f13, f12, a14, 0
        add.s f0, f0, f8
        add.s f1, f1, f9
        add.s f2, f2, f10
        add.s f3, f3, f11
        add.s f4, f4, f12
        add.s f5, f5, f13
        add.s f6, f6, f14
        add.s f7, f7, f15
    .endif
    .endm
    .macro nomi_interval_row source, bit, lanes
    ee.ldf.128.ip f3, f2, f1, f0, a7, 0
    .if \lanes == 8
        addi a14, a7, 16
        ee.ldf.128.ip f7, f6, f5, f4, a14, 0
    .endif
    nomi_add_interval \source, \bit, a3, \lanes
    nomi_add_interval \source, \bit+6, a8, \lanes
    nomi_add_interval \source, \bit+12, a9, \lanes
    nomi_add_interval \source, \bit+18, a10, \lanes
    ee.stf.128.ip f3, f2, f1, f0, a7, 16
    .if \lanes == 8
        ee.stf.128.ip f7, f6, f5, f4, a7, 16
    .endif
    .endm
    .macro nomi_intervals name, lanes
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    entry sp, 16
    .if \lanes == 4
        slli a15, a5, 6
    .else
        slli a15, a5, 7
    .endif
    add a15, a15, a2
.Linterval_features\@:
    mov a7, a2
    addmi a8, a3, 256*\lanes
    addmi a9, a3, 512*\lanes
    addmi a10, a3, 768*\lanes
.Linterval_four\@:
    l32i a11, a4, 0
    l32i a12, a4, 4
    l32i a13, a4, 8
    addi a4, a4, 12
    nomi_interval_row a11, 0, \lanes
    ssai 24
    src a11, a12, a11
    nomi_interval_row a11, 0, \lanes
    ssai 16
    src a12, a13, a12
    nomi_interval_row a12, 0, \lanes
    nomi_interval_row a13, 8, \lanes
    beq a7, a15, .Linterval_next\@
    j .Linterval_four\@
.Linterval_next\@:
    addmi a3, a3, 1024*\lanes
    addi a6, a6, -1
    beqz a6, .Linterval_done\@
    j .Linterval_features\@
.Linterval_done\@:
    retw
    .size \name, .-\name
    .endm
    nomi_intervals nomi_interval_groups, 4
    nomi_intervals nomi_interval_groups8, 8
    .purgem nomi_intervals
    .purgem nomi_interval_row
    .purgem nomi_add_interval
