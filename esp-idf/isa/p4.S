.macro nomi_channel_sum name, instruction
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.zero.qacc
    li t4, 1
    esp.movi.32.q q1, t4, 0
    esp.lp.setup 0, a3, 1f
    esp.vld.128.xp q0, a1, a2
1:  \instruction q0, q1, 0
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, 0
    ret
    .size \name, .-\name
.endm
nomi_channel_sum nomi_sum16, esp.vsmulas.s8.qacc
nomi_channel_sum nomi_sum8_s16, esp.vsmulas.s16.qacc

// One filter per channel. Keep rounding local to this band and saturate
// the signed scalar result before narrowing it to a stored halfword.
    .section .text.nomi_point_s16, "ax", @progbits
    .p2align 2
    .global nomi_point_s16
    .type nomi_point_s16, @function
nomi_point_s16:
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw a4, 8(a0)
    lw a5, 12(a0)
    lw t0, 16(a0)
    lw t1, 20(a0)
    lw a6, 24(a0)
    lw t2, 28(a0)
    li a7, 32767
    mv t6, a2
1:  lw t3, 0(a0)
    lw t4, 4(a0)
    esp.movx.w.xacc.l t3
    esp.movx.w.xacc.h t4
    mv a2, t6
    esp.lp.setup 0, a4, 2f
    esp.vld.128.ip q0, a1, 16
    esp.vld.128.ip q1, a2, 16
2:  esp.vmulas.s16.xacc q0, q1
    esp.srs.s.xacc t3, a5
    bge t3, a6, 3f
    mv t3, a6
3:  ble t3, a7, 4f
    mv t3, a7
4:  sh t3, 0(a3)
    add a1, a1, t2
    add a3, a3, t0
    addi t1, t1, -1
    bnez t1, 1b
    esp.movx.w.cfg t5
    ret
    .size nomi_point_s16, .-nomi_point_s16

// Return the signed 40-bit scalar accumulator through the RV32 i64 ABI.
// The INT8-only entry point has an INT32 bound and returns the low word.
.macro nomi_wide_dot name, width, mixed=0
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.zero.xacc
    esp.lp.setup 0, a2, 1f
    .if \mixed
        esp.vldext.s8.ip q1, q2, a1, 16
        esp.vld.128.ip q0, a0, 16
        esp.vmulas.s16.xacc q0, q1
        esp.vld.128.ip q0, a0, 16
1:      esp.vmulas.s16.xacc q0, q2
    .else
        esp.vld.128.ip q0, a0, 16
        esp.vld.128.ip q1, a1, 16
1:      esp.vmulas.s\width\().xacc q0, q1
    .endif
    esp.movx.r.xacc.l a0
    .if \width == 16
        esp.movx.r.xacc.h a1
        slli a1, a1, 24
        srai a1, a1, 24
    .endif
    ret
    .size \name, .-\name
.endm
nomi_wide_dot nomi_dot_s16, 16
nomi_wide_dot nomi_dot_s16_s8, 16, 1
nomi_wide_dot nomi_dot_s8, 8

// A vector of -1 coefficients gives the negative sum. The second
// pass returns the full dot product of the row with itself.
.macro nomi_moments name, width
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    mv a3, a0
    esp.zero.q q1
    esp.notq q1, q1
    esp.zero.xacc
    esp.lp.setup 0, a1, 1f
    esp.vld.128.ip q0, a3, 16
1:  esp.vmulas.s\width\().xacc q0, q1
    esp.movx.r.xacc.l t4
    neg t4, t4
    sw t4, 0(a2)
    esp.zero.xacc
    esp.lp.setup 0, a1, 2f
    esp.vld.128.ip q0, a0, 16
2:  esp.vmulas.s\width\().xacc q0, q0
    esp.movx.r.xacc.l a0
    esp.movx.r.xacc.h a1
    andi a1, a1, 255
    ret
    .size \name, .-\name
.endm
nomi_moments nomi_moments_s8, 8
nomi_moments nomi_moments_s16, 16

// Apply the same FP32 operations as LayerNorm. Round each product before
// addition. The caller bounds the result to be finite. Clamping to the
// exactly representable output endpoints commutes with rounding to even.
.macro nomi_norm name, load, store, bytes, bound, scaled=0
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    .if \scaled
        mv a5, a4
        flw ft0, 0(a3)
        flw ft1, 4(a3)
        mv a3, a2
    .else
        flw ft0, 0(a4)
        flw ft1, 4(a4)
        flw ft2, 8(a4)
        flw ft3, 12(a4)
    .endif
    li t0, -\bound
    li t1, (\bound-1)
    fcvt.s.w ft4, t0
    fcvt.s.w ft5, t1
    .option push
    .option norvc
    esp.lp.setup 0, a5, 1f
    .irp lane,0,1,2,3
        \load t0, (\lane*\bytes)(a0)
        .if \scaled
            flw ft7, (\lane*8)(a1)
            flw ft8, (\lane*8+4)(a1)
        .else
            \load t1, (\lane*\bytes)(a1)
            \load t2, (\lane*\bytes)(a2)
            fcvt.s.w ft7, t1
            fcvt.s.w ft8, t2
            fmul.s ft7, ft7, ft2
            fmul.s ft8, ft8, ft3
        .endif
        fcvt.s.w ft6, t0
        fsub.s ft6, ft6, ft0
        fmul.s ft6, ft6, ft1
        fmul.s ft6, ft6, ft7
        fadd.s ft6, ft6, ft8
        fmax.s ft6, ft6, ft4
        fmin.s ft6, ft6, ft5
        fcvt.w.s t0, ft6, rne
        \store t0, (\lane*\bytes)(a3)
    .endr
    addi a0, a0, (4*\bytes)
    .if \scaled
        addi a1, a1, 32
    .else
        addi a1, a1, (4*\bytes)
        addi a2, a2, (4*\bytes)
    .endif
1:  addi a3, a3, (4*\bytes)
    .option pop
    ret
    .size \name, .-\name
.endm
nomi_norm nomi_norm_s8, lb, sb, 1, 128
nomi_norm nomi_norm_s16, lh, sh, 2, 32768
nomi_norm nomi_norm_scaled_s8, lb, sb, 1, 128, 1
nomi_norm nomi_norm_scaled_s16, lh, sh, 2, 32768, 1

// Rescale the existing integer accumulator when a tile raises the peak.
// a0: aligned sums, a1: finite scale (FP32 bits), a2: four-word blocks.
    .section .text.nomi_attention_rescale, "ax", @progbits
    .p2align 2
    .global nomi_attention_rescale
    .type nomi_attention_rescale, @function
nomi_attention_rescale:
    fmv.w.x ft4, a1
    .option push
    .option norvc
    esp.lp.setup 0, a2, 1f
    .irp i,0,1,2,3
        lw t\i, (4*\i)(a0)
    .endr
    .irp i,0,1,2,3
        fcvt.s.w ft\i, t\i, rne
    .endr
    .irp i,0,1,2,3
        fmul.s ft\i, ft\i, ft4, rne
    .endr
    .irp i,0,1,2,3
        fcvt.w.s t\i, ft\i, rtz
    .endr
    .irp i,0,1,2,3
        sw t\i, (4*\i)(a0)
    .endr
1:  addi a0, a0, 16
    .option pop
    ret
    .size nomi_attention_rescale, .-nomi_attention_rescale

// Scale four signed QK dots at a time into floating-point logits.
// a0: in-place tile, a1: scale bits, a2: previous peak bits, a3: blocks.
    .section .text.nomi_attention_logits, "ax", @progbits
    .p2align 2
    .global nomi_attention_logits
    .type nomi_attention_logits, @function
nomi_attention_logits:
    fmv.w.x ft4, a1
    fmv.w.x ft5, a2
    .option push
    .option norvc
    esp.lp.setup 0, a3, 1f
    .irp i,0,1,2,3
        lw t\i, (4*\i)(a0)
    .endr
    .irp i,0,1,2,3
        fcvt.s.w ft\i, t\i, rne
    .endr
    .irp i,0,1,2,3
        fmul.s ft\i, ft\i, ft4, rne
    .endr
    .irp i,0,1,2,3
        fmax.s ft5, ft5, ft\i
        fsw ft\i, (4*\i)(a0)
    .endr
1:  addi a0, a0, 16
    .option pop
    fmv.x.w a0, ft5
    ret
    .size nomi_attention_logits, .-nomi_attention_logits

// a0: running sums, a1: signed coefficients, a2: value matrix, a3: width,
// a4: number of 16-row tiles. Walk one group of output channels at a time.
    .section .text.nomi_weighted_sum, "ax", @progbits
    .p2align 2
    .global nomi_weighted_sum
    .type nomi_weighted_sum, @function
nomi_weighted_sum:
    add a7, a2, a3
1:  mv a5, a0
    esp.ld.qacc.l.l.128.ip a5, 16
    esp.ld.qacc.l.h.128.ip a5, 16
    esp.ld.qacc.h.l.128.ip a5, 16
    esp.ld.qacc.h.h.128.ip a5, 0
    mv a5, a1
    mv t4, a2
    esp.lp.setup 0, a4, 2f
    esp.vld.128.ip q0, a5, 16
    .irp lane,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
        esp.vld.128.xp q1, t4, a3
        esp.vsmulas.s8.qacc q1, q0, \lane
    .endr
    esp.vld.128.xp q1, t4, a3
2:  esp.vsmulas.s8.qacc q1, q0, 15
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, 16
    addi a2, a2, 16
    bne a2, a7, 1b
    ret
    .size nomi_weighted_sum, .-nomi_weighted_sum

// Deinterleave low and high halfwords, carrying the low sign into the
// upper word. Return the bitwise OR of all input coefficients for bounds.
    .section .text.nomi_split_weights, "ax", @progbits
    .p2align 2
    .global nomi_split_weights
    .type nomi_split_weights, @function
nomi_split_weights:
    andi t3, a3, 4
    srli a3, a3, 3
    esp.zero.q q2
    esp.zero.q q4
    esp.lp.setup 0, a3, 1f
    esp.vld.128.ip q0, a0, 16
    esp.vld.128.ip q1, a0, 16
    esp.orq q4, q4, q0
    esp.orq q4, q4, q1
    esp.vunzip.16 q0, q1
    esp.vcmp.lt.s16 q3, q0, q2
    esp.vsub.s16 q1, q1, q3
    esp.vst.128.ip q0, a1, 16
1:  esp.vst.128.ip q1, a2, 16
    beqz t3, 2f
    esp.vld.128.ip q0, a0, 0
    esp.zero.q q1
    esp.orq q4, q4, q0
    esp.vunzip.16 q0, q1
    esp.vcmp.lt.s16 q3, q0, q2
    esp.vsub.s16 q1, q1, q3
    esp.vst.128.ip q0, a1, 0
    esp.vst.128.ip q1, a2, 0
2:  esp.movi.32.a q4, a0, 0
    .irp i,1,2,3
        esp.movi.32.a q4, a1, \i
        or a0, a0, a1
    .endr
    ret
    .size nomi_split_weights, .-nomi_split_weights

// One input vector updates eight output filters. Alternate the two
// weight registers so a MAC also fetches the next row of coefficients.
.macro nomi_s16_taps
    .irp lane,0,2,4
        esp.vsmulas.s16.qacc.ld.incp q1, a2, q1, q0, \lane
        esp.vsmulas.s16.qacc.ld.incp q2, a2, q2, q0, (\lane+1)
    .endr
.endm

// Enter the final vector with two rows in q1 and q2. Never prefetch
// past the last complete group or the four live rows of a half group.
.macro nomi_s16_prefix
    esp.vld.128.ip q0, a1, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    beqz a4, .Ls16_last\@
    esp.lp.setup 0, a4, 2f
    nomi_s16_taps
    esp.vsmulas.s16.qacc.ld.incp q1, a2, q1, q0, 6
    esp.vsmulas.s16.qacc.ld.incp q0, a1, q2, q0, 7
2:  esp.vld.128.ip q2, a2, 16
.Ls16_last\@:
.endm

// Eight INT16 value channels across a multiple of four key rows. One
// signed 64-bit accumulator per channel, no scaling or saturation.
    .section .text.nomi_weighted_sum_s16, "ax", @progbits
    .p2align 2
    .global nomi_weighted_sum_s16
    .type nomi_weighted_sum_s16, @function
nomi_weighted_sum_s16:
    // Project the high halfwords first. Keep the value cursor and
    // row count for the low halfword pass over the same rows.
    mv a6, a2
    mv a7, a4
    andi t3, a4, 4
    esp.zero.qacc
.Lvalues_pass:
    li t4, 16
    beq a3, t4, .Lvalues_contiguous
    srli a4, a4, 3
    esp.lp.setup 0, a4, 1f
    esp.vld.128.ip q0, a1, 16
    .irp lane,0,1,2,3,4,5,6
        esp.vld.128.xp q1, a2, a3
        esp.vsmulas.s16.qacc q1, q0, \lane
    .endr
    esp.vld.128.xp q1, a2, a3
1:  esp.vsmulas.s16.qacc q1, q0, 7
    beqz t3, .Lvalues_store
    esp.vld.128.ip q0, a1, 0
    .irp lane,0,1,2,3
        esp.vld.128.xp q1, a2, a3
        esp.vsmulas.s16.qacc q1, q0, \lane
    .endr
.Lvalues_store:
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, -48
    beqz a5, .Lvalues_done
    // Split four 64-bit sums into even and odd halfwords. For
    // [a,b,c,d], keep [a,c] and interleave [0,b] ahead of them.
    // This shifts each lane left 16 with no saturation or rounding.
    .rept 2
        esp.vld.128.ip q0, a0, 16
        esp.vld.128.ip q1, a0, -16
        esp.vunzip.16 q0, q1
        esp.zero.q q2
        esp.vunzip.16 q1, q2
        esp.zero.q q2
        esp.vzip.16 q2, q1
        esp.vzip.16 q2, q0
        esp.vst.128.ip q2, a0, 16
        esp.vst.128.ip q0, a0, 16
    .endr
    addi a0, a0, -64
    esp.ld.qacc.l.l.128.ip a0, 16
    esp.ld.qacc.l.h.128.ip a0, 16
    esp.ld.qacc.h.l.128.ip a0, 16
    esp.ld.qacc.h.h.128.ip a0, -48
    mv a1, a5
    li a5, 0
    mv a2, a6
    mv a4, a7
    j .Lvalues_pass
.Lvalues_done:
    ret
// Consecutive 16-byte rows can feed the next load through the MAC.
.Lvalues_contiguous:
    addi a4, a4, -1
    srli a4, a4, 3
    nomi_s16_prefix
    bnez t3, .Lvalues_four
    nomi_s16_taps
    esp.vsmulas.s16.qacc q1, q0, 6
    esp.vsmulas.s16.qacc q2, q0, 7
    j .Lvalues_store
.Lvalues_four:
    esp.vsmulas.s16.qacc.ld.incp q1, a2, q1, q0, 0
    esp.vsmulas.s16.qacc.ld.incp q2, a2, q2, q0, 1
    esp.vsmulas.s16.qacc q1, q0, 2
    esp.vsmulas.s16.qacc q2, q0, 3
    j .Lvalues_store
    .size nomi_weighted_sum_s16, .-nomi_weighted_sum_s16

    .section .text.nomi_mac16, "ax", @progbits
    .p2align 2
    .global nomi_mac16
    .type nomi_mac16, @function
// a0 = aligned 16x32-bit running sums, a1 = input, a2 = weights, a3 = tile count.
.macro nomi_mac12
    .irp lane,2,4,6,8,10,12
        esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, \lane
        esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, (\lane+1)
    .endr
.endm
.macro nomi_mac14
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, 1
    nomi_mac12
.endm
.macro nomi_next_tile input
    nomi_mac14
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 14
    esp.vsmulas.s8.qacc.ld.incp q0, \input, q2, q0, 15
1:  esp.vld.128.ip q2, a2, 16
.endm
.macro nomi_dense_row count, input=a1
    esp.vld.128.ip q0, \input, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    addi \count, \count, -1
    beqz \count, 2f
    esp.lp.setup 0, \count, 1f
    nomi_next_tile \input
2:  nomi_mac14
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
.endm
nomi_mac16:
    mv a4, a0
    esp.ld.qacc.l.l.128.ip a4, 16
    esp.ld.qacc.l.h.128.ip a4, 16
    esp.ld.qacc.h.l.128.ip a4, 16
    esp.ld.qacc.h.h.128.ip a4, 16
    nomi_dense_row a3
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, 16
    ret
    .size nomi_mac16, .-nomi_mac16

    .section .text.nomi_requant16, "ax", @progbits
    .p2align 2
    .global nomi_requant16
    .type nomi_requant16, @function
// Round 16 signed lanes with individual right shifts and restore the caller's PIE mode.
nomi_requant16:
    esp.movx.r.cfg a3
    andi a4, a3, -241
    ori a4, a4, 96
    esp.movx.w.cfg a4
    esp.ld.qacc.l.l.128.ip a0, 16
    esp.ld.qacc.l.h.128.ip a0, 16
    esp.ld.qacc.h.l.128.ip a0, 16
    esp.ld.qacc.h.h.128.ip a0, 16
    esp.vld.128.ip q1, a1, 16
    esp.srcmb.s8.q.qacc q0, q1, 1
    esp.vst.128.ip q0, a2, 16
    esp.movx.w.cfg a3
    ret
    .size nomi_requant16, .-nomi_requant16

// Each byte of q0 indexes one aligned four-byte record. The record holds
// one byte from each of four independent tables. Unzip the selected column
// while retaining q3 (per-channel shifts) and q6/q7 (cached weights).
.macro nomi_gather_bank
    esp.vext.u8 q4, q5, q0
    // Finish reading q4 offsets before reusing q4 as a gather destination.
    .irp lane,0,1,2,3
        esp.ldxq.32 q0, q4, t4, \lane, \lane
        esp.ldxq.32 q1, q4, t4, \lane, (\lane+4)
    .endr
    .irp lane,0,1,2,3
        esp.ldxq.32 q2, q5, t4, \lane, \lane
        esp.ldxq.32 q4, q5, t4, \lane, (\lane+4)
    .endr
    esp.vunzip.16 q0, q1
    esp.vunzip.16 q2, q4
.endm

    .section .text.nomi_lookup_bytes, "ax", @progbits
    .p2align 2
.Lnomi_lookup_bytes:
    nomi_gather_bank
    andi a4, a5, 2
    bnez a4, .Lupper
    esp.vunzip.8 q0, q2
    beqz a5, .Lselected
    esp.orq q0, q2, q2
    j .Lselected
.Lupper:
    esp.vunzip.8 q1, q4
    andi a4, a5, 1
    bnez a4, .Llast
    esp.orq q0, q1, q1
    j .Lselected
.Llast:
    esp.orq q0, q4, q4
.Lselected:
    jr t0


.macro nomi_fused_lut
    lw t4, 112(a0)
    beqz t4, .Lnobank\@
    lw a5, 116(a0)
    jal t0, .Lnomi_lookup_bytes
    j .Llinear\@
.Lnobank\@:
    lw t4, 116(a0)
    beqz t4, .Llinear\@
    esp.zero.q q1
    esp.vmax.s8 q0, q0, q1
.Llinear\@:
.endm

// The selected column is constant across the whole activation band.
// Load all sixteen indices before writing to a possibly identical output.
.macro nomi_lut_column low, high, selected
    .option push
    .option norvc
    esp.lp.setup 0, a3, 1f
    esp.vld.128.ip q0, a1, 16
    nomi_gather_bank
    esp.vunzip.8 \low, \high
1:  esp.vst.128.ip \selected, a2, 16
    .option pop
    ret
.endm
    .section .text.nomi_lut16, "ax", @progbits
    .p2align 2
    .global nomi_lut16
    .type nomi_lut16, @function
nomi_lut16:
    mv t4, a0
    andi a5, a4, 2
    bnez a5, .Lupper_columns
    bnez a4, .Lcolumn1
    nomi_lut_column q0, q2, q0
.Lcolumn1:
    nomi_lut_column q0, q2, q2
.Lupper_columns:
    andi a5, a4, 1
    bnez a5, .Lcolumn3
    nomi_lut_column q1, q4, q1
.Lcolumn3:
    nomi_lut_column q1, q4, q4
    .size nomi_lut16, .-nomi_lut16

// Restore the cursor when the same bias is used for every output pixel.
.macro nomi_repeat_bias
    esp.ld.qacc.l.l.128.ip a0, 16
    esp.ld.qacc.l.h.128.ip a0, 16
    esp.ld.qacc.h.l.128.ip a0, 16
    esp.ld.qacc.h.h.128.ip a0, -48
.endm

.macro nomi_load_bias
    mv t4, a0
    esp.ld.qacc.l.l.128.ip t4, 16
    esp.ld.qacc.l.h.128.ip t4, 16
    esp.ld.qacc.h.l.128.ip t4, 16
    esp.ld.qacc.h.h.128.ip t4, 16
    esp.vld.128.ip q3, t4, 16
.endm

.macro nomi_finish
    esp.movx.r.cfg t5
    andi t6, t5, -241
    ori t6, t6, 96
    esp.movx.w.cfg t6
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    esp.vst.128.ip q0, a3, 16
    esp.movx.w.cfg t5
.endm

.macro nomi_project name, depthwise, strip=0, partial=0, wide=0
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    .if \strip
        mv t3, a1
        mv t6, a2
        esp.movx.r.cfg t5
        andi t4, t5, -241
        ori t4, t4, 96
        esp.movx.w.cfg t4
    .endif
5:
    nomi_load_bias
    lw a4, 80(a0)
    lw t2, 88(a0)
    lw a6, 92(a0)
    .if \depthwise
        lw t4, 96(a0)
    .endif
3:  mv t0, a1
    mv t1, a2
    lw a5, 84(a0)
    .if \depthwise
        esp.lp.setup 0, a5, 4f
        .if \partial
            esp.vld.l.64.ip q0, a1, 8
            .if \partial == 16
                esp.vld.h.64.ip q0, a1, 8
            .endif
            // Keep the hardware loop body entirely 32-bit.
            .option push
            .option norvc
            add a1, a1, t4
            .option pop
        .else
            esp.vld.128.xp q0, a1, t4
        .endif
        .if \partial == 8
            esp.vld.l.64.ip q1, a2, 8
        .else
            esp.vld.128.ip q1, a2, 16
        .endif
        .if \wide
4:          esp.vmulas.s16.qacc q0, q1
        .else
4:          esp.vmulas.s8.qacc q0, q1
        .endif
    .else
        nomi_dense_row a5
    .endif
    add a1, t0, t2
    add a2, t1, a6
    addi a4, a4, -1
    bnez a4, 3b
    .if \strip
        .if \wide
            esp.srcmb.s16.q.qacc q0, q3, 1
            lw t4, 116(a0)
            beqz t4, 7f
            esp.zero.q q1
            esp.vmax.s16 q0, q0, q1
7:
        .else
            esp.srcmb.s8.q.qacc q0, q3, 1
            nomi_fused_lut
        .endif
        .if \partial
            esp.vst.l.64.ip q0, a3, 8
            .if \partial == 16
                esp.vst.h.64.ip q0, a3, 8
            .endif
        .else
            esp.vst.128.ip q0, a3, 16
        .endif
        lw t4, 108(a0)
        beq a3, t4, 6f
        lw t4, 100(a0)
        add t3, t3, t4
        mv a1, t3
        mv a2, t6
        lw t4, 104(a0)
        add a3, a3, t4
        j 5b
6:      esp.movx.w.cfg t5
    .else
        nomi_finish
    .endif
    ret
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

.macro nomi_depth3_kernel name, partial, wide=0, rows=3
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    nomi_depth3_weights esp, a2, \partial
    mv t0, a4
    lw a6, 0(a5)
    lw a7, 4(a5)
    lw t1, 8(a5)
    lw t2, 88(a0)
    add a4, a1, t2
    add a5, a4, t2
    addi t4, a0, 64
    esp.vld.128.ip q3, t4, 0
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw t4, 96(a0)
    lw t3, 100(a0)
    sub t3, t3, t4
    sub t3, t3, t4
    lw t6, 104(a0)
    .if \partial == 16
        // The low half loads already advanced the input by 8 bytes.
        addi t3, t3, -8
        addi t4, t4, -8
    .endif
    .if \partial
        addi t6, t6, 8
    .else
        addi t6, t6, 16
    .endif
    lw t2, 116(a0)
    beqz t2, 2f
    .option push
    .option norvc
    .irp relu,1,0
        .if !\relu
2:
        .endif
        esp.lp.setup 1, a6, 4f
        esp.lp.setup 0, t0, 1f
        nomi_repeat_bias
        .if \partial
            nomi_depth3_partial esp, \partial, a1, a4, a5, t4, a2, t3
        .elseif \wide
            nomi_depth3_taps esp, a1, a4, a5, t4, a2, t3, s16, \rows
        .else
            nomi_depth3_taps esp, a1, a4, a5, t4, a2, t3
        .endif
        .if \wide
            esp.srcmb.s16.q.qacc q0, q3, 1
        .else
            esp.srcmb.s8.q.qacc q0, q3, 1
        .endif
        .if \relu
            esp.zero.q q1
            .if \wide
                esp.vmax.s16 q0, q0, q1
            .else
                esp.vmax.s8 q0, q0, q1
            .endif
        .endif
        nomi_depth3_store esp, \partial, a3, t6
        add a1, a1, a7
        add a4, a4, a7
        add a5, a5, a7
4:      add a3, a3, t1
        .if \relu
            j 3f
        .endif
    .endr
    .option pop
3:  esp.movx.w.cfg t5
    ret
    .size \name, .-\name
.endm
// One pass over all clipped runs in a 16-channel block. The corners
// always contain one output. Side runs advance vertically, the other
// two runs horizontally. Reuse the rounding mode, shifts and clamp.
.macro nomi_edge_run rows, cols
    nomi_edge_weights esp, a2, \rows, \cols
    .if \rows * \cols == 6
        lw t6, 8(a6)
        esp.lp.setup 0, t6, 1f
    .endif
    nomi_repeat_bias
    nomi_edge_taps esp, a1, a2, a4, a5, t3, \rows, \cols
    esp.srcmb.s8.q.qacc q0, q3, 1
    esp.vmax.s8 q0, q0, q6
1:  esp.vst.128.xp q0, a3, t4
.endm

    .section .text.nomi_depth3_edges16, "ax", @progbits
    .p2align 2
    .global nomi_depth3_edges16
    .type nomi_depth3_edges16, @function
nomi_depth3_edges16:
    mv t0, a1
    mv t1, a2
    mv t2, a3
    mv a6, a4
    mv a7, a5
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw a4, 96(a0)
    addi t4, a0, 64
    esp.vld.128.ip q3, t4, 0
    esp.zero.q q6
    lw t4, 116(a0)
    bnez t4, .Ledge_next
    li t4, 0x80808080
    .irp lane,0,1,2,3
        esp.movi.32.q q6, t4, \lane
    .endr
    .option push
    .option norvc
.Ledge_next:
    lw a1, 0(a6)
    lw a3, 4(a6)
    lbu a2, 24(a6)
    lw a5, 12(a6)
    lw t3, 16(a6)
    add a1, a1, t0
    add a3, a3, t2
    add a2, a2, t1
    lbu t6, 26(a6)
    li t4, 3
    beq t6, t4, .Ledge_horizontal
    lbu t6, 25(a6)
    beq t6, t4, .Ledge_vertical
    lw t4, 20(a6)
    nomi_edge_run 2, 2
    j .Ledge_done
.Ledge_horizontal:
    lw t4, 20(a6)
    nomi_edge_run 2, 3
    j .Ledge_done
.Ledge_vertical:
    lw t4, 20(a6)
    nomi_edge_run 3, 2
.Ledge_done:
    addi a6, a6, 28
    bne a6, a7, .Ledge_next
    .option pop
    esp.movx.w.cfg t5
    ret
    .size nomi_depth3_edges16, .-nomi_depth3_edges16

nomi_depth3_kernel nomi_depth3_strip16, 0
nomi_depth3_kernel nomi_depth3_partial16, 16
nomi_depth3_kernel nomi_depth3_partial8, 8
nomi_depth3_kernel nomi_depth3_s16, 0, 1, 3
nomi_depth3_kernel nomi_depth2_s16, 0, 1, 2

// Enter with lanes 0 and 1 accumulated and weights for lanes 2 and 3
// in q1/q2. Leave the final two MACs to the caller at the row boundary.
.macro nomi_tile_advance
    nomi_mac12
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 14
    esp.vsmulas.s8.qacc.ld.incp q0, a1, q2, q0, 15
    esp.vld.128.ip q2, a2, 16
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 0
1:  esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, 1
.endm
.macro nomi_strip_tiles count, positive=0
    .if !\positive
        beqz \count, .Lstrip_last_tile\@
    .endif
    esp.lp.setup 0, \count, 1f
    nomi_tile_advance
.Lstrip_last_tile\@:
    nomi_mac12
.endm
.macro nomi_strip_first
    esp.vld.128.ip q0, a1, 16
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q6, q0, 0
    esp.vsmulas.s8.qacc.ld.incp q2, a2, q7, q0, 1
.endm

#include "strip_rows.inc"

.macro nomi_spatial_pixels start, full
\start:
    mv t4, a0
    esp.ld.qacc.l.l.128.ip t4, 16
    esp.ld.qacc.l.h.128.ip t4, 16
    esp.ld.qacc.h.l.128.ip t4, 16
    esp.ld.qacc.h.h.128.ip t4, 0
    .if !\full
        lw a4, 80(a0)
    .endif
    nomi_strip_rows esp, a7, a4, a1, a2, t2, a6, \full
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    esp.vst.128.ip q0, a3, 16
    beq a3, t1, .Lstrip_done
    add a1, a1, t3
    mv a2, t6
    lw t4, 104(a0)
    add a3, a3, t4
    j \start
.endm

// Carry two filter vectors across every output pixel of this strip. At a
// row boundary the last two MACs fetch the next row's first two vectors.
// The terminal row has no successor and performs plain MACs instead.
    .section .text.nomi_strip16, "ax", @progbits
    .p2align 2
    .global nomi_strip16
    .type nomi_strip16, @function
nomi_strip16:
    lw t3, 100(a0)
    lw t1, 108(a0)
    esp.vld.128.ip q6, a2, 16
    esp.vld.128.ip q7, a2, 16
    mv t6, a2
    lw t2, 88(a0)
    lw a6, 92(a0)
    lw a7, 84(a0)
    addi a7, a7, -1
    addi t4, a0, 64
    esp.vld.128.ip q3, t4, 0
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    bnez a6, .Lstrip_generic
    lw t4, 80(a0)
    li a5, 3
    beq t4, a5, .Lstrip_three
    nomi_spatial_pixels .Lstrip_generic, 0
    nomi_spatial_pixels .Lstrip_three, 1
.Lstrip_done:
    esp.movx.w.cfg t5
    ret
    .size nomi_strip16, .-nomi_strip16


    .section .text.nomi_prefix16, "ax", @progbits
    .p2align 2
    .global nomi_prefix16
    .type nomi_prefix16, @function
nomi_prefix16:
    nomi_load_bias
    lw a5, 84(a0)
    nomi_dense_row a5
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, 0
    ret
    .size nomi_prefix16, .-nomi_prefix16

    .section .text.nomi_join16, "ax", @progbits
    .p2align 2
    .global nomi_join16
    .type nomi_join16, @function
.macro nomi_run_segment input, extra
    beqz \extra, 2f
    esp.lp.setup 0, \extra, 1f
    nomi_next_tile \input
2:
.endm
nomi_join16:
    // The descriptor always contains four initialized entries. Null cursors
    // mark unused segments. Only the active entries have at least one tile.
    addi sp, sp, -16
    sw s0, 0(sp)
    sw s1, 4(sp)
    sw s2, 8(sp)
    sw s3, 12(sp)
    mv t1, a1
    mv t6, a2
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw a1, 0(t1)
    lw t3, 8(t1)
    lw a6, 16(t1)
    lw a7, 24(t1)
    lw t2, 4(t1)
    lw s0, 12(t1)
    lw s1, 20(t1)
    lw s2, 28(t1)
    addi t2, t2, -1
    addi s0, s0, -1
    addi s1, s1, -1
    addi s2, s2, -1
    lw s3, 108(a0)
    addi t4, a0, 64
    esp.vld.128.ip q3, t4, 0
.Ljoin_pixel:
    nomi_repeat_bias
    mv a2, t6
    esp.vld.128.ip q0, a1, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    // Keep the weights streaming across segment boundaries. The last
    // tap of each segment fetches the first vector of the next one.
    nomi_run_segment a1, t2
    nomi_next_tile t3
    nomi_run_segment t3, s0
    beqz a6, .Ljoin_finish
    mv a5, a6
    nomi_next_tile a5
    nomi_run_segment a5, s1
    mv a6, a5
    beqz a7, .Ljoin_finish
    mv a5, a7
    nomi_next_tile a5
    nomi_run_segment a5, s2
    mv a7, a5
.Ljoin_finish:
    nomi_mac14
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    esp.vst.128.ip q0, a3, 16
    beq a3, s3, .Ljoin_end
    lw t4, 104(a0)
    add a3, a3, t4
    j .Ljoin_pixel
.Ljoin_end:
    sw a1, 0(t1)
    sw t3, 8(t1)
    sw a6, 16(t1)
    sw a7, 24(t1)
    esp.movx.w.cfg t5
    lw s0, 0(sp)
    lw s1, 4(sp)
    lw s2, 8(sp)
    lw s3, 12(sp)
    addi sp, sp, 16
    ret
    .size nomi_join16, .-nomi_join16

.macro nomi_binary name, instruction, shifted=0
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.lp.setup 0, a3, 1f
    esp.vld.128.ip q0, a0, 16
    .if \shifted
        // Both aligned reads are wholly inside the current operand.
        esp.ld.128.usar.ip q3, a1, 16
        esp.ld.128.usar.ip q4, a1, 0
        esp.src.q q1, q3, q4
    .else
        esp.vld.128.ip q1, a1, 16
    .endif
    \instruction q2, q0, q1
1:  esp.vst.128.ip q2, a2, 16
2:  ret
    .size \name, .-\name
.endm
nomi_binary nomi_add_i8, esp.vadd.s8
nomi_binary nomi_add_i16, esp.vadd.s16
nomi_binary nomi_sub_i16, esp.vsub.s16
nomi_binary nomi_add_i8_shifted, esp.vadd.s8, 1
nomi_binary nomi_add_i16_shifted, esp.vadd.s16, 1
nomi_binary nomi_sub_i16_shifted, esp.vsub.s16, 1
nomi_binary nomi_max_i8, esp.vmax.s8

#include "max_pool.inc"
nomi_pool esp, nomi_pool2_16, 2, 16, a0, a1, a2, a3, a4, a5, t3, a7, t4
nomi_pool esp, nomi_pool2_8,  2,  8, a0, a1, a2, a3, a4, a5, t3, a7, t4
nomi_pool esp, nomi_pool3_16, 3, 16, a0, a1, a2, a3, a4, a5, t3, a7, t4
nomi_pool esp, nomi_pool3_8,  3,  8, a0, a1, a2, a3, a4, a5, t3, a7, t4

    .section .text.nomi_softmax_peak, "ax", @progbits
    .p2align 2
    .global nomi_softmax_peak
    .type nomi_softmax_peak, @function
nomi_softmax_peak:
    esp.vld.128.ip q0, a0, 16
    addi a1, a1, -1
    esp.lp.setup 0, a1, 1f
    esp.vld.128.ip q1, a0, 16
1:  esp.vmax.s8 q0, q0, q1
    .rept 4
        esp.vunzip.8 q0, q1
        esp.vmax.s8 q0, q0, q1
    .endr
    esp.movi.32.a q0, a0, 0
    sext.b a0, a0
    ret
    .size nomi_softmax_peak, .-nomi_softmax_peak

// Bias the table address by the signed peak. Subtracting each signed
// input selects one of the 256 floats. Preserve the order of additions.
    .section .text.nomi_softmax_sum, "ax", @progbits
    .p2align 2
    .global nomi_softmax_sum
    .type nomi_softmax_sum, @function
nomi_softmax_sum:
    slli a3, a3, 2
    add a1, a1, a3
    fmv.w.x ft0, zero
    esp.lp.setup 0, a2, 1f
    lb t0, 0(a0)
    slli t0, t0, 2
    sub t0, a1, t0
    flw ft1, 0(t0)
    addi a0, a0, 1
1:  fadd.s ft0, ft0, ft1
    fmv.x.w a0, ft0
    ret
    .size nomi_softmax_sum, .-nomi_softmax_sum

    .section .text.nomi_softmax_write, "ax", @progbits
    .p2align 2
    .global nomi_softmax_write
    .type nomi_softmax_write, @function
nomi_softmax_write:
    slli a4, a4, 2
    add a1, a1, a4
    flw ft0, 0(a5)
    flw ft1, 4(a5)
    flw ft2, 8(a5)
    esp.lp.setup 0, a3, 1f
    lb t0, 0(a0)
    slli t0, t0, 2
    sub t0, a1, t0
    flw ft3, 0(t0)
    addi a0, a0, 1
    fmul.s ft3, ft3, ft0
    fmul.s ft3, ft3, ft1
    fmin.s ft3, ft3, ft2
    fcvt.w.s t0, ft3, rne
    sb t0, 0(a2)
1:  addi a2, a2, 1
    ret
    .size nomi_softmax_write, .-nomi_softmax_write

// Use the same nearest-even mode as the dense projections and restore
// the previous vector configuration before returning to the caller.
.macro nomi_rne_begin name
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
.endm
.macro nomi_rne_end name
    esp.movx.w.cfg t5
    ret
    .size \name, .-\name
.endm

#include "average.inc"
.macro nomi_repeat_word reg, value
    li t4, \value
    .irp lane,0,1,2,3
        esp.movi.32.q \reg, t4, \lane
    .endr
.endm

// A third rounded to either signed output width can be computed exactly
// after saturation. 341/1024 and 87381/262144 are low by 1/(3*2^shift).
// For |sum| <= 3 * 2^(bits-1) the error is <= 1/8, below the 1/6
// gap to a half. Split each multiplier into three signed vector products.
.macro nomi_third_row row, dtype
    esp.vld.128.xp q0, \row, a3
    esp.vmulas.\dtype\().qacc q0, q2
    esp.vmulas.\dtype\().qacc q0, q2
    esp.vmulas.\dtype\().qacc.ld.xp q1, \row, t3, q0, q4
    esp.vmulas.\dtype\().qacc q1, q2
    esp.vmulas.\dtype\().qacc q1, q2
    esp.vmulas.\dtype\().qacc q1, q4
.endm

.macro nomi_average name, rows, dtype
nomi_rne_begin \name
    add a5, a0, a2
    srli a7, a3, 4
    li t3, 16
    sub t3, t3, a3
    .if \rows == 2
        nomi_repeat_word q2, 0x01010101
        nomi_repeat_word q3, 0x02020202
    .else
        add a2, a5, a2
        .ifc \dtype,s16
            nomi_repeat_word q2, 0x71c771c7
            esp.orq q4, q2, q2
            nomi_repeat_word q3, 0x00120012
        .else
            nomi_repeat_word q2, 0x72727272
            nomi_repeat_word q4, 0x71717171
            nomi_repeat_word q3, 0x0a0a0a0a
        .endif
    .endif
1:  esp.lp.setup 0, a7, 2f
    esp.zero.qacc
    .if \rows == 2
        nomi_four_taps esp, a0, a5, a3, t3
    .else
        nomi_third_row a0, \dtype
        nomi_third_row a5, \dtype
        nomi_third_row a2, \dtype
    .endif
    esp.srcmb.\dtype\().q.qacc q0, q3, 1
2:  esp.vst.128.ip q0, a1, 16
    add a0, a0, a3
    add a5, a5, a3
    .if \rows == 3
        add a2, a2, a3
    .endif
    addi a4, a4, -1
    bnez a4, 1b
nomi_rne_end \name
.endm
nomi_average nomi_quarters, 2, s8
nomi_average nomi_thirds, 3, s8
nomi_average nomi_thirds16, 3, s16

// One query stays resident across a key tile. a0=query, a1=keys,
// a2=one result per key, a3=number of keys (including short tiles).
// With scaled=1 a4 and a5 hold the FP32 scale and previous peak bits.
// Keep the half-even shift before the FP32 conversion and the multiply.
.macro nomi_key_tile name, width, wide, scaled=0
nomi_rne_begin \name
    .if \scaled
        fmv.w.x ft4, a4
        fmv.w.x ft5, a5
    .endif
    .if \width == 24 && !\wide
        esp.zero.q q1
        esp.vld.l.64.ip q0, a0, 8
        esp.vld.h.64.ip q0, a0, 8
        esp.vld.l.64.ip q1, a0, 8
    .else
        esp.vld.128.ip q0, a0, 16
        esp.vld.128.ip q1, a0, 16
        esp.vld.128.ip q2, a0, 16
        .if \wide
            li a4, 5
        .else
            esp.vld.128.ip q3, a0, 16
        .endif
    .endif
    esp.lp.setup 0, a3, 1f
    esp.zero.xacc
    .if \width == 24 && !\wide
        esp.vld.l.64.ip q4, a1, 8
        esp.vld.h.64.ip q4, a1, 8
        esp.vmulas.s8.xacc q0, q4
        esp.vld.l.64.ip q4, a1, 8
        esp.vmulas.s8.xacc q1, q4
    .elseif \wide
        esp.vld.128.ip q4, a1, 16
        esp.vmulas.s16.xacc.ld.ip q5, a1, 16, q0, q4
        esp.vmulas.s16.xacc.ld.ip q4, a1, 16, q1, q5
        esp.vmulas.s16.xacc q2, q4
    .else
        esp.vld.128.ip q4, a1, 16
        esp.vmulas.s8.xacc.ld.ip q5, a1, 16, q0, q4
        esp.vmulas.s8.xacc.ld.ip q4, a1, 16, q1, q5
        esp.vmulas.s8.xacc.ld.ip q5, a1, 16, q2, q4
        esp.vmulas.s8.xacc q3, q5
    .endif
    .if \wide
        // The 24-term dot is always representable after division by 32.
        esp.srs.s.xacc a5, a4
    .else
        esp.movx.r.xacc.l a5
    .endif
    // The loop end must be a whole number of words from lp.setup.
    .option push
    .option norvc
    .if \scaled
        fcvt.s.w ft0, a5, rne
        fmul.s ft0, ft0, ft4, rne
        fmax.s ft5, ft5, ft0
        fsw ft0, 0(a2)
    .else
        sw a5, 0(a2)
    .endif
1:  addi a2, a2, 4
    .option pop
    .if \scaled
        fmv.x.w a0, ft5
    .endif
nomi_rne_end \name
.endm
nomi_key_tile nomi_scores_24_s16, 24, 1, 1
nomi_key_tile nomi_dots_64, 64, 0
nomi_key_tile nomi_dots_24, 24, 0
nomi_key_tile nomi_dots_24_s16, 24, 1

// Unroll the visible columns. The nested loops cover the filter height
// and the output pixels without resetting the row cursors between taps.
nomi_rne_begin nomi_depth_rows16
    addi t4, a0, 64
    esp.vld.128.ip q3, t4, 0
    lw t4, 116(a0)
    esp.zero.q q4
    bnez t4, 1f
    li t4, 0x80808080
    .irp lane,0,1,2,3
        esp.movi.32.q q4, t4, \lane
    .endr
1:  lw t2, 80(a0)
    lw t4, 88(a0)
    lw a5, 92(a0)
    lw t3, 96(a0)
    lw t1, 100(a0)
    lw t6, 104(a0)
    addi t6, t6, 16
    lw t0, 84(a0)
    mv a6, a2
    .option push
    .option norvc
    .irp cols,2,3,4,5,6,7
        .if \cols != 7
            li a7, \cols
            bne t0, a7, 3f
        .endif
        esp.lp.setup 1, a4, 2f
        nomi_repeat_bias
        mv a2, a6
        esp.lp.setup 0, t2, 9f
        nomi_depth_row esp, \cols, a1, a2, t3, t4, a5
        esp.srcmb.s8.q.qacc q0, q3, 1
        esp.vmax.s8 q0, q0, q4
        add a1, a1, t1
2:      esp.vst.128.xp q0, a3, t6
        j 4f
3:
    .endr
    .option pop
4:
nomi_rne_end nomi_depth_rows16

// A group with a zero unsigned maximum cannot affect any of the sums.
// Move by a whole 16x16 block even when the products are skipped.
.macro nomi_value_group factors, active
    beqz \active, .Lempty\@
    mv a0, a1
    esp.vld.128.ip q4, a0, 16
    esp.vld.128.ip q5, a0, 16
    .irp lane,0,2,4,6,8,10,12
        esp.vsmulas.s8.qacc.ld.incp q4, a0, q4, \factors, \lane
        esp.vsmulas.s8.qacc.ld.incp q5, a0, q5, \factors, (\lane+1)
    .endr
    esp.vsmulas.s8.qacc q4, \factors, 14
    esp.vsmulas.s8.qacc q5, \factors, 15
.Lempty\@:
    addi a1, a1, 256
.endm

// 64 signed factors and four 64x16 matrices, one per output vector.
// Reuse the same registers for query/key dots and the weighted values.
// a3 skips any remaining rows between complete matrices. Neither load
// stream reads beyond the final tap of the fourth matrix.
    .section .text.nomi_attention_project64, "ax", @progbits
    .p2align 2
    .global nomi_attention_project64
    .type nomi_attention_project64, @function
nomi_attention_project64:
    esp.vld.128.ip q0, a0, 16
    esp.vld.128.ip q1, a0, 16
    esp.vld.128.ip q2, a0, 16
    esp.vld.128.ip q3, a0, 16
    li a5, 4
    // The query path starts at zero. The value path loads the running
    // sums. Branch once per projection, outside the four vector groups.
    beqz a4, 2f
    esp.max.u8.a q0, t4
    esp.max.u8.a q1, t5
    esp.max.u8.a q2, t6
    esp.max.u8.a q3, t3
    beqz t4, .Lpartial_values
    beqz t5, .Lpartial_values
    beqz t6, .Lpartial_values
    beqz t3, .Lpartial_values
    .option push
    .option norvc
    .irp accumulate,1,0
        .if !\accumulate
2:
        .endif
        esp.lp.setup 0, a5, 1f
        .if \accumulate
            esp.ld.qacc.l.l.128.ip a2, 16
            esp.ld.qacc.l.h.128.ip a2, 16
            esp.ld.qacc.h.l.128.ip a2, 16
            esp.ld.qacc.h.h.128.ip a2, -48
        .else
            esp.zero.qacc
        .endif
        esp.vld.128.ip q4, a1, 16
        esp.vld.128.ip q5, a1, 16
        .irp factors,q0,q1,q2,q3
            .irp lane,0,2,4,6,8,10,12
                esp.vsmulas.s8.qacc.ld.incp q4, a1, q4, \factors, \lane
                esp.vsmulas.s8.qacc.ld.incp q5, a1, q5, \factors, (\lane+1)
            .endr
            .ifnc \factors,q3
                esp.vsmulas.s8.qacc.ld.incp q4, a1, q4, \factors, 14
                esp.vsmulas.s8.qacc.ld.incp q5, a1, q5, \factors, 15
            .endif
        .endr
        esp.vsmulas.s8.qacc q4, q3, 14
        esp.vsmulas.s8.qacc q5, q3, 15
        esp.st.qacc.l.l.128.ip a2, 16
        esp.st.qacc.l.h.128.ip a2, 16
        esp.st.qacc.h.l.128.ip a2, 16
        esp.st.qacc.h.h.128.ip a2, 16
1:      add a1, a1, a3
        ret
    .endr
    .option pop
.Lpartial_values:
    esp.ld.qacc.l.l.128.ip a2, 16
    esp.ld.qacc.l.h.128.ip a2, 16
    esp.ld.qacc.h.l.128.ip a2, 16
    esp.ld.qacc.h.h.128.ip a2, -48
    nomi_value_group q0, t4
    nomi_value_group q1, t5
    nomi_value_group q2, t6
    nomi_value_group q3, t3
    esp.st.qacc.l.l.128.ip a2, 16
    esp.st.qacc.l.h.128.ip a2, 16
    esp.st.qacc.h.l.128.ip a2, 16
    esp.st.qacc.h.h.128.ip a2, 16
    add a1, a1, a3
    addi a5, a5, -1
    bnez a5, .Lpartial_values
    ret
    .size nomi_attention_project64, .-nomi_attention_project64

// Accumulate a final single key's value across four 16-channel strips.
    .section .text.nomi_attention_add_one, "ax", @progbits
    .p2align 2
    .global nomi_attention_add_one
    .type nomi_attention_add_one, @function
nomi_attention_add_one:
    esp.movi.32.q q0, a0, 0
    li a4, 4
    .option push
    .option norvc
    esp.lp.setup 0, a4, 1f
    mv t4, a2
    esp.vld.128.xp q1, a1, a3
    esp.ld.qacc.l.l.128.ip t4, 16
    esp.ld.qacc.l.h.128.ip t4, 16
    esp.ld.qacc.h.l.128.ip t4, 16
    esp.ld.qacc.h.h.128.ip t4, 0
    esp.vsmulas.s8.qacc q1, q0, 0
    esp.st.qacc.l.l.128.ip a2, 16
    esp.st.qacc.l.h.128.ip a2, 16
    esp.st.qacc.h.l.128.ip a2, 16
1:  esp.st.qacc.h.h.128.ip a2, 16
    .option pop
    ret
    .size nomi_attention_add_one, .-nomi_attention_add_one

// A one-channel 2x2 head uses four resident signed-byte weight vectors.
// Each window has exactly 64 products and one signed 32-bit bias.
nomi_rne_begin nomi_single_2x2
    lw a4, 0(a0)
    srai a5, a4, 31
    lbu t4, 64(a0)
    lw a7, 80(a0)
    lw t0, 88(a0)
    lw t1, 100(a0)
    lw t2, 104(a0)
    lw t3, 116(a0)
    snez t3, t3
    addi t3, t3, -1
    slli t3, t3, 7
    li a6, 127
    esp.vld.128.ip q0, a2, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    esp.vld.128.ip q3, a2, 0
1:  esp.movx.w.xacc.l a4
    esp.movx.w.xacc.h a5
    mv a0, a1
    add a2, a1, t0
    esp.vld.128.ip q4, a0, 16
    esp.vmulas.s8.xacc.ld.ip q5, a0, 0, q0, q4
    esp.vmulas.s8.xacc.ld.ip q4, a2, 16, q1, q5
    esp.vmulas.s8.xacc.ld.ip q5, a2, 0, q2, q4
    esp.vmulas.s8.xacc q3, q5
    esp.srs.s.xacc t6, t4
    bge t6, t3, 2f
    mv t6, t3
2:  ble t6, a6, 3f
    mv t6, a6
3:  sb t6, 0(a3)
    add a1, a1, t1
    add a3, a3, t2
    addi a7, a7, -1
    bnez a7, 1b
nomi_rne_end nomi_single_2x2

// INT8 values with a 24-byte row pitch. Consume the first sixteen
// channels, then just the eight low lanes for the final partial vector.
    .section .text.nomi_weighted_sum_24, "ax", @progbits
    .p2align 2
    .global nomi_weighted_sum_24
    .type nomi_weighted_sum_24, @function
nomi_weighted_sum_24:
    .irp full,1,0
        mv a4, a0
        mv a5, a1
        mv t4, a2
        esp.ld.qacc.l.l.128.ip a4, 16
        esp.ld.qacc.l.h.128.ip a4, 16
        .if \full
            esp.ld.qacc.h.l.128.ip a4, 16
            esp.ld.qacc.h.h.128.ip a4, 0
        .endif
        esp.lp.setup 0, a3, 2f
        esp.vld.128.ip q0, a5, 16
        .irp lane,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
            .if \full
                esp.vld.l.64.ip q1, t4, 8
                esp.vld.h.64.ip q1, t4, 16
            .else
                esp.vld.l.64.ip q1, t4, 24
            .endif
            .if \lane == 15
2:
            .endif
            esp.vsmulas.s8.qacc q1, q0, \lane
        .endr
        esp.st.qacc.l.l.128.ip a0, 16
        esp.st.qacc.l.h.128.ip a0, 16
        .if \full
            esp.st.qacc.h.l.128.ip a0, 16
            esp.st.qacc.h.h.128.ip a0, 16
            addi a2, a2, 16
        .endif
    .endr
    ret
    .size nomi_weighted_sum_24, .-nomi_weighted_sum_24

#include "projection16.inc"

// All pixels in a block use the same shifts and activation. A floor
// of -32768 leaves the signed linear result unchanged.
.macro nomi_proj16_params words=0, layer=0
    .if \layer
        // a0 = bias records, a1 = input, a2 = weights, a3 = output,
        // a4 = shift bytes, a5 = positions, tiles, pitch, groups, ReLU.
        mv a6, a4
        lw t2, 0(a5)
        lw a4, 4(a5)
        lw a7, 12(a5)
        lw t4, 16(a5)
        lw a5, 8(a5)
        mv t1, a1
        li t0, 0
    .else
        lw t2, 80(a0)
        lw a4, 84(a0)
        lw t0, 100(a0)
        lw a5, 104(a0)
        addi t4, a0, 64
        esp.vld.128.ip q3, t4, 0
        lw t4, 116(a0)
    .endif
    esp.zero.q q4
    bnez t4, .Lproj16_ready\@
    li t4, 0x80008000
    .irp lane,0,1,2,3
        esp.movi.32.q q4, t4, \lane
    .endr
.Lproj16_ready\@:
    .if \words
        // The low four halfwords are consecutive word indices.
        li t4, 0x00010000
        esp.movi.32.q q7, t4, 0
        li t4, 0x00030002
        esp.movi.32.q q7, t4, 1
    .endif
.endm

// Some class counts give the output a word pitch. Store four exact
// words there and keep the aligned vector loop branch-free.
.macro nomi_proj16_store words
    esp.srcmb.s16.q.qacc q0, q3, 1
    esp.vmax.s16 q0, q0, q4
    add a1, a1, t0
    .if \words
        .irp i,0,1,2,3
            esp.stxq.32 q0, q7, a3, \i, \i
        .endr
4:      add a3, a3, a5
    .else
4:      esp.vst.128.xp q0, a3, a5
    .endif
.endm

.macro nomi_packed_s16 name, words, layer=0
nomi_rne_begin \name
    nomi_proj16_params \words, \layer
    .if !\layer
        slli t4, a4, 4
        sub t0, t0, t4
    .endif
    addi a4, a4, -1
    .if \layer
        mv t4, a6
.Lgroup_s16\@:
        mv a1, t1
        mv t3, a3
        esp.vld.l.64.ip q3, t4, 8
        esp.zero.q q1
        esp.vzip.8 q3, q1
    .endif
    esp.vld.128.ip q5, a2, 16
    esp.vld.128.ip q6, a2, 16
    mv t6, a2
    beqz a4, 3f
    .option push
    .option norvc
    .irp many,1,0
        .if !\many
3:
        .endif
        esp.lp.setup 1, t2, 4f
        nomi_repeat_bias
        mv a2, t6
        nomi_proj16_first esp, a1, a2
        .if \many
            esp.lp.setup 0, a4, 2f
            nomi_proj16_next esp, a1, a2
        .endif
        nomi_proj16_last esp, a2
        nomi_proj16_store \words
        .if \many
            j 5f
        .endif
    .endr
    .option pop
5:
    .if \layer
        // The last dot consumed exactly one weight record. Advance
        // only the bias cursor and the first column of the next group.
        addi a0, a0, 64
        addi a3, t3, 16
        addi a7, a7, -1
        bnez a7, .Lgroup_s16\@
    .endif
nomi_rne_end \name
.endm

// INT16 samples times INT8 coefficients. Expand two sets of eight
// coefficients per load. No expanded copy is needed in flash or RAM.
.macro nomi_w8_taps
    .irp lane,0,2,4
        esp.vldext.s8.ip q1, q2, a2, 16
        esp.vsmulas.s16.qacc q1, q0, \lane
        esp.vsmulas.s16.qacc q2, q0, (\lane+1)
    .endr
    esp.vldext.s8.ip q1, q2, a2, 16
    esp.vsmulas.s16.qacc q1, q0, 6
.endm

.macro nomi_packed_s16_w8 name, words
nomi_rne_begin \name
    nomi_proj16_params \words
    slli t4, a4, 3
    sub t0, t0, t4
    mv t6, a2
    .option push
    .option norvc
    // For aligned rows with two or more complete input vectors the
    // final MAC of each group can also fetch the next eight samples.
    or t3, a1, t0
    or t3, t3, t4
    andi t3, t3, 15
    bnez t3, 1f
    li t3, 4
    bltu a4, t3, 1f
    srli a4, a4, 1
    addi a4, a4, -1
    esp.lp.setup 1, t2, 4f
    mv a2, t6
    nomi_repeat_bias
    esp.vld.128.ip q0, a1, 16
    esp.lp.setup 0, a4, 2f
    nomi_w8_taps
2:  esp.vsmulas.s16.qacc.ld.incp q0, a1, q2, q0, 7
    nomi_w8_taps
    esp.vsmulas.s16.qacc q2, q0, 7
    nomi_proj16_store \words
    j 5f
1:
    esp.lp.setup 1, t2, 4f
    mv a2, t6
    nomi_repeat_bias
    esp.lp.setup 0, a4, 2f
    esp.vld.l.64.ip q0, a1, 8
    esp.vldext.s8.ip q1, q2, a2, 16
    esp.vsmulas.s16.qacc q1, q0, 0
    esp.vsmulas.s16.qacc q2, q0, 1
    esp.vldext.s8.ip q1, q2, a2, 16
    esp.vsmulas.s16.qacc q1, q0, 2
2:  esp.vsmulas.s16.qacc q2, q0, 3
    nomi_proj16_store \words
5:
    .option pop
nomi_rne_end \name
.endm

nomi_packed_s16 nomi_project_s16, 0
nomi_packed_s16 nomi_project_s16_words, 1
nomi_packed_s16 nomi_layer_s16, 0, 1
nomi_packed_s16 nomi_layer_s16_words, 1, 1
nomi_packed_s16_w8 nomi_project_s16_w8, 0
nomi_packed_s16_w8 nomi_project_s16_w8_words, 1

// Spatial projections have independent input and weight gaps per row.
nomi_rne_begin nomi_project_rows_s16
    nomi_proj16_params
    addi a4, a4, -1
    lw a6, 88(a0)
    lw a7, 92(a0)
    mv t6, a2
1:  mv t3, a1
    mv a2, t6
    nomi_repeat_bias
    lw t4, 96(a0)
5:  nomi_s16_prefix
    nomi_s16_taps
    esp.vsmulas.s16.qacc q1, q0, 6
    esp.vsmulas.s16.qacc q2, q0, 7
    addi t4, t4, -1
    add a1, a1, a6
    add a2, a2, a7
    bnez t4, 5b
    esp.srcmb.s16.q.qacc q0, q3, 1
    esp.vmax.s16 q0, q0, q4
    esp.vst.128.xp q0, a3, a5
    add a1, t3, t0
    addi t2, t2, -1
    bnez t2, 1b
nomi_rne_end nomi_project_rows_s16

// Convert signed input directly to a centered nearest-even index.
// q7 is the center plus one when the table starts in a high halfword.
// q4 selects the containing word, q0 selects its low or high half.
nomi_rne_begin nomi_lookup_i16
    esp.vld.128.ip q7, a4, 0
    esp.zero.q q1
    esp.vcmp.eq.s16 q5, q1, q1
    esp.vsub.s16 q5, q1, q5
    esp.notq q6, q5
    li a5, 5
    esp.lp.setup 0, a3, 1f
    esp.ldqa.s16.128.ip a1, 16
    esp.srcmb.s16.qacc q0, a5, 1
    esp.vadd.s16 q0, q0, q7
    esp.andq q4, q0, q6
    esp.vsrd.16 q4, q4, q5
    .irp lane,0,1,2,3
        esp.ldxq.32 q1, q4, a0, \lane, \lane
        esp.ldxq.32 q2, q4, a0, \lane, (\lane+4)
    .endr
    esp.vunzip.16 q1, q2
    esp.andq q0, q0, q5
    esp.vcmp.eq.s16 q0, q0, q5
    esp.xorq q2, q1, q2
    esp.andq q2, q2, q0
    esp.xorq q1, q1, q2
1:  esp.vst.128.ip q1, a2, 16
nomi_rne_end nomi_lookup_i16

nomi_rne_begin nomi_mul_i16
    esp.lp.setup 0, a3, 1f
    esp.vld.128.ip q0, a0, 16
    esp.vld.128.ip q1, a1, 16
    esp.zero.qacc
    esp.vmulas.s16.qacc q0, q1
    esp.srcmb.s16.qacc q2, a4, 1
1:  esp.vst.128.ip q2, a2, 16
nomi_rne_end nomi_mul_i16

// Accumulate sixteen channels of quantized squared deviations. The
// high byte of each halfword is the signed sample, the low byte zero.
// QACC holds the second product while the first eight nonnegative
// rounded squares are extended to words and added to their totals.
// a0=totals, a1=input, a2=frame bytes, a3=frames, a4=centers, a5=shift.
nomi_rne_begin nomi_centered_squares
    esp.vld.128.ip q2, a4, 16
    esp.vld.128.ip q3, a4, 0
    esp.zero.q q4
    esp.zero.q q5
    esp.zero.q q6
    esp.zero.q q7
    esp.lp.setup 0, a3, 1f
    esp.zero.q q0
    esp.vld.128.xp q1, a1, a2
    esp.vzip.8 q0, q1
    esp.vsub.s16 q0, q0, q2
    esp.vsub.s16 q1, q1, q3
    esp.zero.qacc
    esp.vmulas.s16.qacc q0, q0
    esp.srcmb.s16.qacc q0, a5, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc q1, q1
    esp.zero.q q1
    esp.vzip.16 q0, q1
    esp.vadd.s32 q4, q4, q0
    esp.vadd.s32 q5, q5, q1
    esp.srcmb.s16.qacc q0, a5, 1
    esp.zero.q q1
    esp.vzip.16 q0, q1
    esp.vadd.s32 q6, q6, q0
1:  esp.vadd.s32 q7, q7, q1
    esp.vst.128.ip q4, a0, 16
    esp.vst.128.ip q5, a0, 16
    esp.vst.128.ip q6, a0, 16
    esp.vst.128.ip q7, a0, 0
nomi_rne_end nomi_centered_squares

// One broadcast factor or four interpolation coefficients in a2.
// Multiply each lane independently. Only the final sum is rounded.
.macro nomi_mix_rows name, count
nomi_rne_begin \name
    esp.movi.32.q q0, a2, 0
    .if \count == 5
        // Q8 uses the last input twice to recover a coefficient above 127.
        li a2, 127
        esp.movi.32.q q0, a2, 1
        lw a4, 0(a3)
        lw a5, 4(a3)
        lw a2, 8(a3)
        lw t4, 12(a3)
        li a3, 8
    .elseif \count == 4
        mv a2, a6
        mv t4, a7
    .endif
    esp.lp.setup 0, a1, 1f
    esp.zero.qacc
    esp.vld.128.ip q1, a4, 16
    .if \count >= 4
        esp.vsmulas.s8.qacc.ld.incp q2, a5, q1, q0, 0
        esp.vsmulas.s8.qacc.ld.incp q3, a2, q2, q0, 1
        esp.vsmulas.s8.qacc.ld.incp q4, t4, q3, q0, 2
        esp.vsmulas.s8.qacc q4, q0, 3
        .if \count == 5
            esp.vsmulas.s8.qacc q4, q0, 4
        .endif
    .else
        esp.vsmulas.s8.qacc q1, q0, 0
    .endif
    esp.srcmb.s8.qacc q1, a3, 1
1:  esp.vst.128.ip q1, a0, 16
nomi_rne_end \name
.endm
nomi_mix_rows nomi_mix_one, 1
nomi_mix_rows nomi_mix_four, 4
nomi_mix_rows nomi_bilinear_q8, 5

    .section .text.nomi_clip_i16, "ax", @progbits
    .p2align 2
    .global nomi_clip_i16
    .type nomi_clip_i16, @function
nomi_clip_i16:
    esp.vld.128.ip q1, a3, 16
    esp.vld.128.ip q2, a3, 0
    esp.lp.setup 0, a2, 1f
    esp.vld.128.ip q0, a0, 16
    esp.vmax.s16 q0, q0, q1
    esp.vmin.s16 q0, q0, q2
1:  esp.vst.128.ip q0, a1, 16
    ret
    .size nomi_clip_i16, .-nomi_clip_i16

// Negate the widened byte, never the sine (which may be -32768).
// Both exact products fit together in the low signed word of each
// 64-bit lane. Keep those even bytes after rounding directly to INT8.
nomi_rne_begin nomi_rotary_row
    mv t4, a5
    mv a5, a6
    esp.zero.q q7
    esp.lp.setup 0, a7, 1f
    esp.vld.l.64.ip q0, a0, 8
    esp.vld.h.64.ip q0, a1, 8
    esp.vext.s8 q1, q2, q0
    esp.vsub.s16 q3, q7, q2
    esp.vld.128.ip q4, a4, 16
    esp.vld.128.ip q5, t4, 16
    esp.zero.qacc
    esp.vmulas.s16.qacc q1, q4
    esp.vmulas.s16.qacc q3, q5
    esp.srcmb.s8.qacc q0, a5, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc q1, q5
    esp.vmulas.s16.qacc q2, q4
    esp.srcmb.s8.qacc q6, a5, 1
    esp.vunzip.8 q0, q6
    esp.vst.l.64.ip q0, a2, 8
1:  esp.vst.h.64.ip q0, a3, 8
nomi_rne_end nomi_rotary_row

nomi_rne_begin nomi_widen_i8
    esp.movi.32.q q2, a3, 0
    li a3, 0
    esp.lp.setup 0, a2, 1f
    esp.vldext.s8.ip q0, q1, a0, 16
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q2, 0
    esp.srcmb.s16.qacc q3, a3, 1
    esp.vst.128.ip q3, a1, 16
    esp.zero.qacc
    esp.vsmulas.s16.qacc q1, q2, 0
    esp.srcmb.s16.qacc q3, a3, 1
1:  esp.vst.128.ip q3, a1, 16
nomi_rne_end nomi_widen_i8

nomi_rne_begin nomi_narrow_i16
    esp.lp.setup 0, a2, 1f
    esp.ldqa.s16.128.ip a0, 16
    esp.srcmb.s8.qacc q0, a3, 1
    esp.ldqa.s16.128.ip a0, 16
    esp.srcmb.s8.qacc q1, a3, 1
    esp.vunzip.8 q0, q1
1:  esp.vst.128.ip q0, a1, 16
nomi_rne_end nomi_narrow_i16

nomi_rne_begin nomi_shift_i16
    esp.lp.setup 0, a2, 1f
    esp.ldqa.s16.128.ip a0, 16
    esp.srcmb.s16.qacc q0, a3, 1
1:  esp.vst.128.ip q0, a1, 16
nomi_rne_end nomi_shift_i16

// A positive power of two through 2^14 fits in a signed halfword.
// Widen in QACC and saturate only on the final store to INT16.
nomi_rne_begin nomi_left_i16
    esp.movi.32.q q2, a3, 0
    li a3, 0
    esp.lp.setup 0, a2, 1f
    esp.vld.128.ip q0, a0, 16
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q2, 0
    esp.srcmb.s16.qacc q1, a3, 1
1:  esp.vst.128.ip q1, a1, 16
nomi_rne_end nomi_left_i16

// Keep positive PReLU lanes separate while QACC rounds the scaled product.
// Specialize Mul and the first three PReLU scales. Larger shifts
// use a counted loop for the saturating doublings.
.macro nomi_scale_rows doubles
.Lscale_row\@:
    mv t4, a2
    .if \doubles > 2
        mv t0, a7
    .else
        esp.lp.setup 0, a7, .Lscale_store\@
    .endif
.Lscale_block\@:
    esp.zero.qacc
    esp.vld.128.ip q0, a1, 16
    esp.vld.128.ip q1, t4, 16
    .if \doubles >= 0
        esp.vmax.s8 q2, q0, q4
        esp.vmin.s8 q0, q0, q4
        .if \doubles > 2
            mv a4, a6
1:          esp.vadd.s8 q2, q2, q2
            addi a4, a4, -1
            bnez a4, 1b
        .else
            .rept \doubles
                esp.vadd.s8 q2, q2, q2
            .endr
        .endif
    .endif
    esp.vmulas.s8.qacc q0, q1
    esp.srcmb.s8.q.qacc q3, q5, 1
    .if \doubles >= 0
        esp.vadd.s8 q3, q3, q2
    .endif
.Lscale_store\@:
    esp.vst.128.ip q3, a3, 16
    .if \doubles > 2
        addi t0, t0, -1
        bnez t0, .Lscale_block\@
    .endif
    addi a5, a5, -1
    bnez a5, .Lscale_row\@
    j .Lscale_end
.endm

nomi_rne_begin nomi_scale_i8
    addi a4, a0, 64
    esp.vld.128.ip q5, a4, 0
    lw a7, 80(a0)
    lw a5, 84(a0)
    lw a6, 88(a0)
    esp.zero.q q4
    bltz a6, .Lscale_mul
    beqz a6, .Lscale_identity
    addi a4, a6, -1
    beqz a4, .Lscale_double
    addi a4, a6, -2
    beqz a4, .Lscale_four
    nomi_scale_rows 3
.Lscale_four:
    nomi_scale_rows 2
.Lscale_mul:
    nomi_scale_rows -1
.Lscale_identity:
    nomi_scale_rows 0
.Lscale_double:
    nomi_scale_rows 1
.Lscale_end:
nomi_rne_end nomi_scale_i8

#include "rgb_rows.inc"

.macro nomi_rgb_strip name, store, bytes=9
nomi_rne_begin \name
    lw t3, 0(a1)
    lw t2, 4(a1)
    addi t2, t2, -16
    lw a3, 12(a1)
    esp.vld.128.ip q6, a2, 16
    esp.vld.128.ip q7, a2, 16
    mv t6, a2
    .if \store == 16
        lw t4, 112(a0)
        beqz t4, .Lrgb_dense\@
    .endif
1:  nomi_load_bias
    mv a4, t3
    mv a2, t6
    mv a5, t2
    nomi_rgb_rows esp, a4, a5, a2, q6, q7, \bytes
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    .if \store == 16
        esp.vst.128.ip q0, a3, 16
    .else
        esp.vst.l.64.ip q0, a3, 8
        .if \store == 2
            esp.vst.h.64.ip q0, a3, 8
        .endif
    .endif
    lw a4, 16(a1)
    beq a3, a4, 2f
    lw a4, 8(a1)
    add t3, t3, a4
    lw a4, 20(a1)
    add a3, a3, a4
    j 1b
2:  .if \store == 16
        esp.movx.w.cfg t5
        ret
.Lrgb_dense\@:
        // The end cursor follows the final sixteen-byte store. Include
        // the final gap to recover the number of complete output pixels.
        lw a6, 8(a1)
        lw a7, 20(a1)
        lw t0, 16(a1)
        sub t0, t0, a3
        add t0, t0, a7
        addi a7, a7, 16
        divu t0, t0, a7
        mv a5, t2
        mv a1, a7
        addi t4, a0, 64
        esp.vld.128.ip q3, t4, 0
        lw t4, 116(a0)
        beqz t4, .Lrgb_linear\@
        .option push
        .option norvc
        .irp relu,1,0
            .if !\relu
.Lrgb_linear\@:
            .endif
            esp.lp.setup 0, t0, 4f
            nomi_repeat_bias
            mv a4, t3
            mv a2, t6
            nomi_rgb_rows esp, a4, a5, a2, q6, q7, \bytes
            esp.srcmb.s8.q.qacc q0, q3, 1
            .if \relu
                esp.zero.q q4
                esp.vmax.s8 q0, q0, q4
            .endif
            add t3, t3, a6
4:          esp.vst.128.xp q0, a3, a1
            .if \relu
                j 5f
            .endif
        .endr
        .option pop
5:
    .endif
    nomi_rne_end \name
.endm
nomi_rgb_strip nomi_rgb_strip16, 16
nomi_rgb_strip nomi_rgb_strip8, 8
nomi_rgb_strip nomi_rgb_strip16_split, 2
nomi_rgb_strip nomi_gray_strip8, 8, 3
nomi_rgb_strip nomi_gray_strip16, 2, 3

#include "odd_row.inc"

// Read each complete window directly, even when consecutive pixels
// have a different alignment. Rows have 16*k + {1,3,5,9} signed inputs.
// No padding between rows in the filter. Only the last block is padded.
nomi_rne_begin nomi_unaligned_strip
    lw t2, 0(a1)
    lw a7, 4(a1)
    lw t3, 8(a1)
    lw a3, 12(a1)
    lw t4, 28(a1)
    srli a6, t4, 4
    andi t1, t4, 15
    mv t6, a2
1:  nomi_load_bias
    lw t0, 24(a1)
    mv a2, t6
    mv a4, t2
2:  mv a5, a4
    nomi_odd_row esp, a5, a2, a6, t1, t4
    add a4, a4, a7
    addi t0, t0, -1
    bnez t0, 2b
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    lw t4, 32(a1)
    li a5, 16
    beq t4, a5, 7f
    // A final partial block can own one or three bytes of an odd pitch.
    esp.movi.32.a q0, a5, 0
    sb a5, 0(a3)
    add a3, a3, t4
    addi t4, t4, -1
    beqz t4, 9f
    srli a5, a5, 8
    sb a5, -2(a3)
    srli a5, a5, 8
    sb a5, -1(a3)
    j 9f
7:  andi t4, a3, 15
    bnez t4, 8f
    esp.vst.128.ip q0, a3, 16
    j 9f
8:  .irp i,0,1,2,3,4,5,6,7
        esp.movi.16.a q0, t4, \i
        sb t4, (2 * \i)(a3)
        srli t4, t4, 8
        sb t4, (2 * \i + 1)(a3)
    .endr
    addi a3, a3, 16
9:  lw t4, 16(a1)
    beq a3, t4, 10f
    lw t4, 20(a1)
    add t2, t2, t3
    add a3, a3, t4
    j 1b
10: nomi_rne_end nomi_unaligned_strip

// Direct 2x2 and 3x3 strips for 8 inputs and 16 outputs, or 16 inputs and 8 outputs.
.macro nomi_small_strip name, ic, oc, side
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw t3, 0(a1)
    lw a3, 12(a1)
    mv t6, a2
5:  nomi_load_bias
    mv a6, t3
    mv a2, t6
    lw t2, 4(a1)
    li a7, \side
3:  mv a4, a6
    .if \ic == 16
        li a5, \side
        nomi_dense_row a5, a4
    .else
        esp.ld.128.usar.ip q4, a4, 16
        esp.ld.128.usar.ip q5, a4, 0
        esp.src.q q0, q4, q5
        esp.vld.128.ip q1, a2, 16
        esp.vld.128.ip q2, a2, 16
        nomi_mac14
        .if \side == 2
            esp.vsmulas.s8.qacc q1, q0, 14
            esp.vsmulas.s8.qacc q2, q0, 15
        .else
            esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 14
            esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, 15
            esp.src.q q0, q5, q5
            .irp lane,0,2,4
                esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, \lane
                esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, (\lane+1)
            .endr
            esp.vsmulas.s8.qacc q1, q0, 6
            esp.vsmulas.s8.qacc q2, q0, 7
        .endif
    .endif
    add a6, a6, t2
    addi a7, a7, -1
    bnez a7, 3b
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    .if \oc == 8
        esp.vst.l.64.ip q0, a3, 8
    .else
        esp.vst.128.ip q0, a3, 16
    .endif
    lw a4, 8(a1)
    add t3, t3, a4
    lw a4, 16(a1)
    bne a3, a4, 5b
    esp.movx.w.cfg t5
    ret
    .size \name, .-\name
.endm
nomi_small_strip nomi_8in_strip16, 8, 16, 3
nomi_small_strip nomi_16in_strip8, 16, 8, 3
nomi_small_strip nomi_8in_2x2_strip16, 8, 16, 2
nomi_small_strip nomi_16in_2x2_strip8, 16, 8, 2

// Interleave two byte planes. Each output row is 2*pairs bytes. The Rust
// caller checks that the optional eight pairs fit one aligned input vector.
    .section .text.nomi_interleave,"ax",@progbits
    .p2align 2
    .global nomi_interleave
    .type nomi_interleave, @function
nomi_interleave:
    srli t2, a4, 4
    andi t3, a4, 8
    andi t4, a0, 15
1:  mv t0, a0
    mv t1, a1
    bnez t4, 3f
    esp.lp.setup 0, t2, 2f
    esp.vld.128.ip q0, a0, 16
    esp.vld.128.ip q1, a1, 16
    esp.vzip.8 q0, q1
    esp.vst.128.ip q0, a2, 16
2:  esp.vst.128.ip q1, a2, 16
    j 5f
3:  esp.lp.setup 0, t2, 4f
    esp.ld.128.usar.ip q2, a0, 16
    esp.ld.128.usar.ip q3, a0, 0
    esp.src.q q0, q2, q3
    esp.ld.128.usar.ip q4, a1, 16
    esp.ld.128.usar.ip q5, a1, 0
    esp.src.q q1, q4, q5
    esp.vzip.8 q0, q1
    esp.vst.128.ip q0, a2, 16
4:  esp.vst.128.ip q1, a2, 16
5:  beqz t3, 6f
    esp.ld.128.usar.ip q2, a0, 0
    esp.ld.128.usar.ip q3, a1, 0
    esp.src.q q0, q2, q2
    esp.src.q q1, q3, q3
    esp.vzip.8 q0, q1
    esp.vst.128.ip q0, a2, 16
6:  add a0, t0, a5
    add a1, t1, a5
    addi a3, a3, -1
    bnez a3, 1b
    ret
    .size nomi_interleave, .-nomi_interleave

    .section .text.nomi_copy_rows, "ax", @progbits
    .p2align 2
    .global nomi_copy_rows
    .type nomi_copy_rows, @function
nomi_copy_rows:
    mv t0, a0
    mv t1, a1
1:  mv a0, t0
    mv a1, t1
    esp.lp.setup 0, a2, 2f
    esp.vld.128.xp q0, a0, a4
2:  esp.vst.128.xp q0, a1, a5
    addi t0, t0, 16
    addi t1, t1, 16
    addi a3, a3, -1
    bnez a3, 1b
    ret
    .size nomi_copy_rows, .-nomi_copy_rows

.macro nomi_point_finish
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
    esp.srcmb.s8.q.qacc q0, q3, 1
    esp.vmax.s8 q0, q0, q4
.endm

// Keep the tile count, pixel increments, shifts and end cursor across pixels.
.macro nomi_point_kernel name, partial, halfwords=0
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw t2, 84(a0)
    lw t3, 100(a0)
    slli t4, t2, 4
    sub t3, t3, t4
    lw a6, 108(a0)
    lw a7, 104(a0)
    addi t4, a0, 64
    esp.vld.128.ip q3, t4, 0
    esp.vld.128.ip q6, a2, 16
    esp.vld.128.ip q7, a2, 16
    addi t2, t2, -1
    mv t6, a2
    .if !\partial && !\halfwords
        // Only a general activation table needs a per-pixel lookup.
        lw t4, 112(a0)
        beqz t4, .Lpoint_dense\@
    .endif
5:  mv t4, a0
    esp.ld.qacc.l.l.128.ip t4, 16
    esp.ld.qacc.l.h.128.ip t4, 16
    esp.ld.qacc.h.l.128.ip t4, 16
    esp.ld.qacc.h.h.128.ip t4, 0
    nomi_strip_first
    nomi_strip_tiles t2
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
    esp.srcmb.s8.q.qacc q0, q3, 1
    .if \partial
        lw t4, 116(a0)
        beqz t4, .Lpartial_linear\@
        esp.zero.q q1
        esp.vmax.s8 q0, q0, q1
.Lpartial_linear\@:
        lw t4, 96(a0)
        li a4, 8
        blt t4, a4, .Lsmall_store\@
        bne t4, a4, .Lword_store\@
        esp.vst.l.64.ip q0, a3, 8
        j .Lpartial_done\@
.Lword_store\@:
        // Full blocks can share a row with a four-channel tail. In
        // that case only four-byte alignment persists across pixels.
        .irp lane,0,1,2,3
            esp.movi.32.a q0, a4, \lane
            sw a4, (4 * \lane)(a3)
        .endr
        addi a3, a3, 16
        j .Lpartial_done\@
.Lsmall_store\@:
        esp.movi.32.a q0, a4, 0
        add a3, a3, t4
        andi a5, t4, 1
        bnez a5, .Lbyte_store\@
        andi a5, t4, 2
        bnez a5, .Lhalf_store\@
        sw a4, -4(a3)
        j .Lpartial_done\@
.Lbyte_store\@:
        sb a4, -1(a3)
        j .Lpartial_done\@
.Lhalf_store\@:
        sh a4, -2(a3)
.Lpartial_done\@:
    .elseif \halfwords
        // A complete block can start two bytes into a row. Do not write
        // adjacent class scores beyond the sixteen live lanes.
        nomi_fused_lut
        .irp i,0,1,2,3,4,5,6,7
            esp.movi.16.a q0, t4, \i
            sh t4, (2 * \i)(a3)
        .endr
        addi a3, a3, 16
    .else
        nomi_fused_lut
        esp.vst.128.ip q0, a3, 16
    .endif
    beq a3, a6, 6f
    add a1, a1, t3
    mv a2, t6
    add a3, a3, a7
    j 5b
6:  esp.movx.w.cfg t5
    ret
    .if !\partial && !\halfwords
// The outer loop walks pixels. The inner loop walks all but the
// last channel tile. A floor of -128 makes vmax an identity.
.Lpoint_dense\@:
    mv t0, a4
    addi a4, a7, 16
    lw t4, 116(a0)
    esp.zero.q q4
    bnez t4, .Lpoint_floor\@
    li t4, 0x80808080
    .irp lane,0,1,2,3
        esp.movi.32.q q4, t4, \lane
    .endr
.Lpoint_floor\@:
    beqz t2, .Lpoint_single\@
    bnez t3, .Lpoint_many\@
    .irp extra,1,3
        li a5, \extra
        beq t2, a5, .Lpoint_tiles\@_\extra
    .endr
.Lpoint_many\@:
    .option push
    .option norvc
    esp.lp.setup 1, t0, .Lpoint_dense_store\@
    nomi_repeat_bias
    mv a2, t6
    nomi_strip_first
    nomi_strip_tiles t2, 1
    nomi_point_finish
    add a1, a1, t3
.Lpoint_dense_store\@:
    esp.vst.128.xp q0, a3, a4
    j 6b
.Lpoint_single\@:
    addi a5, t3, 16
    esp.lp.setup 0, t0, .Lpoint16_store\@
    nomi_repeat_bias
    mv a2, t6
    esp.vld.128.xp q0, a1, a5
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q6, q0, 0
    esp.vsmulas.s8.qacc.ld.incp q2, a2, q7, q0, 1
    nomi_mac12
    nomi_point_finish
.Lpoint16_store\@:
    esp.vst.128.xp q0, a3, a4
    j 6b
// For 32 or 64 contiguous input channels the loads advance to
// the next pixel. Unroll the transitions between input tiles.
    .irp extra,1,3
.Lpoint_tiles\@_\extra:
        esp.lp.setup 0, t0, 2f
        nomi_repeat_bias
        mv a2, t6
        nomi_strip_first
        .rept \extra
            nomi_tile_advance
        .endr
        nomi_mac12
        nomi_point_finish
2:      esp.vst.128.xp q0, a3, a4
        j 6b
    .endr
    .option pop
    .endif
    .size \name, .-\name
.endm
nomi_point_kernel nomi_point_strip16, 0
nomi_point_kernel nomi_point_partial16, 1
nomi_point_kernel nomi_point_pairs16, 0, 1

// Complete groups on a halfword pitch. Keep the input base and advance
// filter, bias and shift records together, without reading a partial group.
nomi_rne_begin nomi_layer_s8_pairs
    mv a6, a4
    mv t1, a1
    lw t0, 0(a5)
    lw t2, 12(a5)
    lw t4, 16(a5)
    lw a4, 8(a5)
    lw a5, 4(a5)
    addi a5, a5, -1
    esp.zero.q q4
    bnez t4, .Lpair_group
    nomi_repeat_word q4, 0x80808080
.Lpair_group:
    mv a1, t1
    mv t3, a3
    mv t4, a6
    esp.vld.128.ip q3, t4, 16
    mv a6, t4
    esp.vld.128.ip q6, a2, 16
    esp.vld.128.ip q7, a2, 16
    mv t6, a2
    beqz a5, 3f
    .option push
    .option norvc
    .irp many,1,0
        .if !\many
3:
        .endif
        esp.lp.setup 1, t0, 4f
        nomi_repeat_bias
        mv a2, t6
        nomi_strip_first
        .if \many
            nomi_strip_tiles a5, 1
        .else
            nomi_mac12
        .endif
        nomi_point_finish
        .irp i,0,1,2,3,4,5,6,7
            esp.movi.16.a q0, t4, \i
            sh t4, (2 * \i)(a3)
        .endr
4:      add a3, a3, a4
        .if \many
            j 5f
        .endif
    .endr
    .option pop
5:  addi a0, a0, 64
    addi a3, t3, 16
    addi t2, t2, -1
    bnez t2, .Lpair_group
nomi_rne_end nomi_layer_s8_pairs

// Pair each eight-byte input with eight rows of 8 or 16 output weights.
// Adjacent pixels can alternate between 16-byte and 8-byte alignment.
.macro nomi_point8in name, partial
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw t2, 96(a0)
    srli t2, t2, 3
    lw a7, 104(a0)
    lw a6, 108(a0)
    mv t6, a2
5:  nomi_load_bias
    mv a2, t6
    esp.lp.setup 0, t2, 4f
    esp.vld.l.64.ip q0, a1, 8
    .if \partial == 8
        .irp lane,0,2,4
            esp.vld.l.64.ip q1, a2, 8
            esp.vld.l.64.ip q2, a2, 8
            esp.vsmulas.s8.qacc q1, q0, \lane
            esp.vsmulas.s8.qacc q2, q0, (\lane+1)
        .endr
        esp.vld.l.64.ip q1, a2, 8
        esp.vld.l.64.ip q2, a2, 8
    .else
        esp.vld.128.ip q1, a2, 16
        esp.vld.128.ip q2, a2, 16
        .irp lane,0,2,4
            esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, \lane
            esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, (\lane+1)
        .endr
    .endif
    esp.vsmulas.s8.qacc q1, q0, 6
4:  esp.vsmulas.s8.qacc q2, q0, 7
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    .if \partial
        esp.vst.l.64.ip q0, a3, 8
        .if \partial == 16
            esp.vst.h.64.ip q0, a3, 8
        .endif
    .else
        esp.vst.128.ip q0, a3, 16
    .endif
    beq a3, a6, 6f
    add a3, a3, a7
    j 5b
6:  esp.movx.w.cfg t5
    ret
    .size \name, .-\name
.endm
nomi_point8in nomi_point8in_strip16, 0
nomi_point8in nomi_point8in_partial16, 16
nomi_point8in nomi_point8in_partial8, 8

// Reduce signed dots to a running maximum and emit 16 softmax factors
// per pass. a0 = previous peak, a1 = dots, a2 = 256 word scores,
// a3 = factors, a4 = tile count, a5 = right shift, a6 = zero distance.
// a1 returns the sum. Factors are unused for a zero subtotal.
    .section .text.nomi_byte_scores, "ax", @progbits
    .p2align 2
    .global nomi_byte_scores
    .type nomi_byte_scores, @function
nomi_byte_scores:
    mv t3, a1
    // The minimum tile holds four vectors. Reduce two at a time while
    // loading the next pair, then consume the final vector without a load.
    slli t4, a4, 1
    addi t4, t4, -1
    esp.vld.128.ip q0, t3, 16
    esp.vld.128.ip q1, t3, 16
    esp.lp.setup 0, t4, 1f
    esp.vmax.s32.ld.incp q2, t3, q0, q0, q1
1:  esp.vmax.s32.ld.incp q1, t3, q0, q0, q2
    esp.vmax.s32 q0, q0, q1
    esp.max.s32.a q0, t3
    blt a0, t3, 2f
    sub t4, a0, t3
    bltu t4, a6, 4f
    li a1, 0
    ret
2:  mv a0, t3
4:
    esp.movx.r.cfg t5
    andi t4, t5, -241
    esp.movx.w.cfg t4
    esp.movx.w.sar a5
    li t3, 0x01010101
    .irp lane,0,1,2,3
        esp.movi.32.q q5, a0, \lane
        esp.movi.32.q q6, t3, \lane
    .endr
    li t4, 255
    li t6, 0
    esp.zero.xacc
    esp.lp.setup 0, a4, 3f
    esp.vld.128.ip q7, a1, 16
    .irp group,q0,q1,q2,q3
        .ifnc \group,q3
            esp.vsub.s32.ld.incp q7, a1, q4, q5, q7
        .else
            esp.vsub.s32 q4, q5, q7
        .endif
        esp.vsr.s32 q4, q4
        esp.vsat.s32 q4, q4, t6, t4
        .irp lane,0,1,2,3
            esp.ldxq.32 \group, q4, a2, \lane, (2*\lane)
        .endr
    .endr
    esp.vunzip.16 q0, q1
    esp.vunzip.16 q2, q3
    esp.vunzip.8 q0, q2
    esp.vmulas.s8.xacc q6, q0
3:  esp.vst.128.ip q0, a3, 16
    esp.movx.r.xacc.l a1
    esp.movx.w.cfg t5
    ret
    .size nomi_byte_scores, .-nomi_byte_scores

// a0 points to a2 full [4][64][16] panels. For each channel, reduce
// the four 16-key vectors into one signed maximum and minimum in a1.
    .section .text.nomi_key_bounds, "ax", @progbits
    .p2align 2
    .global nomi_key_bounds
    .type nomi_key_bounds, @function
nomi_key_bounds:
    addi a3, a0, 1024
    addi a4, a3, 1024
    addi a5, a4, 1024
    li t3, 64
.Lbox_panel:
    .option push
    .option norvc
    esp.lp.setup 0, t3, 1f
    esp.vld.128.ip q0, a0, 16
    esp.vld.128.ip q1, a3, 16
    esp.vld.128.ip q2, a4, 16
    esp.vld.128.ip q3, a5, 16
    esp.vmax.s8 q4, q0, q1
    esp.vmin.s8 q0, q0, q1
    esp.vmax.s8 q5, q2, q3
    esp.vmin.s8 q2, q2, q3
    esp.vmax.s8 q4, q4, q5
    esp.vmin.s8 q0, q0, q2
    esp.max.s8.a q4, t4
    esp.min.s8.a q0, t5
    sb t4, 0(a1)
    sb t5, 64(a1)
1:  addi a1, a1, 1
    .option pop
    mv a0, a5
    addi a3, a0, 1024
    addi a4, a3, 1024
    addi a5, a4, 1024
    addi a1, a1, 64
    addi a2, a2, -1
    bnez a2, .Lbox_panel
    ret
    .size nomi_key_bounds, .-nomi_key_bounds

// a0 is one 64-byte query. a1 holds the 64 highs then 64 lows.
// Sum positive query lanes against highs and negative ones against lows.
// Only one term per lane is nonzero, so the result is within +/-2^20.
    .section .text.nomi_key_upper, "ax", @progbits
    .p2align 2
    .global nomi_key_upper
    .type nomi_key_upper, @function
nomi_key_upper:
    esp.zero.q q7
    esp.vld.128.ip q0, a0, 16
    esp.vld.128.ip q1, a0, 16
    esp.vld.128.ip q2, a0, 16
    esp.vld.128.ip q3, a0, 16
    esp.zero.xacc
    esp.vld.128.ip q4, a1, 16
    .irp op,esp.vmax.s8,esp.vmin.s8
        \op q6, q0, q7
        esp.vmulas.s8.xacc.ld.ip q5, a1, 16, q6, q4
        \op q6, q1, q7
        esp.vmulas.s8.xacc.ld.ip q4, a1, 16, q6, q5
        \op q6, q2, q7
        esp.vmulas.s8.xacc.ld.ip q5, a1, 16, q6, q4
        \op q6, q3, q7
        .ifc \op,esp.vmax.s8
            esp.vmulas.s8.xacc.ld.ip q4, a1, 16, q6, q5
        .else
            esp.vmulas.s8.xacc q6, q5
        .endif
    .endr
    esp.movx.r.xacc.l a0
    ret
    .size nomi_key_upper, .-nomi_key_upper

// Max of eight signed 288- or 384-tap dots shifted once after the final MAC.
// a3 counts the eight-coefficient groups after the first.

    .section .text.nomi_screen8, "ax", @progbits
    .p2align 2
    .global nomi_screen8
    .type nomi_screen8, @function
nomi_screen8:
    esp.zero.qacc
    esp.vld.128.ip q5, a0, 16
    esp.vld.128.ip q6, a0, 16
    nomi_proj16_first esp, a1, a0
    esp.lp.setup 0, a3, 2f
    nomi_proj16_next esp, a1, a0
    nomi_proj16_last esp, a0
    esp.srcmb.s16.qacc q0, a2, 1
    esp.max.s16.a q0, a0
    ret
    .size nomi_screen8, .-nomi_screen8

    .option push
    .option arch,+f
    .section .text.nomi_pack8, "ax", @progbits
    .p2align 2
    .global nomi_pack8
    .type nomi_pack8, @function
nomi_pack8:
    fmv.w.x f10,a3
1:
    .irp i,0,1,2,3,4,5,6,7
        flw f\i,4*\i(a1)
        fmul.s f\i,f\i,f10
        fcvt.w.s t0,f\i,rtz
        sh t0,2*\i(a0)
    .endr
    add a1,a1,a2
    addi a0,a0,16
    addi a4,a4,-1
    bnez a4,1b
    ret
    .size nomi_pack8, .-nomi_pack8

    // Uncertain strips need the original separately rounded FP32
    // products and additions, with bias as the initial accumulator.
    .section .text.nomi_active8, "ax", @progbits
    .p2align 2
    .global nomi_active8
    .type nomi_active8, @function
nomi_active8:
    .irp i,0,1,2,3,4,5,6,7
        fmv.w.x f\i,a4
    .endr
1:
    .irp k,0,1,2,3
        flw f10,4*\k(a2)
        .irp i,0,1,2,3,4,5,6,7
            flw f11,4*\i(a1)
            fmul.s f11,f11,f10
            fadd.s f\i,f\i,f11
        .endr
        add a1,a1,a3
    .endr
    addi a2,a2,16
    addi a5,a5,-1
    bnez a5,1b
    .irp i,0,1,2,3,4,5,6,7
        fsw f\i,4*\i(a0)
    .endr
    ret
    .size nomi_active8, .-nomi_active8
    .option pop

// Direct addressing into the two halves of an interleaved table.
    .section .text.nomi_add_pair_prefixes, "ax", @progbits
    .p2align 2
    .global nomi_add_pair_prefixes
    .type nomi_add_pair_prefixes, @function
nomi_add_pair_prefixes:
    li t5, 4096
    li t6, 0x7fc00000
.Lpair_outer:
    mv a5, a0
    add a6, a2, a3
    mv a7, a6
.Lpair_row:
    lbu t0, 0(a2)
    lbu t1, 0(a6)
    addi a2, a2, 1
    addi a6, a6, 1
    or t2, t0, t1
    andi t2, t2, 64
    bnez t2, .Lpair_special
    slli t0, t0, 4
    slli t1, t1, 4
    add t0, t0, a1
    add t1, t1, a1
    .irp n,0,1,2,3
        flw ft\n, 4*\n(a5)
        flw fa\n, 4*\n(t0)
        fadd.s ft\n, ft\n, fa\n
        flw fa\n, 1024+4*\n(t1)
        fadd.s ft\n, ft\n, fa\n
        fsw ft\n, 4*\n(a5)
    .endr
.Lpair_next:
    addi a5, a5, 16
    bne a2, a7, .Lpair_row
    mv a2, a6
    add a1, a1, t5
    addi a4, a4, -1
    bnez a4, .Lpair_outer
    ret
.Lpair_special:
    sw t6, 0(a5)
    sw t6, 4(a5)
    sw t6, 8(a5)
    sw t6, 12(a5)
    j .Lpair_next
    .size nomi_add_pair_prefixes, .-nomi_add_pair_prefixes

// Four rows in three aligned words. A column has 64 vectors of 16 or
// 32 bytes. Bias the pointers to keep every load within signed flw range.
    .macro nomi_interval_lane n, sum, first, second, third, fourth
    flw \sum, 4*\n(a5)
    flw ft4, \first+4*\n(t3)
    flw ft5, \second+4*\n(t4)
    flw ft6, \third+4*\n(t5)
    flw ft7, \fourth+4*\n(t6)
    fadd.s \sum, \sum, ft4
    fadd.s \sum, \sum, ft5
    fadd.s \sum, \sum, ft6
    fadd.s \sum, \sum, ft7
    fsw \sum, 4*\n(a5)
    .endm
    .macro nomi_interval_row data, shift
    slli t3, \data, \shift
    srli t4, \data, 6-\shift
    srli t5, \data, 12-\shift
    srli t6, \data, 18-\shift
    andi t3, t3, 63<<\shift
    andi t4, t4, 63<<\shift
    andi t5, t5, 63<<\shift
    andi t6, t6, 63<<\shift
    add t3, t3, a1
    add t4, t4, a1
    add t5, t5, a6
    add t6, t6, a6
    .if \shift == 4
        .irp n,0,1,2,3
            nomi_interval_lane \n, ft\n, 0, 1024, -2048, -1024
        .endr
    .else
        .irp n,0,1,2,3,4,5,6,7
            nomi_interval_lane \n, ft0, -2048, 0, -2048, 0
        .endr
    .endif
    addi a5, a5, 1<<\shift
    .endm
    .macro nomi_intervals name, shift
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    slli a3, a3, 2+\shift
    add a3, a3, a0
    .if \shift == 5
        li a7, 2048
        add a1, a1, a7
    .endif
    li a7, 4096
.Linterval_features\@:
    mv a5, a0
    add a6, a1, a7
.Linterval_four\@:
    lw t0, 0(a2)
    lw t1, 4(a2)
    lw t2, 8(a2)
    addi a2, a2, 12
    nomi_interval_row t0, \shift
    srli t0, t0, 24
    slli t3, t1, 8
    or t0, t0, t3
    nomi_interval_row t0, \shift
    srli t1, t1, 16
    slli t3, t2, 16
    or t1, t1, t3
    nomi_interval_row t1, \shift
    srli t2, t2, 8
    nomi_interval_row t2, \shift
    bne a5, a3, .Linterval_four\@
    .if \shift == 4
        mv a1, a6
    .else
        add a1, a6, a7
    .endif
    addi a4, a4, -1
    bnez a4, .Linterval_features\@
    ret
    .size \name, .-\name
    .endm
    nomi_intervals nomi_interval_groups, 4
    nomi_intervals nomi_interval_groups8, 5
    .purgem nomi_intervals
    .purgem nomi_interval_row
    .purgem nomi_interval_lane
