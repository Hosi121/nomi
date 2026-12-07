    .section .text.nomi_sum16, "ax", @progbits
    .p2align 2
    .global nomi_sum16
    .type nomi_sum16, @function
nomi_sum16:
    esp.zero.qacc
    li t4, 1
    esp.movi.32.q q1, t4, 0
    esp.lp.setup 0, a3, 1f
    esp.vld.128.xp q0, a1, a2
1:  esp.vsmulas.s8.qacc q0, q1, 0
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, 0
    ret
    .size nomi_sum16, .-nomi_sum16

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
.macro nomi_dense_row count, input=a1
    esp.vld.128.ip q0, \input, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    addi \count, \count, -1
    beqz \count, 2f
    esp.lp.setup 0, \count, 1f
    nomi_mac14
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 14
    esp.vsmulas.s8.qacc.ld.incp q0, \input, q2, q0, 15
1:  esp.vld.128.ip q2, a2, 16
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
    .section .text.nomi_lookup_bytes, "ax", @progbits
    .p2align 2
.Lnomi_lookup_bytes:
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

    .section .text.nomi_lut16, "ax", @progbits
    .p2align 2
    .global nomi_lut16
    .type nomi_lut16, @function
nomi_lut16:
    mv t4, a0
    mv a5, a4
1:  esp.vld.128.ip q0, a1, 16
    jal t0, .Lnomi_lookup_bytes
    esp.vst.128.ip q0, a2, 16
    addi a3, a3, -1
    bnez a3, 1b
    ret
    .size nomi_lut16, .-nomi_lut16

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

.macro nomi_project name, depthwise, strip=0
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
        esp.vld.128.xp q0, a1, t4
        esp.vld.128.ip q1, a2, 16
4:      esp.vmulas.s8.qacc q0, q1
    .else
        nomi_dense_row a5
    .endif
    add a1, t0, t2
    add a2, t1, a6
    addi a4, a4, -1
    bnez a4, 3b
    .if \strip
        esp.srcmb.s8.q.qacc q0, q3, 1
        nomi_fused_lut
        esp.vst.128.ip q0, a3, 16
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

#include "depth3.inc"

    .section .text.nomi_depth3_strip16, "ax", @progbits
    .p2align 2
    .global nomi_depth3_strip16
    .type nomi_depth3_strip16, @function
nomi_depth3_strip16:
    esp.vld.128.ip q4, a2, 16
    esp.vld.128.ip q5, a2, 16
    esp.vld.128.ip q6, a2, 16
    esp.vld.128.ip q7, a2, 16
    mv t6, a2
    lw a7, 96(a0)
    lw t2, 88(a0)
    lw t3, 100(a0)
    sub t3, t3, a7
    sub t3, t3, a7
    addi t4, a0, 64
    esp.vld.128.ip q3, t4, 0
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw a7, 116(a0)
    lw a6, 108(a0)
    lw t1, 104(a0)
1:  mv t4, a0
    esp.ld.qacc.l.l.128.ip t4, 16
    esp.ld.qacc.l.h.128.ip t4, 16
    esp.ld.qacc.h.l.128.ip t4, 16
    esp.ld.qacc.h.h.128.ip t4, 0
    add a4, a1, t2
    add a5, a4, t2
    mv a2, t6
    lw t4, 96(a0)
    nomi_depth3_taps esp, a1, a4, a5, t4, a2
    esp.srcmb.s8.q.qacc q0, q3, 1
    beqz a7, 2f
    esp.zero.q q1
    esp.vmax.s8 q0, q0, q1
2:  esp.vst.128.ip q0, a3, 16
    beq a3, a6, 3f
    add a3, a3, t1
    add a1, a1, t3
    j 1b
3:  esp.movx.w.cfg t5
    ret
    .size nomi_depth3_strip16, .-nomi_depth3_strip16

// Enter with lanes 0 and 1 accumulated and weights for lanes 2 and 3
// in q1/q2. Leave the final two MACs to the caller at the row boundary.
.macro nomi_strip_tiles count
    beqz \count, .Lstrip_last_tile\@
    esp.lp.setup 0, \count, 1f
    nomi_mac12
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 14
    esp.vsmulas.s8.qacc.ld.incp q0, a1, q2, q0, 15
    esp.vld.128.ip q2, a2, 16
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 0
1:  esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, 1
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
    lw t4, 108(a0)
    beq a3, t4, .Lstrip_done
    lw t4, 100(a0)
    add t3, t3, t4
    mv a1, t3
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
    mv t3, a1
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
    li t1, 3
    beq t4, t1, .Lstrip_three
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
nomi_join16:
    mv t3, a1
    mv t6, a2
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw t4, 84(a0)
    bnez t4, .Ljoin_three
5:  nomi_load_bias
    mv t0, t3
    mv a2, t6
    lw a4, 80(a0)
3:  lw a1, 0(t0)
    lw a5, 4(t0)
    nomi_dense_row a5
    sw a1, 0(t0)
    addi t0, t0, 8
    addi a4, a4, -1
    bnez a4, 3b
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    esp.vst.128.ip q0, a3, 16
    lw t4, 108(a0)
    beq a3, t4, 6f
    lw t4, 104(a0)
    add a3, a3, t4
    j 5b
6:  esp.movx.w.cfg t5
    ret
.Ljoin_three:
    lw a6, 8(t3)
    lw a7, 16(t3)
    lw a1, 0(t3)
.Ljoin_pixel:
    nomi_load_bias
    mv a2, t6
    esp.vld.128.ip q0, a1, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    .irp next,a6,a7
        nomi_mac14
        esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 14
        mv a5, \next
        esp.vsmulas.s8.qacc.ld.incp q0, a5, q2, q0, 15
        mv \next, a5
        esp.vld.128.ip q2, a2, 16
    .endr
    nomi_mac14
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    esp.vst.128.ip q0, a3, 16
    lw t4, 108(a0)
    beq a3, t4, .Ljoin_end
    lw t4, 104(a0)
    add a3, a3, t4
    j .Ljoin_pixel
.Ljoin_end:
    sw a1, 0(t3)
    sw a6, 8(t3)
    sw a7, 16(t3)
    esp.movx.w.cfg t5
    ret
    .size nomi_join16, .-nomi_join16

.macro nomi_binary name, instruction
    .section .text.\name, "ax", @progbits
    .p2align 2
    .global \name
    .type \name, @function
\name:
    esp.lp.setup 0, a3, 1f
    esp.vld.128.ip q0, a0, 16
    esp.vld.128.ip q1, a1, 16
    \instruction q2, q0, q1
1:  esp.vst.128.ip q2, a2, 16
2:  ret
    .size \name, .-\name
.endm
nomi_binary nomi_add_i8, esp.vadd.s8
nomi_binary nomi_max_i8, esp.vmax.s8

#include "rgb_rows.inc"

    .section .text.nomi_rgb_strip16, "ax", @progbits
    .p2align 2
    .global nomi_rgb_strip16
    .type nomi_rgb_strip16, @function
nomi_rgb_strip16:
    esp.movx.r.cfg t5
    andi t4, t5, -241
    ori t4, t4, 96
    esp.movx.w.cfg t4
    lw t3, 0(a1)
    lw t2, 4(a1)
    addi t2, t2, -16
    lw a3, 12(a1)
    esp.vld.128.ip q6, a2, 16
    esp.vld.128.ip q7, a2, 16
    mv t6, a2
1:  nomi_load_bias
    mv a4, t3
    mv a2, t6
    mv a5, t2
    nomi_rgb_rows esp, a4, a5, a2, q6, q7
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    esp.vst.128.ip q0, a3, 16
    lw a4, 16(a1)
    beq a3, a4, 2f
    lw a4, 8(a1)
    add t3, t3, a4
    lw a4, 20(a1)
    add a3, a3, a4
    j 1b
2:  esp.movx.w.cfg t5
    ret
    .size nomi_rgb_strip16, .-nomi_rgb_strip16

// Direct 3x3 strips for 8 inputs and 16 outputs, or 16 inputs and 8 outputs.
.macro nomi_small_strip name, ic, oc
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
    li a7, 3
3:  mv a4, a6
    .if \ic == 16
        li a5, 3
        nomi_dense_row a5, a4
    .else
        esp.ld.128.usar.ip q4, a4, 16
        esp.ld.128.usar.ip q5, a4, 0
        esp.src.q q0, q4, q5
        esp.vld.128.ip q1, a2, 16
        esp.vld.128.ip q2, a2, 16
        nomi_mac14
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
nomi_small_strip nomi_8in_strip16, 8, 16
nomi_small_strip nomi_16in_strip8, 16, 8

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

// Keep the tile count, pixel increments, shifts and end cursor across pixels.
.macro nomi_point_kernel name, partial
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
    .if !\partial
        bnez t2, 5f
        lw t4, 116(a0)
        li a5, 4
        beq t4, a5, .Lpoint16_relu\@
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
        esp.vst.l.64.ip q0, a3, 8
        lw t4, 96(a0)
        li a4, 8
        beq t4, a4, .Lpartial_done\@
        esp.vst.h.64.ip q0, a3, 8
.Lpartial_done\@:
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
    .if !\partial
// With one input vector the hardware loop can advance complete pixels.
.Lpoint16_relu\@:
    addi a5, t3, 16
    mv t2, a4
    addi a4, a7, 16
    esp.zero.q q4
    esp.lp.setup 0, t2, .Lpoint16_store\@
    mv t4, a0
    esp.ld.qacc.l.l.128.ip t4, 16
    esp.ld.qacc.l.h.128.ip t4, 16
    esp.ld.qacc.h.l.128.ip t4, 16
    esp.ld.qacc.h.h.128.ip t4, 0
    mv a2, t6
    esp.vld.128.xp q0, a1, a5
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q6, q0, 0
    esp.vsmulas.s8.qacc.ld.incp q2, a2, q7, q0, 1
    nomi_mac12
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
    esp.srcmb.s8.q.qacc q0, q3, 1
    esp.vmax.s8 q0, q0, q4
.Lpoint16_store\@:
    esp.vst.128.xp q0, a3, a4
    j 6b
    .endif
    .size \name, .-\name
.endm
nomi_point_kernel nomi_point_strip16, 0
nomi_point_kernel nomi_point_partial16, 1

// Each eight-byte input load is paired with exactly eight 16-lane weights.
// Adjacent pixels can alternate between 16-byte and 8-byte alignment.
    .section .text.nomi_point8in_strip16, "ax", @progbits
    .p2align 2
    .global nomi_point8in_strip16
    .type nomi_point8in_strip16, @function
nomi_point8in_strip16:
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
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    .irp lane,0,2,4
        esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, \lane
        esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, (\lane+1)
    .endr
    esp.vsmulas.s8.qacc q1, q0, 6
4:  esp.vsmulas.s8.qacc q2, q0, 7
    esp.srcmb.s8.q.qacc q0, q3, 1
    nomi_fused_lut
    esp.vst.128.ip q0, a3, 16
    beq a3, a6, 6f
    add a3, a3, a7
    j 5b
6:  esp.movx.w.cfg t5
    ret
    .size nomi_point8in_strip16, .-nomi_point8in_strip16
