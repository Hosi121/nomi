.option push
.option arch,+f
.macro sample3 offset
    flw f13, \offset(t0)
.endm
.macro tap3 acc, weight
    fmul.s f14, \weight, f13
    fadd.s \acc, \acc, f14
.endm
.macro skip_right3 label
    bnez t6, \label
.endm
.macro p4_strip3 step, size, left, right
    .irp i,0,1,2,3,4,5,6,7
        .if \i < \size
            flw f\i, (4*\i)(a0)
        .endif
    .endr
    mv t0, a1
    mv t1, a2
    mv t2, a4
.Lchannel3\@:
    flw f10, 0(t1)
    flw f11, 4(t1)
    flw f12, 8(t1)
    window3 \step, \size, \left, \right
    add t0, t0, a5
    flw f10, 12(t1)
    flw f11, 16(t1)
    flw f12, 20(t1)
    window3 \step, \size, \left, \right
    add t0, t0, a5
    bnez a3, .Lskip3\@
    flw f10, 24(t1)
    flw f11, 28(t1)
    flw f12, 32(t1)
    window3 \step, \size, \left, \right
    add t0, t0, a5
.Lskip3\@:
    add t0, t0, a6
    addi t1, t1, 36
    addi t2, t2, -1
    bnez t2, .Lchannel3\@
    .irp i,0,1,2,3,4,5,6,7
        .if \i < \size
            fsw f\i, (4*\i)(a0)
        .endif
    .endr
    .if !\right
        addi a0, a0, (4*\size)
        addi a1, a1, (4*\size*\step-4*\left)
    .endif
.endm
// a0 = output row, a1 = first input tap, a2 = first filter tap.
// a3 points to [channels, row bytes, plane gap, tap rows, filter gap].
// The filter gap is nonzero exactly when the third tap row is omitted.
.macro p4_window3 name, step
.section .text.\name, "ax", @progbits
.balign 4
.global \name
.type \name, @function
\name:
    lw a4, 0(a3)
    lw a5, 4(a3)
    lw a6, 8(a3)
    lw a3, 16(a3)
    srli t4, a5, 2
    .if \step == 2
        andi t6, a5, 4
        addi t4, t4, 1
        srli t4, t4, 1
    .endif
    // Left strip takes 4 + columns % 4, leaving a multiple of four.
    andi t5, t4, 3
    srli t4, t4, 2
    addi t4, t4, -2
    .irp size,4,5,6
        bnez t5, 1f
        p4_strip3 \step, \size, 1, 0
        j 2f
1:      addi t5, t5, -1
    .endr
    p4_strip3 \step, 7, 1, 0
2:  srli t5, t4, 1
    beqz t5, 4f
3:  p4_strip3 \step, 8, 0, 0
    addi t5, t5, -1
    bnez t5, 3b
4:  andi t5, t4, 1
    bnez t5, 5f
    p4_strip3 \step, 4, 0, 1
    ret
5:  p4_strip3 \step, 8, 0, 1
    ret
    .size \name, .-\name
.endm
p4_window3 nomi_window3_s1, 1
p4_window3 nomi_window3_s2, 2
.option pop
