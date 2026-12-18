.option push
.option arch,+f
.altmacro

// f0..11 and f20..31 accumulate two independent planes in the same tap
// order. Only f13 (the input) is shared. A single plane uses f0..7.
.macro sample3 offset
    flw f13, \offset(t0)
.endm
.macro mac3 acc, weight
    fmul.s f12, f\weight, f13
    fadd.s f\acc, f\acc, f12
.endm
.macro tap3 acc, weight
    mac3 \acc, %(\weight+14)
    .if .Lpair3
        mac3 %(\acc+20), %(\weight+17)
    .endif
.endm
.macro skip_right3 label
    bnez t6, \label
.endm

.macro reg3 op, reg, offset, ptr
    \op f\reg, \offset(\ptr)
.endm
.macro sums3 op, size
    .irp i,0,1,2,3,4,5,6,7,8,9,10,11
        .if \i < \size
            reg3 \op, \i, %(4*\i), a0
            .if .Lpair3
                reg3 \op, %(\i+20), %(4*\i), a7
            .endif
        .endif
    .endr
.endm
.macro p4_row3 offset, step, size, left, right
    flw f14, \offset(t1)
    flw f15, (\offset+4)(t1)
    flw f16, (\offset+8)(t1)
    .if .Lpair3
        flw f17, \offset(t3)
        flw f18, (\offset+4)(t3)
        flw f19, (\offset+8)(t3)
    .endif
    window3 \step, \size, \left, \right
    add t0, t0, a5
.endm

.macro p4_strip3 step, size, left, right
    sums3 flw, \size
    mv t0, a1
    mv t1, a2
    mv t2, a4
    .if .Lpair3
        // Two filters are separated by channels * 9 floats.
        slli t3, a4, 3
        add t3, t3, a4
        slli t3, t3, 2
        add t3, t3, a2
    .endif
.Lchannel3\@:
    p4_row3 0,  \step, \size, \left, \right
    p4_row3 12, \step, \size, \left, \right
    bnez a3, .Lskip3\@
    p4_row3 24, \step, \size, \left, \right
.Lskip3\@:
    add t0, t0, a6
    addi t1, t1, 36
    .if .Lpair3
        addi t3, t3, 36
    .endif
    addi t2, t2, -1
    bnez t2, .Lchannel3\@
    sums3 fsw, \size
    .if !\right
        addi a0, a0, (4*\size)
        .if .Lpair3
            addi a7, a7, (4*\size)
        .endif
        addi a1, a1, (4*\size*\step-4*\left)
    .endif
.endm

.macro p4_saved3 op
    \op f8, 0(sp)
    \op f9, 4(sp)
    .irp i,18,19,20,21,22,23,24,25,26,27
        \op f\i, (4*(\i-16))(sp)
    .endr
.endm

// a0 = output row, a1 = first input tap, a2 = first filter tap.
// a3 points to [channels, row bytes, plane gap, tap rows, filter gap,
// output plane bytes]. A nonzero filter gap omits the third tap row.
.macro p4_window3 name, step, pair
.set .Lpair3, \pair
.section .text.\name, "ax", @progbits
.balign 4
.global \name
.type \name, @function
\name:
    .if .Lpair3
        addi sp, sp, -48
        p4_saved3 fsw
        lw a7, 20(a3)
        add a7, a7, a0
    .endif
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
    // Reserve at least four columns for each edge. t4 counts the
    // remaining groups of four once the left strip absorbs the tail.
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
2:
    .if .Lpair3
        li t5, 3
        bltu t4, t5, 4f
3:      p4_strip3 \step, 12, 0, 0
        addi t4, t4, -3
        bgeu t4, t5, 3b
4:      li t5, 2
        bne t4, t5, 7f
        p4_strip3 \step, 12, 0, 1
        j .Ldone3\@
7:
    .else
        li t5, 2
        bltu t4, t5, 4f
3:      p4_strip3 \step, 8, 0, 0
        addi t4, t4, -2
        bgeu t4, t5, 3b
4:
    .endif
    bnez t4, 5f
    p4_strip3 \step, 4, 0, 1
    j .Ldone3\@
5:  p4_strip3 \step, 8, 0, 1
.Ldone3\@:
    .if .Lpair3
        p4_saved3 flw
        addi sp, sp, 48
    .endif
    ret
    .size \name, .-\name
.endm
p4_window3 nomi_window3_s1, 1, 0
p4_window3 nomi_window3_s2, 2, 0
p4_window3 nomi_window3_pair_s1, 1, 1
p4_window3 nomi_window3_pair_s2, 2, 1
.noaltmacro
.option pop
