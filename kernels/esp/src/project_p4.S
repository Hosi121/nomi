// a0 = four output planes, a1 = inputs, a2 = four weight rows
// a3 = reduction length, a4 = plane byte stride, a5 = full six-pixel strips
// a6 = byte stride between output weight rows, including other input branches
.option push
.option arch,+f
.section .text.nomi_fp32_project4x6,"ax",@progbits
.balign 4
.global nomi_fp32_project4x6
.type nomi_fp32_project4x6,@function

// All 24 sums remain in FP registers for the entire reduction.
.macro plane op, p0, p1, p2, p3, p4, p5
    \op \p0, 0(a6)
    \op \p1, 4(a6)
    \op \p2, 8(a6)
    \op \p3, 12(a6)
    \op \p4, 16(a6)
    \op \p5, 20(a6)
.endm

.macro planes op
    mv a6, a0
    plane \op, f0, f1, f2, f3, f4, f5
    add a6, a6, a4
    plane \op, f6, f7, f8, f9, f10, f11
    add a6, a6, a4
    plane \op, f12, f13, f14, f15, f16, f17
    add a6, a6, a4
    plane \op, f18, f19, f20, f21, f22, f23
.endm

.macro mac acc, weight
    .if {fused}
        fmadd.s \acc, \weight, f28, \acc
    .else
        fmul.s f29, \weight, f28
        fadd.s \acc, \acc, f29
    .endif
.endm

.macro pixel at, r0, r1, r2, r3
    flw f28, \at(t0)
    mac \r0, f24
    mac \r1, f25
    mac \r2, f26
    mac \r3, f27
.endm

.macro reduce at
    flw f24, \at(t1)
    flw f25, \at(t2)
    flw f26, \at(t3)
    flw f27, \at(t4)
    pixel 0,  f0, f6,  f12, f18
    pixel 4,  f1, f7,  f13, f19
    pixel 8,  f2, f8,  f14, f20
    pixel 12, f3, f9,  f15, f21
    pixel 16, f4, f10, f16, f22
    pixel 20, f5, f11, f17, f23
    add t0, t0, a4
.endm

.macro saved op
    \op fs0, 0(sp)
    \op fs1, 4(sp)
    \op fs2, 8(sp)
    \op fs3, 12(sp)
    \op fs4, 16(sp)
    \op fs5, 20(sp)
    \op fs6, 24(sp)
    \op fs7, 28(sp)
    \op fs8, 32(sp)
    \op fs9, 36(sp)
    \op fs10, 40(sp)
    \op fs11, 44(sp)
.endm

nomi_fp32_project4x6:
    addi sp, sp, -48
    saved fsw
    mv t6, a6
    andi a7, a3, 15
    addi a3, a3, 15
    srli a3, a3, 4
1:
    planes flw
    mv t0, a1
    mv t1, a2
    add t2, t1, t6
    add t3, t2, t6
    add t4, t3, t6
    mv t5, a3
    // Start the first (possibly short) group at the matching reduction.
    // Weight pointers name the end of that group; input planes are always
    // consumed from the beginning. Full groups then reuse the same body.
    beqz a7, .Lfull
    slli a6, a7, 2
    add t1, t1, a6
    add t2, t2, a6
    add t3, t3, a6
    add t4, t4, a6
    .irp count,1,2,3,4,5,6,7,8,9,10,11,12,13,14
        li a6, \count
        beq a7, a6, .Ltail\count
    .endr
    j .Ltail15
.Lfull:
    addi t1, t1, 64
    addi t2, t2, 64
    addi t3, t3, 64
    addi t4, t4, 64
    reduce -64
    .irp count,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1
.Ltail\count:
        reduce (-4*\count)
    .endr
    addi t5, t5, -1
    bnez t5, .Lfull
    planes fsw
    addi a0, a0, 24
    addi a1, a1, 24
    addi a5, a5, -1
    bnez a5, 1b
    saved flw
    addi sp, sp, 48
    ret
.size nomi_fp32_project4x6,.-nomi_fp32_project4x6
.purgem plane
.purgem planes
.purgem mac
.purgem pixel
.purgem reduce
.purgem saved
.option pop
