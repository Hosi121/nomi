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

.macro mac acc, weight, fused
    .if \fused
        fmadd.s \acc, \weight, f28, \acc
    .else
        fmul.s f29, \weight, f28
        fadd.s \acc, \acc, f29
    .endif
.endm

.macro pixel at, r0, r1, r2, r3, fused={fused}
    flw f28, \at(t0)
    mac \r0, f24, \fused
    mac \r1, f25, \fused
    mac \r2, f26, \fused
    mac \r3, f27, \fused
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

// Accumulate one sparse patch into 64 channels, 16 at a time. All
// registers are caller-saved. Each entry names one 64-float filter row.
.section .text.nomi_sparse64, "ax", @progbits
.balign 4
.global nomi_sparse64
.type nomi_sparse64, @function
.macro sparse_strip op
    .set .Lsoff, 0
    .irp reg,f0,f1,f2,f3,f4,f5,f6,f7,f10,f11,f12,f13,f14,f15,f16,f17
        .ifc \op,accumulate
            flw f29, .Lsoff(t1)
            mac \reg, f29, 0
        .else
            \op \reg, .Lsoff(a0)
        .endif
        .set .Lsoff, .Lsoff + 4
    .endr
.endm
nomi_sparse64:
    li t2, 4
1:
    sparse_strip flw
    mv a4, a2
    mv t0, a3
2:
    lw t1, 0(a4)
    flw f28, 4(a4)
    add t1, t1, a1
    sparse_strip accumulate
    addi a4, a4, 8
    addi t0, t0, -1
    bnez t0, 2b
    sparse_strip fsw
    addi a0, a0, 64
    addi a1, a1, 64
    addi t2, t2, -1
    bnez t2, 1b
    ret
.size nomi_sparse64, .-nomi_sparse64

// a0 = scores [padded keys, pitch], a1 = K [64, padded keys],
// a2 = packed Q [groups, 64, 4], a3 = key stride bytes, a4 = pitch bytes,
// a5 = active query groups. Store a 4x6 QK block in PV order.
.section .text.nomi_qk64, "ax", @progbits
.balign 4
.global nomi_qk64
.type nomi_qk64, @function

.macro dot_step offset
    flw f24, (\offset+0)(t1)
    flw f25, (\offset+4)(t1)
    flw f26, (\offset+8)(t1)
    flw f27, (\offset+12)(t1)
    pixel 0, f0, f1, f2, f3, 0
    pixel 4, f4, f5, f6, f7, 0
    pixel 8, f8, f9, f10, f11, 0
    pixel 12, f12, f13, f14, f15, 0
    pixel 16, f16, f17, f18, f19, 0
    pixel 20, f20, f21, f22, f23, 0
    add t0, t0, a3
.endm
.macro write_scores s0, s1, s2, s3
    fsw \s0, 0(t4)
    fsw \s1, 4(t4)
    fsw \s2, 8(t4)
    fsw \s3, 12(t4)
    add t4, t4, a4
.endm
nomi_qk64:
    addi sp, sp, -48
    saved fsw
    add a6, a1, a3
    addi a7, a6, -24
1:
    mv t4, a0
    mv t3, a1
    // Two running maxima stay in f30/f31, the other two in t5/t6.
    lui t5, 0xff800
    mv t6, t5
    fmv.w.x f30, t5
    fmv.w.x f31, t5
2:
    mv t0, t3
    mv t1, a2
    .irp reg, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23
        fmv.w.x \reg, zero
    .endr
    li t2, 4
3:
    .irp at, 0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240
        dot_step \at
    .endr
    addi t1, t1, 256
    addi t2, t2, -1
    bnez t2, 3b
    addi t3, t3, 24
    // The last strip may contain padding. Leave it to the caller,
    // which knows the exact key count and inspects only valid scores.
    beq t3, a6, 4f
    fmv.w.x f24, t5
    fmv.w.x f25, t6
    .irp idx, 0, 4, 8, 12, 16, 20
        fmax.s f30, f30, f\idx
    .endr
    .irp idx, 1, 5, 9, 13, 17, 21
        fmax.s f31, f31, f\idx
    .endr
    .irp idx, 2, 6, 10, 14, 18, 22
        fmax.s f24, f24, f\idx
    .endr
    .irp idx, 3, 7, 11, 15, 19, 23
        fmax.s f25, f25, f\idx
    .endr
    fmv.x.w t5, f24
    fmv.x.w t6, f25
4:
    write_scores f0, f1, f2, f3
    write_scores f4, f5, f6, f7
    write_scores f8, f9, f10, f11
    write_scores f12, f13, f14, f15
    write_scores f16, f17, f18, f19
    write_scores f20, f21, f22, f23
    bleu t3, a7, 2b
    beq t3, a6, 5f
    // A compact key row may have one to five positions left. Recompute
    // the last six in the same channel order, moving both pointers back
    // by the overlap. Every load and store stays inside that row. The
    // maximum may see an identical dot twice. Softmax still sees it once.
6:  addi t3, t3, -4
    sub t4, t4, a4
    bne t3, a7, 6b
    j 2b
5:
    fsw f30, 0(t4)
    fsw f31, 4(t4)
    sw t5, 8(t4)
    sw t6, 12(t4)
    addi a0, a0, 16
    addi a2, a2, 1024
    addi a5, a5, -1
    bnez a5, 1b
    saved flw
    addi sp, sp, 48
    ret
.size nomi_qk64, .-nomi_qk64
.purgem write_scores
.purgem dot_step

.purgem plane
.purgem planes
.purgem mac
.purgem pixel
.purgem reduce
.purgem saved
.option pop
