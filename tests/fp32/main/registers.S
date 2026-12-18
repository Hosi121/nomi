// (units, lhs_bits, rhs_bits, out). Each unit adds 32 products across
// four independent sums. The caller always passes a multiple of four.
#include "sdkconfig.h"
    .section .text.nomi_registers, "ax", @progbits
    .p2align 2
    .global nomi_registers
    .type nomi_registers, @function
nomi_registers:
#ifdef CONFIG_IDF_TARGET_ESP32S3
    entry sp, 16
    wfr f8, a3
    wfr f9, a4
    movi a3, 0
    .irp i,0,1,2,3
        wfr f\i, a3
    .endr
    loop a2, .Ldone
    .rept 8
        .irp i,4,5,6,7
            mul.s f\i, f8, f9
        .endr
        add.s f0, f0, f4
        add.s f1, f1, f5
        add.s f2, f2, f6
        add.s f3, f3, f7
    .endr
.Ldone:
    .irp i,0,1,2,3
        ssi f\i, a5, (4*\i)
    .endr
    retw
#else
    .option push
    .option arch,+f
    fmv.w.x f10,a1
    fmv.w.x f11,a2
    .irp i,0,1,2,3
        fmv.w.x f\i,zero
    .endr
    // Unroll four units to amortize the loop branch.
    srli a0,a0,2
1:
    .rept 32
        .irp i,4,5,6,7
            fmul.s f\i,f10,f11
        .endr
        fadd.s f0,f0,f4
        fadd.s f1,f1,f5
        fadd.s f2,f2,f6
        fadd.s f3,f3,f7
    .endr
    addi a0,a0,-1
    bnez a0,1b
    .irp i,0,1,2,3
        fsw f\i, (4*\i)(a3)
    .endr
    ret
    .option pop
#endif
    .size nomi_registers, .-nomi_registers
