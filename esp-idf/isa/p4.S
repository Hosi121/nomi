    .section .text.nomi_mac16, "ax", @progbits
    .p2align 2
    .global nomi_mac16
    .type nomi_mac16, @function
// a0 = aligned 16x32-bit result, a1 = input, a2 = weights, a3 = tile count.
nomi_mac16:
    esp.zero.qacc
1:
    esp.vld.128.ip q0, a1, 16
    .irp lane,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        esp.vld.128.ip q1, a2, 16
        esp.vsmulas.s8.qacc q1, q0, \lane
    .endr
    addi a3, a3, -1
    bnez a3, 1b
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, 16
    ret
    .size nomi_mac16, .-nomi_mac16
