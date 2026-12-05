    .section .text.nomi_mac16, "ax", @progbits
    .p2align 2
    .global nomi_mac16
    .type nomi_mac16, @function
// a0 = aligned 16x32-bit result, a1 = input, a2 = weights, a3 = tile count.
nomi_mac16:
    esp.zero.qacc
1:
    esp.vld.128.ip q0, a1, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    .irp lane,0,2,4,6,8,10,12
        esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, \lane
        esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, (\lane+1)
    .endr
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
    addi a3, a3, -1
    bnez a3, 1b
    esp.st.qacc.l.l.128.ip a0, 16
    esp.st.qacc.l.h.128.ip a0, 16
    esp.st.qacc.h.l.128.ip a0, 16
    esp.st.qacc.h.h.128.ip a0, 16
    ret
    .size nomi_mac16, .-nomi_mac16
