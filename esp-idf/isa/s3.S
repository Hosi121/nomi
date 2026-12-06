    .section .text.nomi_mac16, "ax", @progbits
    .align 4
    .global nomi_mac16
    .type nomi_mac16, @function
// a2 = aligned 64-byte result, a3 = inputs, a4 = weights, a5 = safe tile count.
.macro nomi_mac14
    .irp lane,0,2,4,6,8,10,12
        ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, \lane
        ee.vsmulas.s8.qacc.ld.incp q2, a4, q2, q0, (\lane+1)
    .endr
.endm
nomi_mac16:
    entry sp, 16
    ee.zero.qacc
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a4, 16
    ee.vld.128.ip q2, a4, 16
    addi a5, a5, -1
    loopnez a5, 2f
    nomi_mac14
    ee.vsmulas.s8.qacc.ld.incp q1, a4, q1, q0, 14
    ee.vsmulas.s8.qacc.ld.incp q0, a3, q2, q0, 15
1:  ee.vld.128.ip q2, a4, 16
2:  nomi_mac14
    ee.vsmulas.s8.qacc q1, q0, 14
    ee.vsmulas.s8.qacc q2, q0, 15
    ee.st.qacc_l.l.128.ip a2, 16
    ee.st.qacc_l.h.32.ip a2, 16
    ee.st.qacc_h.l.128.ip a2, 16
    ee.st.qacc_h.h.32.ip a2, 4
    retw
    .size nomi_mac16, .-nomi_mac16
