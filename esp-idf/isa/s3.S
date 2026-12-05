    .section .text.nomi_mac16, "ax", @progbits
    .align 4
    .global nomi_mac16
    .type nomi_mac16, @function
// a2 = 16-byte-aligned 64-byte result, a3 = 16 inputs, a4 = 16x16 weights.
// One tile raises a lane by at most 16*16384, within signed 20-bit QACC.
nomi_mac16:
    entry sp, 16
    ee.zero.qacc
    ee.vld.128.ip q0, a3, 16
    .irp lane,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        ee.vld.128.ip q1, a4, 16
        ee.vsmulas.s8.qacc q1, q0, \lane
    .endr
    ee.st.qacc_l.l.128.ip a2, 16
    ee.st.qacc_l.h.32.ip a2, 16
    ee.st.qacc_h.l.128.ip a2, 16
    ee.st.qacc_h.h.32.ip a2, 4
    retw
    .size nomi_mac16, .-nomi_mac16
