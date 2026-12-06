    .section .text.nomi_mac16, "ax", @progbits
    .p2align 2
    .global nomi_mac16
    .type nomi_mac16, @function
// a0 = aligned 16x32-bit running sums, a1 = input, a2 = weights, a3 = tile count.
.macro nomi_mac14
    .irp lane,0,2,4,6,8,10,12
        esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, \lane
        esp.vsmulas.s8.qacc.ld.incp q2, a2, q2, q0, (\lane+1)
    .endr
.endm
nomi_mac16:
    mv a4, a0
    esp.ld.qacc.l.l.128.ip a4, 16
    esp.ld.qacc.l.h.128.ip a4, 16
    esp.ld.qacc.h.l.128.ip a4, 16
    esp.ld.qacc.h.h.128.ip a4, 16
    esp.vld.128.ip q0, a1, 16
    esp.vld.128.ip q1, a2, 16
    esp.vld.128.ip q2, a2, 16
    addi a3, a3, -1
    beqz a3, 2f
    esp.lp.setup 0, a3, 1f
    nomi_mac14
    esp.vsmulas.s8.qacc.ld.incp q1, a2, q1, q0, 14
    esp.vsmulas.s8.qacc.ld.incp q0, a1, q2, q0, 15
1:  esp.vld.128.ip q2, a2, 16
2:  nomi_mac14
    esp.vsmulas.s8.qacc q1, q0, 14
    esp.vsmulas.s8.qacc q2, q0, 15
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
