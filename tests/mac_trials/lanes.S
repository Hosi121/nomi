// Skip the same tap for both pixels. Values and byte offsets are compacted once
// per pair. Every retained weight vector still feeds sixteen output channels.
#ifdef __XTENSA__
#define OUT a2
#define INPUT a3
#define WEIGHT a4
#define INDEX a5
#define COUNT a6
#else
#define OUT a0
#define INPUT a1
#define WEIGHT a2
#define INDEX a3
#define COUNT a4
#endif

.text
.balign 4
.global trial_sparse16
.type trial_sparse16,@function
trial_sparse16:
#ifdef __XTENSA__
    entry sp, 16
    ee.zero.qacc
    loopnez COUNT, .Lstore
    l16ui a7, INDEX, 0
    addi INDEX, INDEX, 2
    add a7, WEIGHT, a7
    ee.vld.128.ip q1, a7, 0
    ee.vldbc.8.ip q0, INPUT, 1
    ee.vmulas.s8.qacc q1, q0
.Lstore:
    ee.st.qacc_l.l.128.ip OUT, 16
    ee.st.qacc_l.h.32.ip OUT, 16
    ee.st.qacc_h.l.128.ip OUT, 16
    ee.st.qacc_h.h.32.ip OUT, 0
    retw
#else
    esp.zero.qacc
    beqz COUNT, .Lstore
    esp.lp.setup 0, COUNT, .Llast
    lhu a5, 0(INDEX)
    addi INDEX, INDEX, 2
    add a5, WEIGHT, a5
    esp.vld.128.ip q1, a5, 0
    esp.vldbc.8.ip q0, INPUT, 1
.Llast: esp.vmulas.s8.qacc q1, q0
.Lstore:
    esp.st.qacc.l.l.128.ip OUT, 16
    esp.st.qacc.l.h.128.ip OUT, 16
    esp.st.qacc.h.l.128.ip OUT, 16
    esp.st.qacc.h.h.128.ip OUT, 0
    ret
#endif
.size trial_sparse16,.-trial_sparse16

// Dot over input channels in transformed space. The last vector has no prefetch.
.balign 4
.global trial_dot_i16
.type trial_dot_i16,@function
trial_dot_i16:
#ifdef __XTENSA__
    entry sp, 16
    ee.zero.accx
    ee.vld.128.ip q0, a2, 16
    addi a4, a4, -1
    loopnez a4, .Ltail
    ee.vld.128.ip q1, a3, 16
    ee.vmulas.s16.accx.ld.ip q0, a2, 16, q0, q1
.Ltail:
    ee.vld.128.ip q1, a3, 16
    ee.vmulas.s16.accx q0, q1
    rur.accx_0 a2
    retw
#else
    esp.zero.xacc
    esp.vld.128.ip q0, a0, 16
    addi a2, a2, -1
    beqz a2, .Ltail
    esp.lp.setup 0, a2, .Ldot
    esp.vld.128.ip q1, a1, 16
.Ldot: esp.vmulas.s16.xacc.ld.ip q0, a0, 16, q0, q1
.Ltail:
    esp.vld.128.ip q1, a1, 16
    esp.vmulas.s16.xacc q0, q1
    li a3, 0
    esp.srs.s.xacc a0, a3
    ret
#endif
.size trial_dot_i16,.-trial_dot_i16

// Eight independent transformed outputs, with input channels unrolled in eights.
#ifdef __XTENSA__
#define PIE ee
#else
#define PIE esp
#endif
.macro trial_six
    .irp lane,0,2,4
        PIE.vsmulas.s16.qacc.ld.incp q1, WEIGHT, q1, q0, \lane
        PIE.vsmulas.s16.qacc.ld.incp q2, WEIGHT, q2, q0, (\lane+1)
    .endr
.endm
.balign 4
.global trial_wide8
.type trial_wide8,@function
trial_wide8:
#ifdef __XTENSA__
    entry sp, 16
#endif
    PIE.zero.qacc
    PIE.vld.128.ip q0, INPUT, 16
    PIE.vld.128.ip q1, WEIGHT, 16
    PIE.vld.128.ip q2, WEIGHT, 16
    addi INDEX, INDEX, -1
#ifdef __XTENSA__
    loopnez INDEX, .Lwide_tail
#else
    beqz INDEX, .Lwide_tail
    esp.lp.setup 0, INDEX, .Lwide_next
#endif
    trial_six
    PIE.vsmulas.s16.qacc.ld.incp q1, WEIGHT, q1, q0, 6
    PIE.vsmulas.s16.qacc.ld.incp q0, INPUT, q2, q0, 7
.Lwide_next:
    PIE.vld.128.ip q2, WEIGHT, 16
.Lwide_tail:
    trial_six
    PIE.vsmulas.s16.qacc q1, q0, 6
    PIE.vsmulas.s16.qacc q2, q0, 7
#ifdef __XTENSA__
    ee.st.qacc_l.l.128.ip OUT, 16
    ee.st.qacc_l.h.32.ip OUT, 16
    ee.st.qacc_h.l.128.ip OUT, 16
    ee.st.qacc_h.h.32.ip OUT, 0
    retw
#else
    esp.st.qacc.l.l.128.ip OUT, 16
    esp.st.qacc.l.h.128.ip OUT, 16
    esp.st.qacc.h.l.128.ip OUT, 16
    esp.st.qacc.h.h.128.ip OUT, 0
    ret
#endif
.size trial_wide8,.-trial_wide8
