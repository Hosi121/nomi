// The current pixel's center sample is in f13. For stride one it also
// feeds the next pixel's left weight. For stride two the shared sample
// is the one on the right. Advance f13 to the next center.
.macro next3 acc,next,index,step,left
    tap3 \acc, f11
    .if \step == 1
        tap3 \next, f10
        sample3 (4*(2+\index-\left))
        tap3 \acc, f12
    .else
        sample3 (4*(2+2*\index-\left))
        tap3 \acc, f12
        tap3 \next, f10
        sample3 (4*(3+2*\index-\left))
    .endif
.endm

// f0..f7 hold independent output sums. Skip the missing taps at the
// edges. With even width and stride two the last window is complete.
.macro window3 step,size,left,right
    .if !\left
        sample3 0
        tap3 f0, f10
    .endif
    sample3 (4-4*\left)
    next3 f0,f1,0,\step,\left
    next3 f1,f2,1,\step,\left
    next3 f2,f3,2,\step,\left
    .if \size >= 6
        next3 f3,f4,3,\step,\left
        next3 f4,f5,4,\step,\left
    .endif
    .if \size == 8
        next3 f5,f6,5,\step,\left
        next3 f6,f7,6,\step,\left
        tap3 f7, f11
    .elseif \size == 6
        tap3 f5, f11
    .else
        tap3 f3, f11
    .endif
    .if (\step == 2) || (!\right)
        sample3 (4*(2+(\size-1)*\step-\left))
        .if \size == 8
            tap3 f7, f12
        .elseif \size == 6
            tap3 f5, f12
        .else
            tap3 f3, f12
        .endif
    .endif
.endm
