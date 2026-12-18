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
    .if \size > 4
        next3 f3,f4,3,\step,\left
    .endif
    .if \size > 5
        next3 f4,f5,4,\step,\left
    .endif
    .if \size > 6
        next3 f5,f6,5,\step,\left
    .endif
    .if \size > 7
        next3 f6,f7,6,\step,\left
    .endif
    .irp i,3,4,5,6,7
        .if \i+1 == \size
            tap3 f\i, f11
            .if !\right || (\step == 2)
                .if \right
                    // With stride two only an odd input width needs right padding.
                    skip_right3 .Lend3\@
                .endif
                sample3 (4*(2+\i*\step-\left))
                tap3 f\i, f12
            .endif
        .endif
    .endr
.Lend3\@:
.endm
