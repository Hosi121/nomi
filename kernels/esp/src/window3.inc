// Sample register f13 holds the current center. At stride one, it also
// supplies the next pixel's left weight. At stride two the shared value
// is on the right. tap3 takes an output index and a horizontal tap index.
.macro next3 acc,next,index,step,left
    tap3 \acc, 1
    .if \step == 1
        tap3 \next, 0
        sample3 (4*(2+\index-\left))
        tap3 \acc, 2
    .else
        sample3 (4*(2+2*\index-\left))
        tap3 \acc, 2
        tap3 \next, 0
        sample3 (4*(3+2*\index-\left))
    .endif
.endm

// Skip the missing taps at the edges. With even width and stride two
// the last window is complete.
.macro window3 step,size,left,right
    .if !\left
        sample3 0
        tap3 0, 0
    .endif
    sample3 (4-4*\left)
    next3 0,1,0,\step,\left
    next3 1,2,1,\step,\left
    next3 2,3,2,\step,\left
    .if \size > 4
        next3 3,4,3,\step,\left
    .endif
    .if \size > 5
        next3 4,5,4,\step,\left
    .endif
    .if \size > 6
        next3 5,6,5,\step,\left
    .endif
    .if \size > 7
        next3 6,7,6,\step,\left
    .endif
    .if \size == 12
        next3 7,8,7,\step,\left
        next3 8,9,8,\step,\left
        next3 9,10,9,\step,\left
        next3 10,11,10,\step,\left
    .endif
    .irp i,3,4,5,6,7,11
        .if \i+1 == \size
            tap3 \i, 1
            .if !\right || (\step == 2)
                .if \right
                    skip_right3 .Lend3\@
                .endif
                sample3 (4*(2+\i*\step-\left))
                tap3 \i, 2
            .endif
        .endif
    .endr
.Lend3\@:
.endm
