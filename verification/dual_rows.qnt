// The two jobs own disjoint output rows. The next operator may reuse the
// source only after both jobs have published their outputs.
module dual_rows {
  pure def partition(h, w, group) = {
    val split = h / group / 2 * group
    or {
      h % group != 0 or split == 0,
      and {
        split < h, split % group == 0,
        0.to(h*w-1).forall(i => (i < split*w) == (i/w < split)),
        group != 2 or (w % 2 == 0 and split.to(h-1).forall(y =>
          0.to(w-1).forall(x =>
            (y/2)*(w/2)+x/2 == split*w/4 + ((y-split)/2)*(w/2)+x/2)))
      }
    }
  }
  run bandsTest = assert(1.to(13).forall(h => 1.to(7).forall(w =>
    partition(h,w,1) and (w % 2 != 0 or partition(h,w,2)))))
  run nearestBoundaryWitnessTest = assert((3*4)/4 != (3/2)*(4/2))

  // Valid 1-D convolution, partitioned between two tasks at an output
  // pixel. Source windows may overlap; each local tap reads the original
  // sample and no task writes its neighbour's output.
  pure def columnWindow(width, kernel, stride) = {
    val pixels = (width-kernel)/stride+1
    val split = pixels/2
    split == 0 or 0.to(1).forall(task => {
      val first = if (task == 0) 0 else split
      val count = if (task == 0) split else pixels-split
      val offset = first*stride
      val inputCount = (count-1)*stride+kernel
      offset+inputCount <= width and 0.to(count-1).forall(i =>
        (first+i < split) == (task == 0) and 0.to(kernel-1).forall(tap =>
          i*stride+tap < inputCount and offset+i*stride+tap == (first+i)*stride+tap))
    })
  }
  run columnWindowTest = assert(1.to(24).forall(width => 1.to(width).forall(kernel =>
    1.to(4).forall(stride => columnWindow(width,kernel,stride)))))

  // On an odd-height pointwise map the old row split leaves one entire
  // row of imbalance. The pixel split leaves at most one output position.
  run pointwiseBalanceTest = assert(3.to(13).forall(h => 2.to(16).forall(w =>
    h % 2 == 0 or {
      val pixels = h*w
      val first = pixels/2
      val oldFirst = (h/2)*w
      pixels-2*first <= 1 and pixels-2*oldFirst == w and
        0.to(h-1).forall(y => 0.to(w-1).forall(x => {
          val i = y*w+x
          val start = if (i < first) 0 else first
          val count = if (i < first) first else pixels-first
          val local = i-start
          0 <= local and local < count and (start+local)/w == y and (start+local)%w == x
        }))
    })))

  var pending: Set[int]
  var consumed: Set[int]
  var reused: bool
  var stale: bool
  action init = all {pending'=Set(0,1), consumed'=Set(), reused'=false, stale'=false}
  action finish = {
    nondet core = pending.oneOf()
    all {
      pending'=pending.exclude(Set(core)), consumed'=consumed.union(Set(core)),
      reused'=reused, stale'=(stale or reused),
    }
  }
  action release(early: bool): bool = all {
    not(reused), if (early) consumed.contains(0) else pending == Set(),
    reused'=true, pending'=pending, consumed'=consumed, stale'=stale,
  }
  action idle = all {
    reused, pending == Set(), pending'=pending, consumed'=consumed, reused'=reused, stale'=stale
  }
  action step = any {finish, release(false), idle}
  action brokenStep = any {finish, release(true), idle}
  val exclusive = pending.intersect(consumed) == Set() and pending.union(consumed) == Set(0,1)
  val fresh = not(stale)
}
