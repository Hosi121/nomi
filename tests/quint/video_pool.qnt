// A convolution sample at i contributes to each pool window centered at 2*j
// within one step. Check boundary clipping and safe horizontal row reuse.
module video_pool {
  run windowsTest = assert(1.to(33).forall(n => {
    val out = (n+1)/2
    0.to(n-1).forall(i => 0.to(out-1).forall(j =>
      (i/2 <= j and j < (i+1)/2+1) == (2*j-1 <= i and i <= 2*j+1)))
  }))
  run rowReuseTest = assert(1.to(33).forall(n =>
    0.to((n-1)/2).forall(j => 0.to((n-1)/2).forall(later =>
      later <= j or j < 2*later-1))))
  // One tile owns up to 128 new convolution samples. The first left tap
  // of every subsequent tile is precisely the value carried from its predecessor.
  run tileTapsTest = assert(Set(1, 2, 3, 127, 128, 129, 130, 255, 256, 257).forall(w =>
    0.to((w-1)/2).forall(j => {
      val first = (j/64)*128
      val limit = if (first+128 < w) first+128 else w
      val mid = 2*(j%64)
      all { first+mid == 2*j, first+mid < limit,
            j == 0 or (if (mid == 0) first-1 else first+mid-1) == 2*j-1,
            (first+mid+1 < limit) == (2*j+1 < w) }
    })))
  run historyTest = assert(1.to(32).forall(t => 0.to(t-1).forall(center => {
    val live = 0.to(t-1).filter(f => center-1 <= f and f <= center+1)
    live.forall(a => live.forall(b => a == b or a%3 != b%3))
  })))
}
