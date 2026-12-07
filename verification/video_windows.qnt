// One slot per absolute time modulo capacity. Values describe the three
// input frames used by a temporal convolution, including clipped boundaries.
module video_windows {
  pure def taps(start: int, time: int, center: int): Set[int] =
    (center-1).to(center+1).filter(f => start <= f and f < start+time)

  pure def verifyWindow(time: int, k: int, old: int, hop: int): bool = {
    val start = old + hop
    val saved = (old+time-1-k).to(old+time-2)
    val nextSaved = (start+time-1-k).to(start+time-2)
    val hits = saved.intersect((start+1).to(start+time-2))
    // Every accepted hit sees the same real taps in both clips.
    // A preceding fresh write must not clobber a slot that is still needed.
    all {
      hits.forall(f => taps(old,time,f) == taps(start,time,f)),
      hits.forall(f => nextSaved.exclude(hits).forall(w => w >= f or w%k != f%k)),
      nextSaved.forall(f => nextSaved.forall(g => f == g or f%k != g%k)),
      // Boundary clipping matters even when an absolute sample was saved.
      saved.contains(start) implies taps(old,time,start) != taps(start,time,start)
    }
  }

  run cacheScheduleTest = assert(4.to(16).forall(time =>
    1.to(time-3).forall(k => Set(0,1,7).forall(old =>
      1.to(time+1).forall(hop => verifyWindow(time,k,old,hop))))))
}
