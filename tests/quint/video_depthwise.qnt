// Each job owns one spatial output plane. Map the clipped temporal interval
// back to the original pad-one taps, including even-length stride-two edges.
module video_depthwise {
  run temporalWindowsTest = assert(1.to(16).forall(time => Set(1, 2).forall(stride => {
    val outTime = (time + stride - 1)/stride
    0.to(outTime-1).forall(ot => {
      val center = ot*stride
      val first = if (center == 0) 0 else center-1
      val last = if (center+1 < time) center+1 else time-1
      val actual = first.to(last).map(it => (it, it+1-center))
      val expected = 0.to(2).filter(k => 1 <= center+k and center+k <= time)
        .map(k => (center+k-1, k))
      actual == expected
    })
  })))
  run planeOwnershipTest = assert(1.to(8).forall(times =>
    Set(1, 3, 24, 58).forall(channels =>
      0.to(times*channels-1).forall(job =>
        job/times < channels and job%times < times and (job/times)*times+job%times == job))))
}
