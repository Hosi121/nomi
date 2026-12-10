// The output channel of a pointwise filter is the group of its depthwise
// consumer. Each tile reads the original filter row and writes its final plane.
module depthwise_tiles {
  run channelAndFilterTest = assert(Set(2, 7, 33, 67, 232).forall(channels =>
    Set(1, 4, 8, 16, 32).forall(width => 0.to(channels-1).forall(ch => {
      val first = ch/width*width
      val count = if (channels-first < width) channels-first else width
      val local = ch-first
      and {
        0 <= local, local < count, first+count <= channels,
        // Contiguous slices of flattened temporal and spatial weight rows.
        Set(1, 9, 18).forall(taps => 0.to(taps-1).forall(t =>
          first*taps + local*taps+t == ch*taps+t)),
        // Consecutive tiles cover each output plane exactly once.
        first <= ch, first+width > ch, first+local == ch
      }
    }))))
}
