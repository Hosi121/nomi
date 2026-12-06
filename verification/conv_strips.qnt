// NHWC convolution clips each axis independently. An interior run can advance
// the input by stride samples while keeping the filter and row count fixed.
module conv_strips {
  pure def ceilDiv(n, d) = (n + d - 1) / d
  pure def lo(x, stride, pad) = if (pad > x * stride) pad - x * stride else 0
  pure def hi(x, w, k, stride, pad) = if (w + pad - x * stride < k) w + pad - x * stride else k
  run windowTest = assert(1.to(12).forall(w => 1.to(w).forall(k => 0.to(k-1).forall(pad =>
    1.to(5).forall(stride => {
      val width = (w + 2 * pad - k) / stride + 1
      val first = ceilDiv(pad, stride)
      val end = (w + pad - k) / stride + 1
      0.to(width-1).forall(x => {
        val stop = if (first <= x and x < end) end else x + 1
        val low = lo(x, stride, pad)
        val high = hi(x, w, k, stride, pad)
        x < stop and stop <= width and low < high and
        x.to(stop-1).forall(p => 0.to(k-1).forall(t => {
          val address = p * stride + t - pad
          all { (low <= t and t < high) == (0 <= address and address < w),
                address == x * stride + low - pad + (p-x)*stride + (t-low) }
        }))
      })
    })
  ))))

  // A 24-byte row starts at offset zero or eight in its first aligned vector.
  // Its last eight inputs all belong to the second vector after rotation.
  run narrowRowsTest = assert(Set(0,8).forall(offset =>
    offset+24 <= 32 and 0.to(7).forall(lane =>
      offset+16+lane == 16 + (offset+lane)%16)))
}
