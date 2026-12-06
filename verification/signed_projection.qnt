// Non-positive and non-negative filter sums yield an interval for all
// prefixes, even when padding drops arbitrary taps. The measured input
// interval includes zero; a dropped term is equivalent to input zero.
module signed_projection {
  pure def lower(w, lo, hi) = if (w < 0) w * hi else w * lo
  pure def upper(w, lo, hi) = if (w < 0) w * lo else w * hi
  pure def between(v, lo, hi) = lo <= v and v <= hi
  run prefixTest = assert((-3).to(0).forall(lo => 0.to(3).forall(hi =>
    (-3).to(3).forall(w => (-3).to(3).forall(z => {
      val minSum = lower(w,lo,hi) + lower(z,lo,hi)
      val maxSum = upper(w,lo,hi) + upper(z,lo,hi)
      lo.to(hi).forall(a => lo.to(hi).forall(b =>
        between(a*w,minSum,maxSum) and between(b*z,minSum,maxSum) and
        between(a*w+b*z,minSum,maxSum)))
    }))
  )))
  run accumulatorLimitTest = assert(4096 * (-128) == -524288 and 4096 * 127 <= 524287)
  // Using the lower input bound for a negative weight understates the negative range.
  run signWitnessTest = assert((-3)*3 < (-3)*(-1))
}
