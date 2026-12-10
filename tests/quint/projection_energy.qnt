// Signed 20-bit PIE accumulator. The bias includes the final half-up rounding
// offset. Dropping taps at a border or during a partial dot lowers both norms.
module projection_energy {
  pure def sq(x) = x*x
  pure val samples = (-3).to(3)
  pure def bound(x,y,u,v) = {
    val norm = (sq(x)+sq(y)) * (sq(u)+sq(v))
    and {
      norm == sq(x*u+y*v) + sq(x*v-y*u),
      sq(x*u) <= norm, sq(y*v) <= norm, sq(x*u+y*v) <= norm,
    }
  }
  run clippedDotTest = assert(samples.forall(x => samples.forall(y =>
    samples.forall(u => samples.forall(v => bound(x,y,u,v))))))
  // Same-sign inputs can increase the sum with only one sign of weight.
  // For mixed signs the full squared norm is at most twice the larger half.
  run signedPointwiseTest = assert(samples.forall(x => samples.forall(y =>
    samples.forall(u => samples.forall(v => {
      val signs = Set(true,false).map(pos =>
        (if ((u >= 0) == pos) sq(u) else 0) + (if ((v >= 0) == pos) sq(v) else 0))
      val norm = (sq(x)+sq(y)) * signs.fold(0,(a,b) => if (a > b) a else b)
      val limit = if (x*y >= 0) norm else 2*norm
      sq(x*u) <= limit and sq(y*v) <= limit and sq(x*u+y*v) <= limit
    })))))
  // Any prefix of three rows has at most three times the maximum row energy.
  run windowTest = assert(0.to(8).forall(a => 0.to(8).forall(b => 0.to(8).forall(c =>
    a+b+c <= 3*Set(a,b,c).fold(0,(m,x)=>if (x>m) x else m)))))
  run shortFilterTest = assert(0.to(31).forall(taps => {
    val room = 524287 - taps*16384
    room + taps*16384 <= 524287 and 0-room-taps*16384 >= -524288
  }) and 32*16384 > 524287)
  run weightChunkTest = assert(31*sq(-128) <= 524287 and 32*sq(-128) > 524287)
  // For a nonzero filter norm, integer division yields the greatest safe
  // input energy. A zero filter adds nothing for every input.
  run thresholdTest = assert(0.to(12).forall(headroom => 0.to(16).forall(weights =>
    0.to(24).forall(input => (input*weights <= sq(headroom)) ==
        (if (weights == 0) true else input <= sq(headroom)/weights)))))
  // The compiler can publish an unrestricted dense threshold when the
  // rounded bias and every prefix fit for all signed bytes, including -128.
  pure def mag(x) = if (x < 0) 0-x else x
  run unrestrictedDenseTest = {
    val bytes = Set(-128,-1,0,1,127)
    assert(Set(-524287,-524159,0,524159,524160,524287).forall(b =>
      bytes.forall(w => bytes.forall(v => 128*(mag(w)+mag(v)) > 524287-mag(b) or
        bytes.forall(x => bytes.forall(y => {
          val sums = Set(b, b+w*x, b+v*y, b+w*x+v*y)
          sums.forall(s => -524288 <= s and s <= 524287)
        }))))))
  }
  run minByteWitnessTest = assert(524160+127 == 524287 and 524160+(-128)*(-1) > 524287)
  // Omitting the rounded bias from the available budget would accept this dot.
  run biasWitnessTest = assert(sq(1) <= sq(524287) and 524287+1 > 524287)
}
