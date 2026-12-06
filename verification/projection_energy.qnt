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
  // Any prefix of three rows has at most three times the maximum row energy.
  run windowTest = assert(0.to(8).forall(a => 0.to(8).forall(b => 0.to(8).forall(c =>
    a+b+c <= 3*Set(a,b,c).fold(0,(m,x)=>if (x>m) x else m)))))
  run weightChunkTest = assert(31*sq(-128) <= 524287 and 32*sq(-128) > 524287)
  // For a nonzero filter norm, integer division yields the greatest safe
  // input energy. A zero filter adds nothing for every input.
  run thresholdTest = assert(0.to(12).forall(headroom => 0.to(16).forall(weights =>
    0.to(24).forall(input => (input*weights <= sq(headroom)) ==
        (if (weights == 0) true else input <= sq(headroom)/weights)))))
  // Omitting the rounded bias from the available budget would accept this dot.
  run biasWitnessTest = assert(sq(1) <= sq(524287) and 524287+1 > 524287)
}
