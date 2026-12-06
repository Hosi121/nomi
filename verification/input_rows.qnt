// Half-open source intervals requested by an output strip. Each convolution
// applies this bound once; the first layer receives the second layer's halo.
module input_rows {
  pure def clamp(v, h) = if (v < 0) 0 else if (v > h) h else v
  pure def first(y, stride, pad, h) = clamp(y*stride-pad,h)
  pure def stop(y, n, k, stride, pad, h) = clamp((y+n-1)*stride+k-pad,h)
  pure def dim(h, k, s, p) = (h+2*p-k)/s+1
  pure def band(h, k, s, p) = if (h+2*p < k) true else {
    val out = dim(h,k,s,p)
    0.to(out-1).forall(y => 1.to(out-y).forall(n => {
      val a = first(y,s,p,h)
      val b = stop(y,n,k,s,p,h)
      and {
        0 <= a and a <= b and b <= h,
        b-a <= (n-1)*s+k,
        y.to(y+n-1).forall(row => 0.to(k-1).forall(tap => {
          val x = row*s+tap-p
          x < 0 or x >= h or (a <= x and x < b)
        }))
      }
    }))
  }
  run allBandsTest = assert(1.to(9).forall(h => 1.to(4).forall(k =>
    1.to(3).forall(s => 0.to(3).forall(p => band(h,k,s,p))))))
  run haloWitnessTest = assert(first(2,2,1,8) == 3 and stop(2,1,3,2,1,8) == 6)
}
