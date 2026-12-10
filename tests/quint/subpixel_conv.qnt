// Zero insertion puts data at even coordinates on an odd-sized grid.
// Check both boundaries and every output phase of the subsequent padded 2x2.
module subpixel_conv {
  pure def populated(i, n) = 0 <= i and i < 2*n-1 and i%2 == 0
  run uniqueSourceTest = assert(1.to(9).forall(n => 0.to(2*n-1).forall(o =>
    0.to(1).forall(k => {
      val i = o+k-1
      populated(i,n) == (k == 1-o%2) and
        (populated(i,n) implies i == 2*(o/2))
    }))))
  // Two horizontal phases occupy the output-channel axis of one projection.
  run destinationTest = assert(1.to(6).forall(w => 1.to(4).forall(c =>
    0.to(3).forall(y => 0.to(w-1).forall(x => 0.to(1).forall(dx => 0.to(c-1).forall(ch =>
      y*(2*w*c) + x*(2*c) + dx*c + ch == (y*2*w + 2*x+dx)*c + ch)))))))
}
