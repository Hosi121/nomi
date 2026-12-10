// Spatial tiles snapshot a column range in every channel before replacing any
// of those pixels. A depthwise producer snapshots the entire current plane.
module inplace_projection {
  pure def tile(p, width, n) = p / width * width < n
  pure def address(c, p, n) = c*n+p
  run privateTilesTest = assert(1.to(5).forall(ch => 1.to(9).forall(n =>
    1.to(n).forall(width => 0.to(ch*n-1).forall(i => {
      val c = i/n
      val p = i%n
      val start = p/width*width
      val len = if (n-start < width) n-start else width
      and {
        tile(p,width,n),
        0 <= c*len+(p-start), c*len+(p-start) < ch*len,
        0.to(ch-1).forall(k => 0.to(n-1).forall(q =>
          (q/width == p/width) == (start <= address(k,q,n)-k*n and address(k,q,n)-k*n < start+len))),
        0.to(ch*n-1).forall(j => (j/n == c) == (c*n <= j and j < (c+1)*n))
      }
    })))))
  // A live reader of the old input observes the new value if the compiler
  // donates even one operator early.
  run earlyDonationWitnessTest = assert([3, 7].replaceAt(0, 11)[0] != [3, 7][0])
}
