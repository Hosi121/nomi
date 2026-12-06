// The fused 1x1 convolution visits a coarse pixel once, then writes its four
// fine pixels. Projecting the coarse input before the dense input is exact
// because the validated bias and sum of absolute products fit in int32.
module nearest_projection {
  pure def parent(pixel, width) = (pixel / width / 2) * (width / 2) + (pixel % width) / 2
  pure def children(coarse, width) = {
    val top = coarse / (width / 2) * 2 * width + coarse % (width / 2) * 2
    Set(top, top + 1, top + width, top + width + 1)
  }
  run indicesTest = assert(1.to(8).forall(cw => 1.to(8).forall(ch => {
    val width = 2 * cw
    val fine = 0.to(4 * cw * ch - 1)
    val low = 0.to(cw * ch - 1)
    low.forall(c => children(c, width).size() == 4 and
      children(c, width).forall(p => fine.contains(p) and parent(p, width) == c)) and
    fine.forall(p => children(parent(p, width), width).contains(p))
  })))
}
