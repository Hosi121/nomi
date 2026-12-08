// EfficientSAM's small-memory image encoder reads each Q/K/V output row
// once per block. Its two MLP projections revisit weights for each token
// strip. The residual update must write each token exactly once.
module prompt_tiles {
  pure def rounded(n, d) = (n + d - 1) / d

  pure def headRows(heads, depth) = {
    val width = heads * depth
    0.to(3 * width - 1).forall(row => {
      val bank = row / width
      val headIndex = (row % width) / depth
      val lane = row % depth
      val first = bank * width + headIndex * depth
      all {
        bank < 3 and headIndex < heads and lane < depth,
        first + lane == row and first + depth <= (bank + 1) * width,
        // Per-head attention emits its channels at this position in the full result.
        headIndex * depth + lane == row % width,
      }
    })
  }

  pure def tokenStrips(n, capacity) = {
    val strips = rounded(n, capacity)
    val width = rounded(n, strips)
    0.to(n - 1).forall(token => {
      val first = (token / width) * width
      val end = if (first + width > n) n else first + width
      all {
        0 < width and width <= capacity,
        first <= token and token < end and end <= n,
        0.to(strips - 1).filter(s => s * width <= token and token < (s + 1) * width).size() == 1,
      }
    })
  }

  run weightsTest = assert(Set(1,3,6).forall(h => Set(1,4,64).forall(d => headRows(h,d))))
  run residualTest = assert(1.to(35).forall(n => 1.to(n+1).forall(cap => tokenStrips(n,cap))))
}
