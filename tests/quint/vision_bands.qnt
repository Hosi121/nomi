// Lossless BF16 layout and ownership of hidden-channel tiles in a CHW MLP.
// Addresses are in elements; each weight is exactly two bytes in the archive.
module vision_bands {
  pure def packed(outputs, band, row, col) =
    (col / band * outputs + row) * band + col % band

  // For each output row the kernel continues its previous FP32 accumulator.
  // Reconstruct the original input-channel sequence from the packed addresses.
  pure def covers(outputs, hidden, band, row, col) = {
    val a = packed(outputs,band,row,col)
    all {
      0 <= a and a < outputs * hidden,
      (a / band) % outputs == row,
      (a / (outputs * band)) * band + a % band == col,
      a == (col / band) * outputs * band + row * band + col % band,
    }
  }

  run weightsTest = assert(1.to(6).forall(outputs => 1.to(5).forall(band =>
    1.to(5).forall(blocks => 0.to(outputs-1).forall(row =>
      0.to(band*blocks-1).forall(col => covers(outputs,band*blocks,band,row,col)))))))

  // Production geometry, including both ends of every 64-row SD read.
  run siglipTest = assert(0.to(11).forall(b => 0.to(11).forall(g =>
    Set(0,63).forall(r => Set(0,255).forall(k => {
      val row = g * 64 + r
      val col = b * 256 + k
      all {
        covers(768,3072,256,row,col),
        packed(768,256,row,col) == (b*768+g*64)*256 + r*256 + k,
        ((b*768+g*64)*256 + 64*256) <= 768*3072,
      }
    })))))

  // The first eleven heads can borrow the suffix after their own output.
  // The last head has completed all three projections and borrows the input.
  // The widths correspond to every supported image side.
  run headScratchTest = assert(Set(16,64,144,256,400,576,784,1024).forall(n =>
    Set(16,56).forall(cap => 0.to(11).forall(h => {
      val ownEnd = (h + 1) * 64 * n
      val remaining = if (h == 11) 768 * n else 768 * n - ownEnd
      val perQuery = 2 * n + 128
      val requested = if (cap < n) cap else n
      val allowed = remaining / perQuery
      val tile = if (allowed < requested) allowed else requested
      tile > 0 and tile * perQuery <= remaining and
        (h == 11 or ownEnd + tile * perQuery <= 768 * n)
    }))))

  // Two workers process equal-cost independent planes. Sum the work of the
  // longer half at each join. Complete waves have even length, leaving at
  // most one unmatched plane over the entire dispatch.
  run balancedWavesTest = assert(2.to(64).forall(planes => 2.to(23).forall(limit => {
    val wave = if (planes <= limit) planes else limit - limit%2
    val rounds = (planes + wave - 1) / wave
    val slots = range(0,rounds).foldl(0, (acc, i) => {
      val left = planes - i*wave
      val count = if (left < wave) left else wave
      acc + (count + 1)/2
    })
    wave <= limit and slots == (planes+1)/2
  })))
}
