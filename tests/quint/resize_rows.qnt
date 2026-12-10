// Bilinear RGB reads use two source rows; bicubic output retains four horizontal
// sums. Updating a modulo slot must preserve every row still used by this sample.
module resize_rows {
  pure def clampRow(row, height) =
    if (row < 0) 0 else if (row >= height) height - 1 else row

  pure def safe(height, first, count) = {
    val rows = 0.to(count - 1).map(i => clampRow(first + i, height))
    rows.forall(a => rows.forall(b => (a % count != b % count) or a == b))
  }

  // Includes clamped and duplicate samples, one-row grids and both tap widths.
  run slotsTest = assert(1.to(48).forall(h =>
    Set(2,4).forall(count => (0 - count).to(h + count).forall(first =>
      safe(h, first, count)))))
}
