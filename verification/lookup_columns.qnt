// P4 gathers one aligned word per raw byte. Each bank stores the same four
// signed-index functions transposed across the four bytes of those words.
module lookup_columns {
  pure def signedOffset(raw) = if (raw < 128) raw + 128 else raw - 128
  pure def entry(raw, column) = 4*raw + column
  run allOffsetsTest = assert(0.to(255).forall(raw => 0.to(3).forall(c => {
    val address = entry(raw,c)
    0 <= address and address < 1024 and address/4 == raw and address%4 == c and
      signedOffset(signedOffset(raw)) == raw
  })))
  run lastWordTest = assert(entry(255,3) == 1023 and entry(255,0) + 1 == 1021)
}
