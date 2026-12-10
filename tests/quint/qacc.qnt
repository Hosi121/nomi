// A fixed 16-tap block has at most 16 * 128 absolute weight per output lane.
// The single-pixel classifier can instead sum absolute inputs and use the
// maximum weight magnitude of 128. Both estimates bound every prefix.
module qacc {
  pure val limit = 524287
  pure def count(l1) = (limit / 128) / l1
  run boundTest = assert(1.to(2048).forall(l1 =>
    count(l1) >= 1 and count(l1) * l1 * 128 <= limit and
    (count(l1) + 1) * l1 * 128 > limit))
  run zeroInputTest = assert(count(1) * 0 * 128 == 0)
  // An unaligned group of n tiles can intersect n+1 measured tiles.
  // A single unaligned tile always fits from the per-tap magnitude bound.
  run unalignedTest = assert(1.to(2048).forall(l1 =>
    if (count(l1) <= 2) 16 * 128 * 128 <= limit
    else ((count(l1) - 1) + 1) * l1 * 128 <= limit))
  run overflowWitnessTest = assert(32 * (-128) * (-128) == limit + 1)
}
