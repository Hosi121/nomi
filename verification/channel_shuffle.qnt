// Half-open channel ranges. At the start of a round, [0,end) still holds
// the skip channels at their input addresses; channels >=end are in even slots.
module channel_shuffle {
  run backwardsRoundTest = assert(2.to(464).forall(end => {
    val first = (end + 1)/2
    and {
      1 <= first, first < end,
      // CopyBlocks reads [first,end) and writes in [2*first,2*end).
      end <= 2*first,
      first.to(end-1).forall(c => 2*first + 2*(c-first) == 2*c)
    }
  }))
  run interleaveTest = assert(Set(1, 2, 3, 7, 232).forall(channels =>
    0.to(2*channels-1).forall(i => {
      val c = i/2
      and {0 <= c, c < channels, i == 2*c + i%2, (2*c)%2 != (2*c+1)%2}
    })))
  // Spreading forward would overwrite the old value at index 2 before its turn.
  run forwardOverwriteWitnessTest = assert([0, 1, 2, 3].replaceAt(2,1)[2] != 2)
}
