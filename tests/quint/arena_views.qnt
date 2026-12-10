// A producer owns three contiguous cells. A split/reshape can expose a view
// of a view. Readers at the final use must still see the producer's bytes.
module arena_views {
  pure val cells = 0.to(2)
  pure val produced = Map(0 -> 10, 1 -> 11, 2 -> 12)
  var memory: int -> int
  var phase: int
  var first: int
  var last: int
  var relativeFirst: int
  var relativeLast: int
  var observed: int
  var observedAt: int

  action init = all {
    memory' = produced, phase' = 0, first' = 0, last' = 2,
    relativeFirst' = 0, relativeLast' = 2, observed' = 0, observedAt' = 0,
  }
  action publish = {
    nondet a = cells.oneOf()
    nondet b = a.to(2).oneOf()
    nondet c = 0.to(b-a).oneOf()
    nondet d = c.to(b-a).oneOf()
    all {
      phase == 0, phase' = 1, first' = a, last' = b,
      relativeFirst' = c, relativeLast' = d, memory' = memory,
      observed' = observed, observedAt' = observedAt,
    }
  }
  val begin = first + relativeFirst
  val end = first + relativeLast
  // A mutable destination may be allocated before the final consumer reads.
  // Holding the whole owner (as the compiler does) is also sufficient.
  action allocate(earlyRelease: bool): bool = {
    nondet slot = cells.oneOf()
    all {
      phase == 1, earlyRelease or slot < begin or slot > end,
      phase' = 2, memory' = memory.set(slot, 99),
      first' = first, last' = last, relativeFirst' = relativeFirst,
      relativeLast' = relativeLast, observed' = observed, observedAt' = observedAt,
    }
  }
  action read = {
    nondet slot = begin.to(end).oneOf()
    all {
      phase == 1 or phase == 2, phase' = 3, memory' = memory,
      observedAt' = slot, observed' = memory.get(slot),
      first' = first, last' = last, relativeFirst' = relativeFirst, relativeLast' = relativeLast,
    }
  }
  action reuse = {
    nondet slot = cells.oneOf()
    all {
      phase == 3, phase' = 3, memory' = memory.set(slot, 99),
      observedAt' = observedAt, observed' = observed,
      first' = first, last' = last, relativeFirst' = relativeFirst, relativeLast' = relativeLast,
    }
  }
  action step = any { publish, allocate(false), read, reuse }
  action brokenStep = any { publish, allocate(true), read, reuse }
  val bounded = 0 <= first and first <= begin and begin <= end and end <= last and last <= 2
  val correctRead = phase != 3 or observed == produced.get(observedAt)
}
