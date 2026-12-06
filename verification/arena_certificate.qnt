// Exported FP32 plans use element addresses and inclusive operation lifetimes.
module arena_certificate {
  type Binding = { owner: int, offset: int, start: int, length: int, reserved: int, first: int, last: int }
  pure def peakIs(rows: List[Binding], bound: int): bool = {
    val atStart = rows.indices().map(i => {
      val t = rows[i].first
      rows.foldl(0, (n, a) => n + (if (a.first <= t and t <= a.last) a.reserved else 0))
    })
    atStart.contains(bound) and atStart.forall(n => n <= bound)
  }
  pure def valid(capacity: int, rows: List[Binding]): bool = {
    val ids = rows.indices()
    ids.forall(i => {
      val a = rows[i]
      ids.contains(a.owner) and {
        val root = rows[a.owner]
        and {
          a.first >= 0, a.first <= a.last,
          a.offset >= 0, a.length >= 0, a.start >= 0, a.reserved >= 0,
          a.start + a.length <= capacity, a.start + a.reserved <= capacity,
          root.owner == a.owner, a.start == root.start + a.offset,
          if (i == a.owner) a.offset == 0 and a.length <= a.reserved
          else and {a.reserved == 0, a.offset + a.length <= root.length,
                    root.first <= a.first, a.last <= root.last},
          ids.forall(j => {
            val b = rows[j]
            i == j or a.reserved == 0 or b.reserved == 0 or
            a.last < b.first or b.last < a.first or
            a.start + a.reserved <= b.start or b.start + b.reserved <= a.start
          }),
        }
      }
    })
  }
}
