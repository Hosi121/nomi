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
  type Donation = { src: int, dst: int, last_read: int, start: int, length: int }
  pure def safeWrite(rows: List[Binding], write: Donation): bool = {
    val ids = rows.indices()
    ids.contains(write.src) and ids.contains(write.dst) and {
      val source = rows[write.src]
      val dest = rows[write.dst]
      val owner = rows[dest.owner]
      and {
        write.src != write.dst, ids.contains(dest.owner), dest.owner != write.dst,
        source.owner == dest.owner, source.start == dest.start, source.length == dest.length,
        write.last_read == dest.first, source.first < dest.first,
        write.start >= owner.start + owner.length, write.length > 0,
        write.start + write.length <= owner.start + owner.reserved,
        ids.forall(i => {
          val other = rows[i]
          other.owner != dest.owner or i == dest.owner or i == write.dst or
            i == write.src or other.last < dest.first or other.first > dest.first
        })
      }
    }
  }
  type Shuffle = { src: int, dst: int, scratch: int, last_read: int }
  pure def safeShuffle(rows: List[Binding], r: Shuffle): bool = {
    val ids = rows.indices()
    and {ids.contains(r.src), ids.contains(r.dst), ids.contains(r.scratch)} and {
      val src = rows[r.src]
      val dst = rows[r.dst]
      val tmp = rows[r.scratch]
      and {
        r.src != r.dst, dst.owner != r.dst, src.owner == dst.owner,
        src.offset == 0, dst.offset == 0, src.length == dst.length,
        rows[src.owner].length == src.length, src.first <= dst.first,
        r.last_read == dst.first, tmp.first == dst.first, tmp.last == dst.first,
        tmp.owner == r.scratch, tmp.owner != dst.owner, 2*tmp.length == dst.length,
        ids.forall(i => i == src.owner or i == r.src or i == r.dst
          or rows[i].owner != src.owner or rows[i].last < dst.first or rows[i].first > dst.first)
      }
    }
  }
}
