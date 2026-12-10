// A small deterministic causal model. A token changes its successors through
// the entire visible history, including KV slots reused after a rejection.
module llm_lookup {
  pure def greedy(ids) = ids.foldl(0, (h, t) => (2*h + t + 1) % 3)
  pure def sequential(ids, count) = range(0, count).foldl(ids, (h, _) => h.append(greedy(h)))

  pure def verify(base, tile) = {
    val physical = base.concat(tile)
    range(0, tile.length()).foldl({ n: 0, next: tile[0] }, (s, i) =>
      if (i == s.n and tile[i] == s.next)
        { n: i + 1, next: greedy(physical.slice(0, base.length() + i + 1)) }
      else s)
  }

  run prefixTest = assert(Set([], [0], [1, 2]).forall(base =>
    0.to(2).forall(a => 0.to(2).forall(b => 0.to(2).forall(c => {
      val tile = [greedy(base), a, b, c]
      val result = verify(base, tile)
      val physical = base.concat(tile)
      val cursor = base.length() + result.n
      val visible = physical.slice(0, cursor)
      val resumed = if (cursor == physical.length()) physical.append(result.next)
                    else physical.replaceAt(cursor, result.next)
      all {
        1 <= result.n and result.n <= tile.length(),
        visible == sequential(base, result.n),
        result.next == greedy(visible),
        result.n == tile.length() or tile[result.n] != result.next,
        resumed.slice(0, cursor + 1) == sequential(base, result.n + 1)
      }
    })))))
}
