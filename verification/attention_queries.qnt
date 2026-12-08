// Two workers stage disjoint score/result arrays. The caller scatters only
// live lanes to CHW after each wave joins. This model checks indices, not FP.
module attention_queries {
  pure def smaller(a,b) = if (a < b) a else b

  pure def coverage(heads, queries, chans, keyCount) = {
    val perHead = (queries+3)/4
    val tiles = heads*perHead
    val perJob = smaller(tiles/2,4)
    if (perJob == 0) tiles == 1 else {
      val tileOutput = 4*chans
      val scores = 4*keyCount
      val worker = scores+perJob*tileOutput
      // For every final CHW pixel, find its scatter source, invert its two
      // scratch offsets, then recompute the worker's global source tile.
      0.to(heads*chans*queries-1).forall(dst => {
        val headIndex = dst/(chans*queries)
        val ch = (dst/queries)%chans
        val q = dst%queries
        val tile = headIndex*perHead+q/4
        val base = (tile/(2*perJob))*(2*perJob)
        val count = smaller(tiles-base,2*perJob)
        val half = (count+1)/2
        val i = tile-base
        val job = i/half
        val local = i%half
        val lane = q%4
        val slot = job*worker+scores+local*tileOutput+ch*4+lane
        val offset = slot%worker
        val producedTile = base+(slot/worker)*half+(offset-scores)/tileOutput
        val producedChannel = ((offset-scores)%tileOutput)/4
        val producedQuery = (producedTile%perHead)*4+(offset-scores)%4
        all {
          0 <= job and job < smaller(2,count),
          local < smaller(count-job*half,half) and local < perJob,
          scores <= offset and offset < worker,
          slot < smaller(2,count)*worker,
          producedTile/perHead == headIndex,
          producedQuery == q and producedChannel == ch,
          (producedTile/perHead*chans+producedChannel)*queries+producedQuery == dst
        }
      })
    }
  }

  // 444 shapes: 1..3 heads, 1..37 queries, 1 or 3 output channels and
  // 1 or 7 keys. Includes one head, partial final tiles and odd final waves.
  run scatterTest = assert(1.to(3).forall(h => 1.to(37).forall(q =>
    Set(1,3).forall(c => Set(1,7).forall(k => coverage(h,q,c,k))))))
}
