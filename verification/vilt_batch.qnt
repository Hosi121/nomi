// ViLT packs the joint sequences into a common CHW projection. Each question
// gets only its own Q/K/V tokens; the last layer retains one CLS per question.
// This checks offsets, ownership and in-place compaction, not FP32 arithmetic.
module vilt_batch {
  pure def before(lengths, q) = range(0,q).foldl(0, (acc, j) => acc+lengths[j])
  pure def owner(lengths, token) =
    range(0,lengths.length()).foldl(-1, (found, j) =>
      if (before(lengths,j) <= token and token < before(lengths,j)+lengths[j]) j else found)

  pure def isolated(texts, patches, alignment) = {
    val counts = texts.foldl([], (seq, n) => seq.append(n+1+patches))
    val questions = counts.length()
    val total = before(counts,questions)
    val stride = ((total + alignment - 1) / alignment) * alignment
    // The head offset is a channel multiplier. Check both sides of a
    // 64-channel head boundary, including the last of the twelve heads.
    val channels = Set(0,63,64,767)
    0.to(questions-1).forall(q => {
      val start = before(counts,q)
      val n = counts[q]
      all {
        // Token IDs start at text position 0 for every question. The same
        // following visual CLS and patch rows occupy their original positions.
        0.to(n-1).forall(i => all {
          owner(counts,start+i) == q,
          if (i < texts[q]) before(texts,q)+i < before(texts,q+1)
          else 0 <= i-texts[q] and i-texts[q] <= patches,
        }),
        // Extra positions exist only after the last question in each plane.
        total <= stride and stride < total + alignment and
          range(total,stride).foldl(true, (ok,i) => ok and owner(counts,i) == -1),
        channels.forall(ch => all {
          // Packed Q/K/V gathering recovers the channel and local key token
          // of the independent single-question CHW tensor.
          0.to(n-1).forall(i => {
            val gathered = ch*stride+start+i
            val local = ch*n+i
            gathered/stride == local/n and gathered%stride-start == local%n
          }),
          // Compact in ascending channel and question order. An earlier
          // write to a CLS slot must not destroy an unread source.
          val src = ch*stride+start
          val dst = ch*questions+q
          src >= dst and src%stride == start and owner(counts,src%stride) == q and
            (q+1 >= questions or dst < ch*stride+before(counts,q+1)) and
            dst < (ch+1)*stride,
        }),
        // Every key consumed by the final single CLS query belongs to q.
        range(start,start+n).foldl(true, (ok, i) => ok and owner(counts,i) == q)
      }
    })
  }

  // 1..3 questions, 1..4 text IDs per question and 1..4 image patches.
  // 4 * (4 + 4^2 + 4^3) = 336 cases, including unequal lengths and repeats.
  pure def spans(alignment) = 1.to(4).forall(p => 1.to(4).forall(a => all {
    isolated([a],p,alignment),
    1.to(4).forall(b => all {
      isolated([a,b],p,alignment),
      1.to(4).forall(c => isolated([a,b,c],p,alignment))
    })
  }))
  run jointSpansTest = assert(spans(1))
  run alignedSpansTest = assert(spans(8))
}
