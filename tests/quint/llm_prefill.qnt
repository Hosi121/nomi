// A nonnegative event identifies an input address in one projection row.
// A negative event applies a block's scale to that token's partial sum.
module llm_prefill {
  pure def reference(token, cols) = range(0, cols).foldl([], (trace, col) => {
    val withProduct = trace.append(token * cols + col)
    if (col % 32 == 31 or col + 1 == cols) withProduct.append(-1 - col / 32) else withProduct
  })

  pure def tiled(tokens, cols) = {
    val empty = range(0, tokens).foldl([], (rows, _) => rows.append([]))
    range(0, (cols + 31) / 32).foldl(empty, (traces, block) => {
      val base = 32 * block
      val count = if (cols - base < 32) cols - base else 32
      val width = if (count == 32) 4 else 1
      range(0, (tokens + width - 1) / width).foldl(traces, (rows, group) => {
        val first = group * width
        val n = if (tokens - first < width) tokens - first else width
        // Four lanes visit a column together. The remaining tokens run one at a time.
        val products = range(0, n * count).foldl(rows, (acc, i) => {
          val token = first + (if (n == 4) i % 4 else i / count)
          val col = base + (if (n == 4) i / 4 else i % count)
          acc.replaceAt(token, acc[token].append(token * cols + col))
        })
        range(first, first + n).foldl(products, (acc, token) =>
          acc.replaceAt(token, acc[token].append(-1 - block)))
      })
    })
  }

  pure def exact(tokens, cols) = {
    val traces = tiled(tokens, cols)
    traces.length() == tokens and traces.indices().forall(token => traces[token] == reference(token, cols))
  }

  run tilesAndTailsTest = assert(1.to(9).forall(tokens =>
    Set(1, 31, 32, 33, 63, 64, 65).forall(cols => exact(tokens, cols))))
  run japanesePromptLengthsTest = assert(Set(35, 43, 50).forall(tokens => exact(tokens, 64)))
  run movedScaleTest = assert(tiled(4, 33)[0] != range(0, 33).append(-1).append(-2))
}
