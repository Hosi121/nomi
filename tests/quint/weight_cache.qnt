// A cached suffix contains the original byte at fileSize - cached + index.
module weight_cache {
  pure def diskBytes(boundary, offset, count) =
    if (offset >= boundary) 0 else if (boundary - offset < count) boundary - offset else count

  pure def exact(fileSize, cached, offset, count, fromDisk) = {
    val boundary = fileSize - cached
    val inCache = if (offset < boundary) 0 else offset - boundary
    all {
      0 <= fromDisk and fromDisk <= count,
      0.to(count - 1).forall(i =>
        if (i < fromDisk) offset + i < boundary
        else {
          val index = inCache + i - fromDisk
          0 <= index and index < cached and boundary + index == offset + i
        })
    }
  }

  run everyIntervalTest = assert(0.to(12).forall(fileSize => 0.to(fileSize).forall(cached =>
    0.to(fileSize).forall(start => 0.to(fileSize - start).forall(n =>
      exact(fileSize, cached, start, n, diskBytes(fileSize - cached, start, n)))))))

  run crosses4GiBTest = assert(exact(4294967300, 4, 4294967294, 4, diskBytes(4294967296, 4294967294, 4)))
  // Reading one extra cached byte from disk would return valid data but waste I/O.
  run redundantReadTest = assert(not(exact(8, 4, 2, 4, 3)))
}
