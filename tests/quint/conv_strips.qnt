// NHWC convolution clips each axis independently. An interior run can advance
// the input by stride samples while keeping the filter and row count fixed.
module conv_strips {
  // Each (channel, position) is owned either by a full P4 register tile,
  // the short right edge of a group, or one of the remaining output rows.
  run p4ProjectionTest = assert(Set(4,7,8,9,17,20).forall(rows =>
    Set(6,47,48,49,64).forall(n => Set(1,2).forall(workers => {
      val wave = 4 * workers
      val grouped = rows / wave * wave
      val full = n / 6 * 6
      val ownership = 0.to(rows-1).forall(row => 0.to(n-1).forall(x => {
        val tile = row < grouped and x < full
        val edge = row < grouped and full <= x
        val rest = grouped <= row
        val address = if (tile)
          (4 * (row/4) + row%4) * n + 6 * (x/6) + x%6
          else row * n + x
        all { tile or edge or rest, not(tile and edge), not(tile and rest),
          not(edge and rest), address == row*n + x }
      }))
      ownership and grouped <= rows and full <= n and (grouped/4)%workers == 0
    }))))

  run splitWeightRowTest = assert(Set(1,2,5).forall(left => Set(1,3,7).forall(right =>
    0.to(3).forall(row => {
      val stride = left + right
      val leftCols = range(row*stride,row*stride + left)
      val rightCols = range(left + row*stride, left + row*stride + right)
      leftCols.concat(rightCols) == range(row*stride, (row+1)*stride)
    }))))

  // The row-band API reads the smallest contiguous interval that contains
  // every real input tap for overlapping or adjacent vertical receptive fields.
  pure def clipBand(x, limit) = if (x < 0) 0 else if (x > limit) limit else x
  run inputBandTest = assert(Set(1, 3, 8, 14).forall(height =>
    Set(1, 3).forall(kernel => Set(1, 2).forall(stride => Set(0, 1, 3).forall(pad => {
      val output = (height + 2 * pad - kernel) / stride + 1
      if (height + 2 * pad < kernel or stride > kernel) true
      else 0.to(output - 1).forall(first => 1.to(output - first).forall(count => {
        val begin = clipBand(first * stride - pad, height)
        val end = clipBand((first + count - 1) * stride - pad + kernel, height)
        0.to(height - 1).forall(x =>
          (begin <= x and x < end) ==
            first.to(first + count - 1).exists(y =>
              0.to(kernel - 1).exists(k => y * stride - pad + k == x)))
      }))
    })))))

  // A full 16-lane output can end midway through a larger NHWC pixel.
  // The counted hardware loop must stop at the same store as the end-pointer loop.
  run point16CountTest = assert(1.to(8).forall(pixels =>
    Set(16,32,96).forall(inputStep => Set(16,48,96).forall(outputStep =>
      0.to(outputStep/16-1).forall(block => {
        val base = 16*block
        val end = base + (pixels-1)*outputStep + 16
        range(0, pixels).foldl({ x: 0, y: base, ok: true }, (s, p) => {
          val last = s.y+16 == end
          { x: s.x+inputStep, y: s.y+outputStep,
            ok: s.ok and s.x == p*inputStep and s.y == p*outputStep + base and
              s.x+16 <= (pixels-1)*inputStep+16 and s.y+16 <= end and
              last == (p+1 == pixels) }
        }).ok
      })))))

  // S3 reads two four-float vectors per input channel. The first load
  // advances by four floats and the second by the remaining plane stride.
  pure def project8(stride, offset, width, channels) = {
    val limit = (channels - 1) * stride + offset + width
    0.to(width / 8 - 1).forall(tile => {
      val base = offset + tile * 8
      val last = range(0, 2 * channels).foldl({ addr: base, valid: true }, (s, half) => {
        val expected = base + (half / 2) * stride + (half % 2) * 4
        { addr: s.addr + (if (half % 2 == 0) 4 else stride - 4),
          valid: s.valid and s.addr == expected and s.addr % 4 == 0 and s.addr + 4 <= limit }
      })
      last.valid and base + 8 <= offset + width
    })
  }
  run project8Test = assert(Set(8,12,16,28,32,48).forall(stride =>
    0.to(stride/4-2).forall(start => 1.to((stride-4*start)/8).forall(tiles =>
      Set(1,2,5,58).forall(channels => project8(stride,4*start,8*tiles,channels))))))

  // A padded 3x3 interior tile starts after the clipped left pixel. Follow
  // its input cursor and compare all three horizontal taps to scalar indexing.
  run spatialTileTest = assert(3.to(96).forall(width => Set(1,2).forall(step => {
    val end = (width-2)/step + 1
    val tiles = (end-1)/6
    val cursor = range(0,tiles).foldl({ src: step-1, dst: 1, ok: true }, (s, _) => {
      val stop = s.src + 5*step + 3
      { src: s.src + 6*step, dst: s.dst+6,
        ok: s.ok and stop <= width and 0.to(5).forall(i => 0.to(2).forall(k =>
          s.src+i*step+k == (s.dst+i)*step+k-1)) }
    })
    cursor.ok and cursor.dst <= end and end-cursor.dst < 6 and
      cursor.dst.to(end-1).forall(x => cursor.src+(x-cursor.dst)*step+2 < width) and
      end <= (width-1)/step+1
  })))

  // One 8-byte INT8 load feeds eight MACs into sixteen output lanes.
  // Each pixel restarts the filter cursor, including at an 8-byte offset.
  run halfVectorTest = assert(Set(8,24,40,56).forall(channels =>
    Set(0,8).forall(base => 1.to(5).forall(pixels =>
      0.to(pixels * channels / 8 - 1).forall(b => {
        val x = base + 8*b
        val first = (8*b) % channels
        x % 8 == 0 and x + 8 <= base + pixels * channels and
          0.to(7).forall(lane => {
            val weight = 16 * (first + lane)
            weight % 16 == 0 and weight + 16 <= 16 * channels and
              (x + lane - base) % channels == first + lane
          })
      })))))

  // The depthwise pipeline advances row 0 by two pixels. Its correction
  // lands at the next window, including stride 1 where that correction is negative.
  run depth3Test = assert(Set(16,32,144).forall(ch => Set(1,2).forall(stride =>
    3.to(13).forall(width => {
      val pitch = width*ch
      val step = stride*ch
      val pixels = (width-3)/stride+1
      0.to(pixels-1).forall(p => {
        val base = p*step
        base+2*ch+(step-2*ch) == (p+1)*step and
        0.to(8).forall(t => base+(t/3)*pitch+(t%3)*ch+16 <= 3*pitch)
      })
    }))))

  // A dense strip leaves its input cursor after the final 16-byte tile.
  // Reuse that cursor for the next window, including clipped and overlapping windows.
  run denseCursorTest = assert(Set(16,48).forall(ch => 2.to(3).forall(rows =>
    1.to(3).forall(cols => Set(3,7).forall(width => Set(1,2,5).forall(stride => {
      val pitch = width*ch
      val step = stride*ch
      val pixels = (width-cols)/stride+1
      val extent = (rows-1)*pitch + width*ch
      val correction = step - ((rows-1)*pitch + cols*ch)
      range(0, pixels).foldl({ base: 0, ok: true }, (s, p) => {
        val end = range(0, rows).foldl(s.base, (addr, r) =>
          addr + cols*ch + (if (r+1 == rows) 0 else pitch-cols*ch))
        { base: end + correction, ok: s.ok and s.base == p*step and end <= extent }
      }).ok
    }))))))

  // Across three nine-tap RGB rows, odd rows swap the two weight registers.
  // The second aligned load also sets the rotation for this row before advancing.
  run rgbRowsTest = assert(9.to(32).forall(pitch => 0.to(15).forall(offset => {
    val inputs = range(0, 3).foldl({ addr: offset, ok: true }, (s, row) => {
      val second = s.addr + 16
      val rotation = second % 16
      { addr: second + (if (row == 2) 0 else pitch - 16),
        ok: s.ok and 0.to(8).forall(lane => {
          val index = rotation + lane
          val aligned = if (index < 16) (s.addr/16)*16 else (second/16)*16
          aligned + index%16 == offset + row*pitch + lane
        }) }
    })
    val weights = range(0, 27).foldl({ even: 0, odd: 1, next: 2, ok: true }, (s, tap) => {
      val lane = tap%9
      val useEven = (lane%2 == (tap/9)%2)
      val loaded = tap < 25
      { even: if (loaded and useEven) s.next else s.even,
        odd: if (loaded and not(useEven)) s.next else s.odd,
        next: if (loaded) s.next+1 else s.next,
        ok: s.ok and (if (useEven) s.even else s.odd) == tap and (not(loaded) or s.next < 27) }
    })
    inputs.ok and weights.ok and weights.next == 27
  })))

  pure def ceilDiv(n, d) = (n + d - 1) / d
  pure def lo(x, stride, pad) = if (pad > x * stride) pad - x * stride else 0
  pure def hi(x, w, k, stride, pad) = if (w + pad - x * stride < k) w + pad - x * stride else k
  run windowTest = assert(1.to(12).forall(w => 1.to(w).forall(k => 0.to(k-1).forall(pad =>
    1.to(5).forall(stride => {
      val width = (w + 2 * pad - k) / stride + 1
      val first = ceilDiv(pad, stride)
      val end = (w + pad - k) / stride + 1
      0.to(width-1).forall(x => {
        val stop = if (first <= x and x < end) end else x + 1
        val low = lo(x, stride, pad)
        val high = hi(x, w, k, stride, pad)
        x < stop and stop <= width and low < high and
        x.to(stop-1).forall(p => 0.to(k-1).forall(t => {
          val address = p * stride + t - pad
          all { (low <= t and t < high) == (0 <= address and address < w),
                address == x * stride + low - pad + (p-x)*stride + (t-low) }
        }))
      })
    })
  ))))

  // The first P4 reduction group uses the last one to four lanes of the
  // unrolled loop. An end pointer addresses each weight exactly in order.
  run p4ReductionPrefixTest = assert(1.to(96).forall(k => {
    val first = (k-1)%4+1
    val groups = (k+3)/4
    val addresses = range(0,groups).foldl([], (allWeights,g) => {
      val end = first+4*g
      val lane0 = if (g == 0) 4-first else 0
      range(lane0,4).foldl(allWeights,(xs,i) => xs.append(end-4+i))
    })
    addresses == range(0,k)
  }))

  // A 24-byte row starts at offset zero or eight in its first aligned vector.
  // Its last eight inputs all belong to the second vector after rotation.
  run narrowRowsTest = assert(Set(0,8).forall(offset =>
    offset+24 <= 32 and 0.to(7).forall(lane =>
      offset+16+lane == 16 + (offset+lane)%16)))

  // Addresses below count 16-byte filter vectors. Track the operands of
  // the next even and odd MACs and the post-incrementing load cursor.
  // Reload the first pair from the cached registers at each pixel.
  pure def filterPipeline(tiles, rows, gap, pixels) = {
    val width = 16 * tiles
    val pitch = width + gap
    val extent = (rows - 1) * pitch + width
    val start = { even: 0, odd: 1, cursor: 2, valid: true }
    range(0, pixels * rows * width).foldl(start, (s, i) => {
      val row = (i / width) % rows
      val lane = i % width
      val operand = if (lane % 2 == 0) s.even else s.odd
      val valid = s.valid and operand == row * pitch + lane
      if (lane >= width - 2 and row == rows - 1) {
        // The last two MACs of a pixel have no memory operand.
        if (lane == width - 1) start.with("valid", valid) else s.with("valid", valid)
      } else {
        val addr = s.cursor + (if (lane == width - 2) gap else 0)
        { even: if (lane % 2 == 0) addr else s.even,
          odd: if (lane % 2 == 1) addr else s.odd,
          cursor: addr + 1, valid: valid and addr < extent and addr % pitch < width }
      }
    }).valid
  }

  run filterPipelineTest = assert(1.to(4).forall(tiles => 1.to(3).forall(rows =>
    Set(0, 16, 32).forall(gap => 1.to(3).forall(pixels =>
      filterPipeline(tiles, rows, gap, pixels))))))
}
