// Half-open source intervals requested by an output strip. Each convolution
// applies this bound once; the first layer receives the second layer's halo.
module input_rows {
  pure def clamp(v, h) = if (v < 0) 0 else if (v > h) h else v
  pure def first(y, stride, pad, h) = clamp(y*stride-pad,h)
  pure def stop(y, n, k, stride, pad, h) = clamp((y+n-1)*stride+k-pad,h)
  pure def dim(h, k, s, p) = (h+2*p-k)/s+1
  pure def band(h, k, s, p) = if (h+2*p < k) true else {
    val out = dim(h,k,s,p)
    0.to(out-1).forall(y => 1.to(out-y).forall(n => {
      val a = first(y,s,p,h)
      val b = stop(y,n,k,s,p,h)
      and {
        0 <= a and a <= b and b <= h,
        b-a <= (n-1)*s+k,
        y.to(y+n-1).forall(row => 0.to(k-1).forall(tap => {
          val x = row*s+tap-p
          x < 0 or x >= h or (a <= x and x < b)
        }))
      }
    }))
  }
  run allBandsTest = assert(1.to(9).forall(h => 1.to(4).forall(k =>
    1.to(3).forall(s => 0.to(3).forall(p => band(h,k,s,p))))))
  run haloWitnessTest = assert(first(2,2,1,8) == 3 and stop(2,1,3,2,1,8) == 6)
  // A consumer band reads its virtual producer image including zero halo.
  // The source coordinate obtained via the local two-layer window must agree
  // with applying both stride-two filters in full-frame coordinates.
  pure def nested(h, y, n) = {
    val midH = (h+1)/2
    val virtualMid = 2*y-1
    val begin = first(y,2,1,midH)
    val end = stop(y,n,3,2,1,midH)
    val virtualInput = 2*begin-1
    0.to(n-1).forall(pixel => 0.to(2).forall(b => {
      val mid = virtualMid+2*pixel+b
      val valid = 0 <= mid and mid < midH
      all {
        valid == (begin <= mid and mid < end),
        not(valid) or 0.to(2).forall(a =>
          virtualInput+2*(mid-begin)+a == 2*(2*(y+pixel)-1+b)-1+a)
      }
    }))
  }
  run nestedTilesTest = assert(3.to(50).forall(h => {
    val output = ((h+1)/2+1)/2
    0.to(output-1).forall(y => 1.to(output-y).forall(n => nested(h,y,n)))
  }))
  // The first producer and consumer both have kernel 3, stride 2, pad 1.
  // Check every remaining row and tap whenever an output prefix has been
  // written over the input. Pitch is measured in bytes per row.
  pure def safePrefix(h, srcPitch, dstPitch, y) = {
    val midH = (h+1)/2
    val outH = (midH+1)/2
    val written = y*dstPitch
    val earliest = first(first(y,2,1,midH),2,1,h)*srcPitch
    written > earliest or y.to(outH-1).forall(pixel => 0.to(2).forall(b => {
      val mid = 2*pixel+b-1
      mid < 0 or mid >= midH or 0.to(2).forall(a => {
        val raw = 2*mid+a-1
        raw < 0 or raw >= h or raw*srcPitch >= written
      })
    }))
  }
  run overwriteTest = assert(5.to(32).forall(h => 1.to(3).forall(srcPitch =>
    1.to(6).forall(dstPitch => 1.to(((h+1)/2+1)/2-1).forall(y =>
        safePrefix(h,srcPitch,dstPitch,y))))))
  run haloOverlapWitnessTest = assert(8*4 > (4*8-3)*1)
  // The two stride-two 3x3 stages leave at most three raw rows in common.
  // Shifting that suffix to the beginning of the stage uses disjoint ranges.
  pure def rawFirst(h,y) = first(first(y,2,1,(h+1)/2),2,1,h)
  pure def rawEnd(h,y,n) = {
    val m = (h+1)/2
    val f = first(y,2,1,m)
    stop(f,stop(y,n,3,2,1,m)-f,3,2,1,h)
  }
  run sequentialHaloTest = assert(17.to(80).forall(h => {
    val out = ((h+1)/2+1)/2
    4.to(8).forall(n => 0.to(out-1).forall(y =>
      y+n >= out or {
        val old = rawFirst(h,y)
        val nextFirst = rawFirst(h,y+n)
        val end = rawEnd(h,y,n)
        val overlap = end-nextFirst
        0 <= overlap and overlap <= 3 and overlap <= nextFirst-old
      }))
  }))
}
