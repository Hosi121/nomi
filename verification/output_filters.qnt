// A compiler may slice the tap-major weight bank on complete groups of 16.
// The same channel stays in the same SIMD lane after partitioning the output.
module output_filters {
  pure def at(ch,tap,taps) = (ch/16*taps+tap)*16+ch%16
  run filtersTest = assert(1.to(4).forall(groups=>1.to(7).forall(taps=>
    0.to(2).forall(first=>0.to(16*groups-1).forall(ch=>0.to(taps-1).forall(t=>
      at(first*16+ch,t,taps)==first*16*taps+at(ch,t,taps)))))))
  run partialBlockWitnessTest = assert(at(8,0,3) != 8*3+at(0,0,3))
}
