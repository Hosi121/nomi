// Candidates below have already passed NMS, in descending confidence order.
// A mask is represented by the set of point locations inside it.
module sam_points {
  pure def single(masks, point) =
    range(0, masks.length()).foldl(-1, (best, i) =>
      if (best == -1 and masks[i].contains(point)) i else best)

  pure def batch(masks, points) =
    range(0, masks.length()).foldl(points.foldl([], (r, _) => r.append(-1)), (found, i) =>
      range(0, points.length()).foldl([], (out, j) => out.append(
        if (found[j] == -1 and masks[i].contains(points[j])) i else found[j])))

  run independentTest = {
    val locations = Set(0, 1, 2)
    val subsets = locations.powerset()
    assert(subsets.forall(a => subsets.forall(b => subsets.forall(c =>
      locations.forall(p => locations.forall(q => {
        val masks = [a, b, c]
        batch(masks, [p,q]) == [single(masks, p), single(masks, q)]
      }))))))
  }
}
