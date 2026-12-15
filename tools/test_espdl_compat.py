"""Exercise the compatibility rewrites without a quantizer installation."""

import unittest
from types import SimpleNamespace as Obj

from espdl_compat import earlier_add, split_shifts


def value(name, exponent, shape=(1, 2, 2, 16), dtype=3):
    dims = [Obj(value=Obj(dimValue=d, dimType=1)) for d in shape]
    tensor = Obj(elemType=dtype, shape=Obj(dim=dims))
    return Obj(name=name, exponents=[exponent], valueInfoType=Obj(value=tensor))


def graph():
    x, y, z = (value(name, -6) for name in (b"x", b"y", b"z"))
    attrs = [Obj(name=b"quant_type", attrType=3, s=b"S8"), Obj(name=b"activation", attrType=3, s=b"Linear")]
    w = Obj(name=b"w", exponents=[-3], dataType=3)
    conv = Obj(name=b"conv", opType=b"Conv", input=[x.name, w.name], output=[y.name], attribute=attrs)
    add = Obj(name=b"add", opType=b"Add", input=[y.name, x.name], output=[z.name], attribute=attrs[:1])
    return Obj(input=[x], valueInfo=[y], output=[z], initializer=[w], node=[conv, add])


class CompatibilityTests(unittest.TestCase):
    def test_add_preserves_names_and_requires_identical_signed_layouts(self):
        g = graph()
        self.assertEqual(earlier_add(g), ["add"])
        self.assertEqual(g.node[-1].input, [b"x", b"y"])
        self.assertFalse(earlier_add(g))
        for y in [value(b"y", -7), value(b"y", -6, (1, 1, 1, 16)), value(b"y", -6, dtype=5), value(b"y", -6, (0, 16))]:
            g = graph()
            g.valueInfo = [y]
            self.assertFalse(earlier_add(g))
            self.assertEqual(g.node[-1].input, [b"y", b"x"])

    def test_only_negative_scalar_shifts_on_linear_filters_are_split(self):
        g = graph()
        for exponent in [-6, -9]:
            g.valueInfo[0].exponents = [exponent]
            self.assertFalse(split_shifts(g))
        g.valueInfo[0].exponents = [-10]
        g.initializer[0].exponents = [-3, -2]
        self.assertFalse(split_shifts(g))
        g.initializer[0].exponents = [-3]
        g.node[0].attribute[1].s = b"Relu"
        self.assertFalse(split_shifts(g))
        g.node[0].attribute[1].s = b"Linear"
        self.assertEqual(split_shifts(g), ["conv"])
        conv, shift, add = g.node
        self.assertEqual(conv.output, [b"y_acc"])
        self.assertEqual(g.valueInfo[-1].exponents, [-9])
        self.assertEqual(g.valueInfo[0].exponents, [-10])
        self.assertEqual(shift.opType, b"RequantizeLinear")
        self.assertEqual(shift.input, conv.output)
        self.assertEqual(shift.output, [b"y"])
        self.assertEqual(add.input, [b"y", b"x"])
        self.assertEqual([a.name for a in shift.attribute], [b"quant_type"])
        self.assertFalse(split_shifts(g))

    def test_rewrite_cannot_overwrite_an_existing_value(self):
        g = graph()
        g.valueInfo[0].exponents = [-12]
        g.valueInfo.append(value(b"y_acc", -10))
        with self.assertRaisesRegex(ValueError, "collision"):
            split_shifts(g)

    def test_clamping_before_a_left_shift_is_exact(self):
        def sat(n):
            return max(-128, min(127, n))

        for n in [-(1 << 31), *range(-255, 256), (1 << 31) - 1]:
            for k in range(1, 32):
                self.assertEqual(sat(sat(n) << k), sat(n << k))


if __name__ == "__main__":
    unittest.main()
