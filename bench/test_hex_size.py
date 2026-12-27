"""Run with python3 -m unittest discover -s bench -p 'test_hex_size.py'."""
import tempfile
import unittest
from pathlib import Path

from hex_size import family, read_map, symbol_name


class MapTests(unittest.TestCase):
    def test_live_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "release.map"
            path.write_text("""# Object files:
[  1] /release/build/my-crate/0123456789abcdef/out/file.o
[ 22] /lib/libcore-0123456789abcdef.rlib(core.o)
# Sections:
0x1000 0x20 __TEXT __text
0x1020 0x20 __TEXT __const
0x1040 0x10 __TEXT __text_cold
# Symbols:
0x1000 0x00 [  1] marker
0x1000 0x0c [  1] full
0x1000 0x08 [  1] alias
0x1010 0x10 [ 22] hot
0x1020 0x18 [ 22] constant
0x1040 0x10 [  1] cold
# Dead Stripped Symbols:
0x100C 0x4 [  1] removed
""")
            sizes, rows, gap, origins = read_map(path)
        self.assertEqual(sizes, {"__text": 32, "__text_cold": 16})
        self.assertEqual([n for _, _, n in rows], ["full", "hot", "cold"])
        self.assertEqual(gap, 4)
        self.assertEqual(origins, {"my-crate": 28, "core": 16})
        self.assertEqual(sum(origins.values()) + gap, sum(sizes.values()))

    def test_families_keep_methods(self):
        self.assertEqual(family("core::ptr::drop_glue::<Vec<Vec<T>>>"), "core::ptr::drop_glue")
        self.assertEqual(family("<Foo<Bar> as baz::Trait<u8>>::run"), "<Foo as baz::Trait>::run")
        self.assertEqual(family("x::f::<fn(u32) -> u16>"), "x::f")

    def test_local_and_promoted_names(self):
        names = {"__wz_sfn_1_abc": "_RNv_example"}
        for name in ("l__RNv_example", "__RNv_example", "l___wz_sfn_1_abc", "___wz_sfn_1_abc"):
            self.assertEqual(symbol_name(name, names), "_RNv_example")
        self.assertEqual(symbol_name("l__RNv_example__wzm617_f6", names), "_RNv_example")
        self.assertEqual(symbol_name("user__wzm617_f6", names), "user__wzm617_f6")


if __name__ == "__main__":
    unittest.main()
