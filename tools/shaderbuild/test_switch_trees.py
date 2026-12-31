"""CPU regressions for the Metal switch transformation. Run with the Vulkan SDK on PATH."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from spvbuild import TARGET, switch_trees, tool


class SwitchTrees(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def compile(self, extra='default: r = 52u; break;', signed=False, fallthrough=False):
        ty = 'int' if signed else 'uint'
        cases = [-17, -2, 0, 4, 8, 24, 33] if signed else [1, 3, 11, 12, 14, 15, 20, 24]
        branches = ''.join(f"case {k}: r = {i}u; {'break;' if i or not fallthrough else ''}\n"
                           for i, k in enumerate(cases))
        text = f"""#version 460
            layout(local_size_x=1) in;
            layout(binding=0) buffer Results {{uint x[];}};
            void main() {{
                uint k = gl_GlobalInvocationID.x;
                {ty} n = {ty}(x[k]);
                if (n == 123456) return;
                uint r = 55u;
                switch (n) {{ {branches} {extra} }}
                x[k] = r;
            }}"""
        path = self.root/'input.spv'
        subprocess.run([tool('glslc'), '-fshader-stage=compute', '-O0', TARGET, '-', '-o', path],
                       text=True, input=text, check=True)
        return path.read_bytes()

    def validate(self, code):
        subprocess.run(['spirv-val', *TARGET.split('='), '-'], input=code, check=True)
        return subprocess.check_output(['spirv-dis', '-'], input=code).decode()

    def test_signed_unsigned_and_grouped(self):
        for signed in (True, False):
            for extra in ('', 'default: r = 52u; break;', 'case 39: case 40: r = 27u; break;'):
                with self.subTest(signed=signed, extra=extra):
                    before = self.compile(signed=signed, extra=extra)
                    after = switch_trees(before)
                    self.assertNotEqual(before, after)
                    self.assertIn('OpULessThan', self.validate(after))

    def test_preserve_fallthrough(self):
        before = self.compile(fallthrough=True)
        self.assertEqual(before, switch_trees(before))
        self.validate(before)

    def test_preserve_phi(self):
        ssa = subprocess.check_output(['spirv-opt', TARGET, '--ssa-rewrite', '-', '-o', '-'],
                                      input=self.compile())
        self.assertIn('OpPhi', self.validate(ssa))
        after = switch_trees(ssa)
        self.validate(after)
        self.assertEqual(ssa, after)


if __name__ == "__main__":
    unittest.main()
