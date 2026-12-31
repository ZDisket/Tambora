"""CPU regressions for what spvbuild.py does to SPIR-V for Metal: switches, fused multiply-adds. Run with the Vulkan SDK on PATH."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from spvbuild import TARGET, fuse_multiply_add, switch_trees, tool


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

    def test_fuse(self):
        def ops(body):
            text = f"""#version 460
                layout(local_size_x=1) in;
                layout(binding=0) buffer Results {{vec4 v[4]; float a, b, c, d;}};
                void main() {{ a = sqrt(a); {body} }}"""
            path = self.root/'fuse.spv'
            subprocess.run([tool('glslc'), '-fshader-stage=compute', '-O0', TARGET, '-', '-o', path], text=True, input=text, check=True)
            code = self.validate(fuse_multiply_add(path.read_bytes()))
            return code.count(' Fma '), code.count('OpFNegate')
        self.assertEqual(ops('d = a * b + c;'), (1, 0))
        self.assertEqual(ops('d = c - a * b;'), (1, 1))
        self.assertEqual(ops('d = a * b - c;'), (1, 1))
        self.assertEqual(ops('v[0] = v[1] * a + v[2] * v[3];'), (1, 0))
        self.assertEqual(ops('v[0] += v[1] * a;'), (1, 0))
        self.assertEqual(ops('float t = a * b; d = t + c;'), (0, 0))  # through a variable: the optimiser may not decide
        self.assertEqual(ops('precise float t = a * b + c; d = t;'), (0, 0))


if __name__ == "__main__":
    unittest.main()
