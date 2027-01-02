"""Gates 0 and 1: real GPU with ray query, same seed -> same image, validation clean, triangle offscreen."""
import subprocess, shutil, sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent / 'lib'))
from harness import *
def triangle(e, w=640, h=480):
    a = np.zeros((h, w, 4), np.float32); B.call('tbTestTriangle', e.h, w, h, a.ctypes.data_as(C.c_void_p)); return a
with gpu_lock():
    g0, g1 = Gate(0, 10), Gate(1, 5)
    def env():
        s = subprocess.run(['vulkaninfo'], capture_output=True, text=True).stdout
        g0.check('vulkaninfo: real GPU', 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU' in s and 'llvmpipe' not in s.split('Device Properties')[0][-400:], next((l.strip() for l in s.splitlines() if 'deviceName' in l), ''))
        for x in ('VK_KHR_acceleration_structure', 'VK_KHR_ray_query'): g0.check(x, x in s)
    g0.run('env', env)
    def render():
        with Engine() as e:
            i = e.info(); g0.check('engine: ray query', i.rayQuery, f'{i.device.decode()} | {i.driver.decode()}')
            a, b = triangle(e), triangle(e); g0.check('same input, same image', np.array_equal(a, b)); g0.check('validation clean', e.info().validationErrors == 0)
            px = a[300, 320, :3]; g1.check('triangle covers center', px.sum() > 0.9 and abs(px.sum() - 1) < 1e-3, px)
            g1.check('background clear', np.allclose(a[5, 5, :3], 0.05)); g1.check('apex red, base green/blue', a[90, 320, 0] > .8 and a[398, 105, 1] > .8 and a[398, 535, 2] > .8)
            write_exr(OUT / 'triangle.exr', a); sheet(RESULTS / 'phase01/triangle.png', [('offscreen triangle, 640x480', a)], 1, 'First headless render: skeleton triangle, validation layers on.')
            g1.check('validation clean', e.info().validationErrors == 0)
    g1.run('render', render)
    def device():
        old = os.environ.get('TAMBORA_DEVICE')
        try:
            os.environ.pop('TAMBORA_DEVICE', None)
            with Engine() as e: name = e.info().device.decode()
            os.environ['TAMBORA_DEVICE'] = name.upper()
            with Engine() as e: g0.check('TAMBORA_DEVICE: a card by its name', e.info().device.decode() == name, name)
            os.environ['TAMBORA_DEVICE'] = '0'
            with Engine() as e: g0.check('TAMBORA_DEVICE: a card by its number', e.info().device, e.info().device.decode())
            os.environ['TAMBORA_DEVICE'] = 'no such card'
            try: Engine().close(); err = None
            except B.TamboraError as x: err = x
            g0.check('TAMBORA_DEVICE: a card that is not there is an error that lists the others', err is not None and err.code == 5 and name in str(err), err)
        finally: os.environ.pop('TAMBORA_DEVICE', None); os.environ.update({'TAMBORA_DEVICE': old} if old is not None else {})
    g0.run('device', device)
    def planted():
        os.environ['TAMBORA_SELFTEST_HAZARD'] = '1'
        try:
            with Engine() as e: triangle(e); n = e.info().validationErrors
        finally: del os.environ['TAMBORA_SELFTEST_HAZARD']
        g0.check('validation catches a planted hazard', n > 0, f'{n} error(s) reported, as intended')
    g0.run('planted', planted)
    def audit():
        p = ROOT / 'docs/SLIPSTREAM_AUDIT.md'  # working notes that are not part of the public repository
        if p.exists(): t = p.read_text(); g1.check('audit written, license noted', 'LGPL' in t and 'ADAPT' in t)
    g1.run('audit', audit)
    ok = [g0.finish(), g1.finish()]
sys.exit(0 if all(ok) else 1)
