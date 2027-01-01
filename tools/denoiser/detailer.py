#!/usr/bin/env python3
"""Turns a checkpoint of the detailer (nafnet3-mesa9600-ema-v1, PyTorch) into the file that the library reads (src/render/detailer.cpp).
detailer.py ema.pt detailer.bin
Half precision, matrices of 16 input x 16 output channels in the order in which the kernels run. Where the next step looks at one pixel, scales and offsets go into it; beta and gamma go into the matrix before."""
import sys
import numpy as np, torch
p = torch.load(sys.argv[1], map_location='cpu', weights_only=True); c = p['model_cfg']
assert p['format'] == 'nafnet3-mesa9600-ema-v1' and (c['channels'], c['enc_blocks'], c['mid_blocks'], c['dec_blocks'], c['expand_in_3x3'], c['hidden_ch'], c['oidn_state_channels'], c['max_delta_pu']) == ([48, 96, 128], [3, 3], 4, [3, 3], True, 4, 4, .85), 'another kind of network'
w = {k: v.double().numpy() for k, v in p['state_dict'].items()}; used, out = set(), []
def get(k): used.add(k); return w[k]
def put(a): a = np.asarray(a, np.float64).ravel(); out.append(np.pad(a, (0, -len(a) % 256)))
def pad(a, axis): n = [(0, 0)] * a.ndim; n[axis] = (0, -a.shape[axis] % 16); return np.pad(a, n)
def rows(b): return np.repeat(pad(b, 0).reshape(-1, 1, 16), 16, 1)                                                       # offsets: 16 equal rows each
def blocks(m): m = pad(pad(m, 0), 1); return m.reshape(m.shape[0] // 16, 16, m.shape[1] // 16, 16).transpose(0, 2, 1, 3)  # [in][out] -> [k][n][16][16]
def join(*a): put(np.concatenate([np.asarray(x, np.float64).ravel() for x in a]))
def point(m, b): join(blocks(m).transpose(1, 0, 2, 3), rows(b))                                                          # [n][k]
def one(k): return get(k + '.weight')[:, :, 0, 0].T, get(k + '.bias')
def norm(k): return get(k + '.weight').ravel(), get(k + '.bias').ravel()
def taps(k): m = get(k + '.weight'); join(*[blocks(m[:, :, y, x].T) for y in (0, 1) for x in (0, 1)], rows(get(k + '.bias')))
def three(m, b): join(np.stack([[blocks(m[:, :, y, x].T) for y in range(3)] for x in range(3)]).transpose(0, 2, 1, 3, 4, 5), rows(b))  # [dx][k][dy][n]
def block(k):
    s, o = norm(k + '.norm1'); join(s, o); three(get(k + '.conv_spat.weight'), get(k + '.conv_spat.bias')); m, b = one(k + '.proj1'); s = get(k + '.beta').ravel(); put(blocks(m * s).transpose(1, 0, 2, 3)); put(rows(b * s))
    m, b = one(k + '.sca.1'); join(blocks(m).transpose(1, 0, 2, 3), b); m, b = one(k + '.ffn1'); s, o = norm(k + '.norm2'); point(m * s[:, None], b + o @ m); m, b = one(k + '.ffn2'); s = get(k + '.gamma').ravel(); point(m * s, b * s)
m = get('stem.weight')[:, :, 0, 0]; join(*[blocks(m[:, t::4].T) for t in range(4)], rows(get('stem.bias')))              # input channel 4 c + 2 dy + dx
for l in '12':
    for i in range(3): block(f'enc{l}.{i}')
    taps('down' + l)
for i in (0, 1, 2, 3, 4):
    if i != 2: block(f'mid.{i}'); continue
    s, o = norm('mid.2.norm'); m = get('mid.2.qkv.weight')[:, :, 0, 0].T; point(m * s[:, None], o @ m); x = get('mid.2.spatial_mix.weight')
    for h in range(12): three(x[32 * h:32 * h + 32], np.zeros(32))
    put(np.frombuffer(np.float32(get('mid.2.temp').ravel()).tobytes(), np.float16)); m, b = one('mid.2.proj'); s = get('mid.2.scale').ravel(); put(blocks(m * s).transpose(1, 0, 2, 3)); put(rows(b * s))
for l in '21':
    u = get(f'up{l}.0.weight')[:, :, 0, 0].T; f, b = one('fuse' + l); n = f.shape[1]; join(*[blocks(u[:, t::4] @ f[:n]) for t in range(4)], blocks(f[n:]), rows(b))  # enlarged, then mixed with the way down: in one step
    for i in range(3): block(f'dec{l}.{i}')
point(*one('head')); assert used == set(w), set(w) - used
a = np.concatenate(out); h = a.astype(np.float16); assert np.isfinite(h).all() and len(h) % 256 == 0
open(sys.argv[2], 'wb').write(b'TBDETL01' + np.uint32([p['step'], len(h) // 256]).tobytes() + h.tobytes()); print(f'{len(h) * 2 / 1e6:.1f} MB, {sum(v.size for v in w.values())} numbers, largest {np.abs(a).max():.2f}, step {p["step"]}')
