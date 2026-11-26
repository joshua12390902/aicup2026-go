"""Re-implementation of the BTNetwork of Chen, Shih & Wu (ICLR 2025, "Strength Estimator"; models from
https://rlg.iis.sinica.edu.tw/papers/strength-estimator, GPL-3.0 -- disclose in the report).
The released files are TorchScript archives. They are never loaded with torch.jit.load: only their raw tensors are read,
through an unpickler that refuses everything except tensor rebuilding, and copied into the modules defined here, so no code from the archive runs."""
import collections, pickle, zipfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

_DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'LongStorage': np.int64, 'IntStorage': np.int32, 'HalfStorage': np.float16, 'BoolStorage': np.bool_, 'ByteStorage': np.uint8}


class _Obj:
    state = None
    def __setstate__(self, s): self.state = s


def _rebuild(storage, offset, size, stride, *rest):
    n = int(np.prod(size)) if len(size) else 1
    want = []; acc = 1
    for s in reversed(size): want.insert(0, acc); acc *= s
    assert list(stride) == want or n <= 1, ('non-contiguous tensor', size, stride)
    return torch.from_numpy(np.array(storage[offset:offset + n]).reshape(size))


class _Reader(pickle.Unpickler):
    def __init__(self, f, z, prefix):
        super().__init__(f); self.z, self.prefix = z, prefix

    def find_class(self, mod, name):
        if mod.startswith('__torch__.'): return type(name, (_Obj,), {})  # empty container, never the archive's class
        if (mod, name) == ('torch._utils', '_rebuild_tensor_v2'): return _rebuild
        if (mod, name) == ('collections', 'OrderedDict'): return collections.OrderedDict
        if mod == 'torch' and name in _DT: return name
        if mod == 'torch.jit._pickle' and name in ('build_intlist', 'build_doublelist', 'build_boollist', 'build_tensorlist', 'build_intlist_tuple'): return lambda x: x  # own identity, these only wrap lists
        if mod == 'torch.jit._pickle' and name == 'restore_type_tag': return lambda x, _: x
        raise pickle.UnpicklingError(f'refused global {mod}.{name}')

    def persistent_load(self, pid):
        assert pid[0] == 'storage'
        return np.frombuffer(self.z.read(f'{self.prefix}data/{pid[2]}'), _DT[pid[1]])


def read_tensors(path):
    """{dotted parameter name: tensor} of a TorchScript archive, read as plain data."""
    z = zipfile.ZipFile(path); name = next(n for n in z.namelist() if n.endswith('/data.pkl')); prefix = name[:-len('data.pkl')]
    with z.open(name) as f: root = _Reader(f, z, prefix).load()
    out = {}
    def walk(o, pre):
        if isinstance(o, _Obj): walk(o.state, pre)
        elif isinstance(o, dict):
            for k, v in o.items(): walk(v, pre + str(k) + '.')
        elif torch.is_tensor(o): out[pre[:-1]] = o
    walk(root, '')
    return out


class _Block(nn.Module):
    def __init__(self, ch):
        super().__init__(); self.conv1 = nn.Conv2d(ch, ch, 3, padding=1); self.bn1 = nn.BatchNorm2d(ch); self.conv2 = nn.Conv2d(ch, ch, 3, padding=1); self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        return F.relu(x + self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class _Head(nn.Module):
    def __init__(self, ch, out_ch, hidden, out):
        super().__init__(); self.conv = nn.Conv2d(ch, out_ch, 1); self.bn = nn.BatchNorm2d(out_ch); self.n = out_ch * 361
        if hidden: self.fc1 = nn.Linear(self.n, hidden); self.fc2 = nn.Linear(hidden, out)
        else: self.fc = nn.Linear(self.n, out)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x))).view(-1, self.n)
        return self.fc2(F.relu(self.fc1(x))) if hasattr(self, 'fc1') else self.fc(x)


class SENet(nn.Module):
    """18 planes -> {'score': beta [B], 'policy_logit': [B, 362], 'value': [B]}."""
    def __init__(self, path):
        super().__init__(); T = read_tensors(path); ch = T['conv.weight'].shape[0]; nb = 1 + max(int(k.split('.')[1]) for k in T if k.startswith('residual_blocks.'))
        self.conv = nn.Conv2d(T['conv.weight'].shape[1], ch, 3, padding=1); self.bn = nn.BatchNorm2d(ch); self.residual_blocks = nn.ModuleList(_Block(ch) for _ in range(nb))
        self.policy = _Head(ch, T['policy.conv.weight'].shape[0], 0, T['policy.fc.weight'].shape[0]); self.score = _Head(ch, T['score.conv.weight'].shape[0], T['score.fc1.weight'].shape[0], 1)
        self.value = _Head(ch, T['value.conv.weight'].shape[0], T['value.fc1.weight'].shape[0], T['value.fc2.weight'].shape[0])
        own = self.state_dict(); missing = [k for k in own if k not in T]; assert not missing, missing[:8]
        for k, v in own.items():
            assert v.shape == T[k].shape, (k, v.shape, T[k].shape); v.copy_(T[k])
        self.unused = sorted(k for k in T if k not in own)

    def forward(self, x):
        h = F.relu(self.bn(self.conv(x)))
        for b in self.residual_blocks: h = b(h)
        return self.score(h)[:, 0], self.policy(h), torch.tanh(self.value(h))[:, 0]
