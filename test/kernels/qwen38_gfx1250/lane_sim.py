# SPDX-License-Identifier: Apache-2.0
"""The hand-off code of the stages on the CPU: a kernel function's own source, run on numpy
vectors of 32 lanes instead of being traced.

``load`` takes functions out of a module's source and turns ``if cond:`` on a lane vector into
a lane mask. The model behind them has what the hand-offs use: the LDS of a CTA, the tagged
mailboxes, the cross-lane reads, ``v_cvt_pk_fp8_f32`` (torch's E4M3 conversion). A wait for a
pair nobody has written yet raises ``Pending``: ``run_waves`` starts such a wave again after the
others had their turn, and says so when no wave gets any further (a deadlock). Checked on the
way: one writer a pair, stores inside the region, no cross-lane read under a lane mask.

What it does not model: timing, the WMMAs, the guard, the memory model."""

import ast
from types import SimpleNamespace

import numpy as np
import torch

N = 32
LANE = np.arange(N, dtype=np.int32)
_masks = [np.ones(N, bool)]


class Pending(Exception):
    """A polled pair does not carry the launch's tag yet."""


class V:
    """A value of 32 lanes: int32, float32 or bool."""

    __array_priority__ = 100

    def __init__(self, a):
        self.a = np.broadcast_to(np.asarray(a), (N,)).copy()
        if self.a.dtype.kind in "iu" and self.a.dtype != np.int32:
            self.a = self.a.astype(np.int64).astype(np.int32)
        if self.a.dtype == np.float64:
            self.a = self.a.astype(np.float32)

    def _bin(self, o, f, swap=False):
        o = o.a if isinstance(o, V) else np.asarray(o, self._scalar(o))
        with np.errstate(all="ignore"):
            return V(f(o, self.a) if swap else f(self.a, o))

    def _scalar(self, o):
        if isinstance(o, (bool, np.bool_)):
            return bool
        return np.float32 if self.a.dtype == np.float32 else np.int32

    def select(self, a, b):
        assert self.a.dtype == bool
        return V(np.where(self.a, vec(a).a, vec(b).a))

    def bitcast(self, ty):
        return V(self.a.view(ty.dtype))

    def __invert__(self):
        return V(~self.a)

    def __neg__(self):
        return V(-self.a)

    def __getitem__(self, i):  # a vector of one
        assert i == 0
        return self


for _n, _f in {"add": np.add, "sub": np.subtract, "mul": np.multiply, "truediv": np.divide,
               "floordiv": np.floor_divide, "mod": np.mod, "and": np.bitwise_and, "or": np.bitwise_or,
               "xor": np.bitwise_xor, "lshift": np.left_shift, "rshift": np.right_shift}.items():  # fmt: skip
    setattr(V, f"__{_n}__", lambda s, o, f=_f: s._bin(o, f))
    setattr(V, f"__r{_n}__", lambda s, o, f=_f: s._bin(o, f, True))
for _n, _f in {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal,
               "gt": np.greater, "ge": np.greater_equal}.items():  # fmt: skip
    setattr(V, f"__{_n}__", lambda s, o, f=_f: s._bin(o, f))


def vec(x):
    return x if isinstance(x, V) else V(x)


class _Type:
    def __init__(self, dtype):
        self.dtype = dtype

    def __call__(self, x):
        x = vec(x)
        assert x.a.dtype != np.float32 or self.dtype == np.float32
        return V(x.a.astype(self.dtype))


def _bits(x):
    x = vec(x)
    return x.a.view(np.int32) if x.a.dtype == np.float32 else x.a


class Ptr:
    """An LDS pointer (words) of i32 or f32."""

    def __init__(self, mem, ty, at=0):
        self.mem, self.ty, self.at = mem, ty, at

    def __add__(self, o):
        return Ptr(self.mem, self.ty, o + self.at)


def ptr_load(p, result_type=None):
    assert result_type is None
    return V(p.mem[vec(p.at).a].view(p.ty.dtype).copy())


def ptr_store(v, p):
    words = v if isinstance(v, (list, tuple)) else [v]
    at, on = vec(p.at).a, _masks[-1]
    assert len(words) == 1 or (at[on] % len(words) == 0).all(), "unaligned LDS store"
    for e, w in enumerate(words):
        p.mem[at[on] + e] = _bits(w)[on]


Int32, Float32 = _Type(np.int32), _Type(np.float32)
fx = SimpleNamespace(
    Int32=Int32,
    Float32=Float32,
    min=lambda a, b: V(np.minimum(vec(a).a, vec(b).a)),
    max=lambda a, b: V(np.fmax(vec(a).a, vec(b).a)),
    ptr_load=ptr_load,
    ptr_store=ptr_store,
    Vector=SimpleNamespace(from_elements=lambda e, ty=None: list(e)),
)


def _whole_wave(what):
    assert _masks[-1].all(), f"{what} under a lane mask"


def xshfl(v, off):
    _whole_wave("a cross-lane read")
    return V(vec(v).a[LANE ^ off])


def wave_umax(v):
    _whole_wave("a wave reduction")
    return V(
        np.full(N, _bits(v).view(np.uint32).max()).view(np.uint32).astype(np.int64)
    )


def e4m3(x):
    """fp32 [n] -> E4M3 bytes (uint8), round to nearest even."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return t.to(torch.float8_e4m3fn).view(torch.uint8).numpy()


def cvt_pk_fp8_f32(ty, a, b, old, hi):
    """``v_cvt_pk_fp8_f32``: byte 0 = E4M3(a), byte 1 = E4M3(b) of the chosen half of ``old``."""
    two = e4m3(vec(a).a).astype(np.uint32) | (e4m3(vec(b).a).astype(np.uint32) << 8)
    old = _bits(old).view(np.uint32)
    w = (old & 0xFFFF) | (two << 16) if hi else (old & 0xFFFF0000) | two
    return V(w.view(np.int32))


def bf16_pair(a, b):
    """Two fp32 rounded to a bf16 pair word (nearest even, ``a`` in the low half)."""
    v = np.stack([vec(a).a, vec(b).a], -1).astype(np.float32)
    t = torch.from_numpy(v).to(torch.bfloat16).contiguous().view(torch.int32)
    return V(t.numpy()[:, 0].copy())


class Region:
    """A mailbox region: (value, tag) pairs and who wrote them."""

    def __init__(self, pairs):
        self.val, self.tag = np.zeros(pairs, np.int32), np.zeros(pairs, np.int32)
        self.by = {}


class Mailbox:
    """``c.mb(..)``: a region as one wave sees it."""

    def __init__(self, c, region):
        self.c, self.region = c, region


def mstore(mb, nbytes, i, words, live):
    """``gdn_core._mstore`` of one pair: words ``i``, ``i + 1`` of the ``nbytes`` region (the
    device drops a store past them)."""
    assert len(words) == 2 and nbytes <= 8 * len(mb.region.val)
    at, live = vec(i).a, vec(live).a
    assert (at[live] % 2 == 0).all() and (at[live] * 4 + 8 <= nbytes).all()
    mb.c.store(mb.region, V(at // 2), words[0], words[1], live)


def poll_wave(c, specs):
    """``mix._poll_wave``."""
    assert len(specs[-1]) == 3, "the last spec is one that every lane needs"
    return c.poll(specs)


class Cta:
    """The LDS barriers of a CTA whose 16 waves all run: ``by``: who has arrived where."""

    def __init__(self):
        self.by = {}


class Ctx:
    """What the hand-offs read of ``base.Ctx``, for one wave of one CTA. ``cta``: its
    barriers hold the wave until the other 15 are there (without, they are counted)."""

    def __init__(self, key, M, regions, lds, bid, wave, tag=77, cta=None):
        self.cta = cta
        self.key, self.M, self.regions = key, M, regions
        self.bid, self.wave, self.tag = bid, wave, tag
        self.S, self.R, self.L = key.nreq * key.ntok, key.nreq, key.ntok
        self.lane = V(LANE)
        self.m, self.h = V(LANE % 16), V(LANE // 16)
        self.xs, self.xi = Ptr(lds, Float32), Ptr(lds, Int32)
        self.barriers = 0

    def mb(self, layer, name):
        return Mailbox(self, self.regions[name])

    def barrier(self):
        _whole_wave("a barrier")
        self.barriers += 1
        if self.cta is not None:
            by = self.cta.by
            by[self.barriers, self.wave] = True
            if any((self.barriers, w) not in by for w in range(16)):
                raise Pending

    def store(self, region, pair, word, tag, on):
        on = on & _masks[-1]
        at = vec(pair).a[on]
        assert ((at >= 0) & (at < len(region.val))).all(), "a store outside the region"
        for lane, p in zip(np.nonzero(on)[0], at):
            me = (self.bid, self.wave, int(lane))
            assert region.by.setdefault(int(p), me) == me, f"pair {p}: a second writer"
        region.val[at], region.tag[at] = _bits(word)[on], _bits(tag)[on]

    def put(self, mb, i, v, split=True):
        self.store(mb.region, i, v, self.tag, np.ones(N, bool))

    def poll(self, specs, batch=12):
        _whole_wave("a poll")
        out, late = [], False
        for mb, i, n, *ok in specs:
            region = mb.region
            on = vec(ok[0]).a if ok else np.ones(N, bool)
            at = np.where(on, vec(i).a, 0)
            assert ((at >= 0) & (at + n <= len(region.val))).all()
            assert n == 1 or (at % n == 0).all(), "an unaligned poll"
            words = []
            for e in range(n):
                late = late or bool((region.tag[at + e][on] != self.tag).any())
                words.append(V(np.where(on, region.val[at + e], 0)))
            out.append(words)
        if late:
            raise Pending
        return out


class _When:
    """``if cond:`` of a kernel: a Python branch, or a lane mask."""

    def __call__(self, cond):
        if not isinstance(cond, V):
            if cond:
                yield
            return
        assert cond.a.dtype == bool
        _masks.append(_masks[-1] & cond.a)
        try:
            if _masks[-1].any():
                yield
        finally:
            _masks.pop()


class _Ifs(ast.NodeTransformer):
    def __init__(self):
        self.n = 0

    def visit_If(self, node):
        self.generic_visit(node)
        self.n += 1
        t = f"_cond{self.n}"

        def loop(call, body):
            it = ast.parse(call, mode="eval").body
            return ast.For(ast.Name("_", ast.Store()), it, body, [], None)

        out = [ast.Assign([ast.Name(t, ast.Store())], node.test)]
        out.append(loop(f"_when({t})", node.body))
        if node.orelse:
            out.append(loop(f"_when(_not({t}))", node.orelse))
        return out


def load(module, names, **env):
    """The functions ``names`` of ``module`` on this file's model, as a namespace. What else
    they call comes from ``env``, then from the model, then from the module itself (its
    constants)."""
    with open(module.__file__) as f:
        tree = ast.parse(f.read())
    ns = dict(vars(module))
    ns.update(
        fx=fx, xshfl=xshfl, wave_umax=wave_umax, fresh=lambda x: x, _when=_When(),
        _not=lambda c: ~c if isinstance(c, V) else not c,
        const_expr=bool, range_constexpr=range, _mark=lambda *a: None,
        rocdl=SimpleNamespace(cvt_pk_fp8_f32=cvt_pk_fp8_f32), T=SimpleNamespace(i32=None),
    )  # fmt: skip
    ns.update(env)
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(found) == len(names), (names, [n.name for n in found])
    for fn in found:
        fn.decorator_list = []
        ast.increment_lineno(fn, 0)
        body = ast.fix_missing_locations(
            ast.Module([_Ifs().visit(fn)], type_ignores=[])
        )
        exec(compile(body, module.__file__, "exec"), ns)
    return SimpleNamespace(**{n: ns[n] for n in names})


def kernel_math():
    """The FP8 helpers of the kernel (``base.py``, ``common/ops.py``) on this model."""
    from sgl_amd_mono.common import ops
    from sgl_amd_mono.qwen38_flash_next.gfx1250 import base

    o = vars(load(ops, ["bf_lo", "bf_hi", "bf2_f32", "fp8_pack4"]))
    names = ["bf16_mag", "fp8_scale", "fp8_quant4"]
    return {**o, **vars(load(base, names, **o))}


def run_waves(waves, regions):
    """Run the callables ``waves`` until all have returned; each is started again from its top
    after a ``Pending`` (they only store). A round in which none returns, nothing new is
    written to ``regions`` and no wave has come to another barrier (the ``Cta`` objects among
    them) is a deadlock. -> the rounds it took."""
    left, rounds, state = list(waves), 0, None
    while left:
        rounds += 1
        still = []
        for w in left:
            try:
                w()
            except Pending:
                assert len(_masks) == 1  # (a poll never waits under a mask)
                still.append(w)
        now = (len(still), sum(len(r.by) for r in regions))
        assert not still or now != state, f"deadlock: {len(still)} waves wait"
        state, left = now, still
    return rounds
