"""Gym-free observation layout and fixed-width little-endian wire codec."""

import struct
from math import prod

import jax
import numpy as np

# Stable wire codes; native 64-bit leaves require JAX x64 support.
DTYPES = tuple(map(np.dtype, ('bool', 'uint8', 'int8', 'uint16', 'int16',
                             'uint32', 'int32', 'float16', 'float32', 'float64',
                             'uint64', 'int64')))

# TODO: Ok but why tho? Will packets over 1MB form a black hole?
MAX_BYTES = 1024 * 1024


class ObservationCodec:
    """One fixed layout per connection, independent of the environment."""

    def __init__(self, spec):
        self.spec = spec
        self._leaves = []

        def describe(node, depth=0):
            if depth > 64:
                raise ValueError('observation tree too deep')
            if isinstance(node, dict):
                if not node or not all(isinstance(k, str) for k in node):
                    raise ValueError('expected nonempty string-keyed Dict')
                result = bytearray(struct.pack('<BH', 1, len(node)))
                for key in sorted(node):
                    name = key.encode('utf-8')
                    result.extend(struct.pack('<H', len(name)))
                    result.extend(name)
                    result.extend(describe(node[key], depth + 1))
                return result
            if isinstance(node, tuple):
                if not node:
                    raise ValueError('empty observation Tuple')
                return struct.pack('<BH', 2, len(node)) + b''.join(
                    describe(child, depth + 1) for child in node)
            if not isinstance(node, jax.ShapeDtypeStruct):
                raise TypeError(f'expected a ShapeDtypeStruct leaf, got {type(node).__name__}')
            dtype = np.dtype(node.dtype).newbyteorder('=')
            if dtype not in DTYPES or np.dtype(jax.dtypes.canonicalize_dtype(dtype)) != dtype:
                raise ValueError(f'unsupported observation dtype: {dtype}')
            shape = tuple(node.shape)
            if len(shape) > 255 or any(d <= 0 or d >= 2**32 for d in shape):
                raise ValueError('invalid observation shape')
            self._leaves.append((shape, dtype.newbyteorder('<'), prod(shape)))
            return struct.pack('<BBB', 0, DTYPES.index(dtype), len(shape)) + struct.pack(f'<{len(shape)}I', *shape)

        self.schema = bytes(describe(spec))
        self._tree = jax.tree.structure(spec)
        self.nbytes = sum(dtype.itemsize * count for _, dtype, count in self._leaves)
        if not 0 < self.nbytes <= MAX_BYTES or len(self.schema) > MAX_BYTES:
            raise ValueError('observation exceeds protocol size limit')

    def normalize(self, observation):
        # Gym may return mapping subclasses. Normalize to the schema's plain
        # dict/tuple tree before JAX sees it, without using insertion order.
        def visit(spec, value):
            if isinstance(spec, dict):
                if not isinstance(value, dict) or set(value) != set(spec):
                    raise ValueError('observation Dict keys mismatch')
                return {k: visit(spec[k], value[k]) for k in sorted(spec)}
            if isinstance(spec, tuple):
                if not isinstance(value, tuple) or len(value) != len(spec):
                    raise ValueError('observation Tuple mismatch')
                return tuple(visit(s, v) for s, v in zip(spec, value, strict=True))
            array = np.asarray(value)
            if array.shape != spec.shape or array.dtype.newbyteorder('=') != np.dtype(spec.dtype):
                raise ValueError(f'observation leaf mismatch: {array.shape}/{array.dtype}, expected {spec.shape}/{spec.dtype}')
            return array

        return visit(self.spec, observation)

    def copy(self, observation):
        return jax.tree.map(lambda x: np.array(x, copy=True), self.normalize(observation))

    def encode(self, observation):
        leaves = jax.tree.leaves(self.normalize(observation))
        parts = []
        for value, (_, dtype, _) in zip(leaves, self._leaves, strict=True):
            if dtype.kind == 'f' and not np.isfinite(value).all():
                raise ValueError('nonfinite observation')
            parts.append(np.asarray(value, dtype=dtype, order='C').tobytes())
        return b''.join(parts)

    def decode(self, payload):
        """Read-only views of immutable transport bytes; no leaf copies."""
        if len(payload) != self.nbytes:
            raise ValueError('invalid observation payload length')
        offset = 0
        values = []
        for shape, dtype, count in self._leaves:
            values.append(np.frombuffer(payload, dtype=dtype, count=count, offset=offset).reshape(shape))
            offset += count * dtype.itemsize
        return self._tree.unflatten(values)

    def header(self, num_actions):
        if not 0 < num_actions < 2**31:
            raise ValueError('invalid action count')
        return b'ZKEX\x02' + struct.pack('<I', len(self.schema)) + self.schema + struct.pack('<I', num_actions)
