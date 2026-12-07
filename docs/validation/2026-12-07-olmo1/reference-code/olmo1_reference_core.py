"""Unexecuted independent original OLMo GGUF arithmetic; no Native/Rust expected values."""
from __future__ import annotations
import numpy as np
F = np.float32

class Source:
    def __init__(self, reader):
        self.reader = reader
        allowed = {'embedding_length','block_count','feed_forward_length','context_length','vocab_size','attention.head_count','attention.head_count_kv','attention.key_length','attention.value_length','attention.layer_norm_epsilon','attention.causal','attention.clamp_kqv','rope.dimension_count','rope.freq_base','rope.scaling.type','rope.scaling.factor','rope.scale_linear'}
        unknown = {key: value for key, value in reader.metadata.items() if key.startswith('olmo.') and key[5:] not in allowed}
        assert not unknown, ('unsupported original OLMo architectural facts', unknown)
        assert reader.architecture == 'olmo', ('architecture', reader.architecture)
        self.h = self.integer('embedding_length')
        self.q = self.integer('attention.head_count')
        self.kv = self.integer('attention.head_count_kv', self.q)
        self.d = self.integer('attention.key_length', self.h // self.q)
        self.i = self.integer('feed_forward_length')
        self.layers = self.integer('block_count')
        self.context = self.integer('context_length')
        assert self.h % self.q == 0 and self.q % self.kv == 0, ('head geometry', self.h, self.q, self.kv)
        assert self.d == self.h // self.q == self.integer('attention.value_length', self.h // self.q) == self.integer('rope.dimension_count', self.d) and self.d % 2 == 0, ('full equal rotary/key/value width', self.d)
        self.eps = self.number('attention.layer_norm_epsilon')
        self.base = self.number('rope.freq_base', 10000)
        assert self.eps > 0 and self.base > 0, ('normalization/rotary metadata', self.eps, self.base)
        assert reader.metadata.get('olmo.attention.causal', True) is True
        kind = reader.metadata.get('olmo.rope.scaling.type')
        assert kind in (None, 'none', 'linear'), ('unsupported rotary scaling', kind)
        assert not ('olmo.rope.scaling.factor' in reader.metadata and 'olmo.rope.scale_linear' in reader.metadata)
        self.factor = self.number('rope.scaling.factor', reader.metadata.get('olmo.rope.scale_linear', 1))
        assert self.factor > 0 and (kind != 'none' or self.factor == F(1)), ('frequency scale', self.factor, kind)
        # The source factory stores this hparam as Float32 before testing >0.
        raw_clip = reader.metadata.get('olmo.attention.clamp_kqv')
        self.clip_fact = None if raw_clip is None else self.number('attention.clamp_kqv')
        self.clip = self.clip_fact if self.clip_fact is not None and self.clip_fact > F(0) else None
        self.fused = self.has('blk.0.attn_qkv.weight')
        self.bias = self.has('blk.0.attn_qkv.bias') if self.fused else self.has('blk.0.attn_q.bias')
        self.tied = not self.has('output.weight')
        assert all(int(reader.get_tensor_type(name)) == 0 for name in reader.tensor_names), 'authored original F32 source only'
        embedding = self.w('token_embd.weight')
        assert embedding.ndim == 2 and embedding.shape[1] == self.h, ('original embedding shape', embedding.shape, self.h)
        self.v = embedding.shape[0]
        assert self.integer('vocab_size', self.v) == self.v
        expected = {'token_embd.weight'}
        if not self.tied:
            expected.add('output.weight')
            assert self.w('output.weight').shape == embedding.shape, ('full output vocabulary', self.w('output.weight').shape, embedding.shape)
        for layer in range(self.layers):
            stem = f'blk.{layer}'
            for role, shape in [('attn_output', (self.h, self.h)), ('ffn_gate', (self.i, self.h)), ('ffn_up', (self.i, self.h)), ('ffn_down', (self.h, self.i))]:
                name = f'{stem}.{role}.weight'; expected.add(name)
                assert self.w(name).shape == shape, ('original projection shape', name, self.w(name).shape, shape)
            projections = [('qkv', self.h + 2*self.kv*self.d)] if self.fused else [('q', self.h), ('k', self.kv*self.d), ('v', self.kv*self.d)]
            for role, width in projections:
                name = f'{stem}.attn_{role}.weight'; expected.add(name)
                assert self.w(name).shape == (width, self.h), (name, self.w(name).shape, width, self.h)
                if self.bias:
                    name = f'{stem}.attn_{role}.bias'; expected.add(name)
                    assert self.w(name).shape == (width,), (name, self.w(name).shape, width)
        actual = set(reader.tensor_names)
        assert actual == expected, ('closed original non-affine OLMo tensor inventory', {'extra': sorted(actual-expected), 'missing': sorted(expected-actual)})
    def has(self, name): return name in self.reader.tensor_names
    def w(self, name):
        value = self.reader.get_tensor(name).astype(np.float32)
        assert np.isfinite(value).all(), ('nonfinite original tensor', name)
        return value
    def integer(self, name, default=None):
        value = self.reader.metadata.get('olmo.'+name, default)
        assert isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value > 0, ('positive scalar metadata', name, value)
        return int(value)
    def number(self, name, default=None):
        value = self.reader.metadata.get('olmo.'+name, default)
        assert isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)), ('numeric scalar metadata', name, value)
        assert np.isfinite(value), ('finite source metadata', name, value)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            converted = F(value)
        assert np.isfinite(converted), ('finite Float32 metadata', name, value, converted)
        return converted
    def norm(self, x, control):
        if control == 'skip_norm': return x
        if control == 'rms_not_layer': return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True, dtype=np.float32) + self.eps)
        centered = x - np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
        return centered / np.sqrt(np.mean(centered*centered, axis=-1, keepdims=True, dtype=np.float32) + self.eps)
    def linear(self, x, stem):
        y = x @ self.w(stem+'.weight').T
        return y + self.w(stem+'.bias') if self.has(stem+'.bias') else y
    def run(self, chunks, positions, control=None):
        assert len(chunks) == len(positions) and sum(map(len, chunks)) <= 6
        state = [{kind: np.zeros((1, self.kv, 0, self.d), np.float32) for kind in ('key', 'value')} for _ in range(self.layers)]
        outputs = []
        for ids, pos in zip(chunks, positions, strict=True):
            assert len(ids) == len(pos) > 0 and all(type(i) is int and 0 <= i < self.v for i in ids) and all(type(p) is int and p >= 0 for p in pos), ('source token/position inputs', ids, pos)
            x = self.w('token_embd.weight')[np.asarray([ids], np.int64)]
            for layer in range(self.layers):
                stem = f'blk.{layer}'; n = self.norm(x, control)
                if self.fused: q, k, v = np.split(self.linear(n, stem+'.attn_qkv'), [self.h, self.h+self.kv*self.d], axis=-1)
                else: q, k, v = [self.linear(n, stem+'.attn_'+kind) for kind in 'qkv']
                bound = F(0) if control == 'zero_clip_not_disabled' else self.clip
                if bound is not None and control not in ('ignore_clip', 'clip_after_rope'):
                    q, k, v = [np.clip(a, -bound, bound) for a in (q, k, v)]
                q = q.reshape(1, len(ids), self.q, self.d); k = k.reshape(1, len(ids), self.kv, self.d); v = v.reshape(1, len(ids), self.kv, self.d)
                freq = self.base ** (-F(2)*np.arange(self.d//2, dtype=np.float32)/F(self.d))
                angle = np.asarray([pos], np.float32)[..., None]/self.factor*freq
                cos, sin = np.cos(angle)[..., None, :], np.sin(angle)[..., None, :]
                def rotate(a):
                    if control == 'wrong_split_half':
                        left, right = np.split(a, 2, axis=-1)
                        return np.concatenate((left*cos-right*sin, right*cos+left*sin), axis=-1)
                    left, right = a[..., 0::2], a[..., 1::2]
                    result = np.empty_like(a); result[..., 0::2] = left*cos-right*sin; result[..., 1::2] = left*sin+right*cos
                    return result
                q, k = rotate(q), rotate(k)
                if control == 'clip_after_rope' and bound is not None:
                    q, k, v = [np.clip(a, -bound, bound) for a in (q, k, v)]
                past = state[layer]['key'].shape[2]
                state[layer]['key'] = np.concatenate((state[layer]['key'], k.transpose(0, 2, 1, 3)), axis=2)
                state[layer]['value'] = np.concatenate((state[layer]['value'], v.transpose(0, 2, 1, 3)), axis=2)
                keys, values = [np.repeat(state[layer][kind], self.q//self.kv, axis=1) for kind in ('key', 'value')]
                scores = q.transpose(0, 2, 1, 3) @ keys.transpose(0, 1, 3, 2) / F(np.sqrt(self.d))
                visible = np.arange(keys.shape[2])[None, :] <= np.arange(past, past+len(ids))[:, None]
                scores = np.where(visible[None, None], scores, -np.inf)
                probability = np.exp(scores-np.max(scores, axis=-1, keepdims=True)); probability /= np.sum(probability, axis=-1, keepdims=True, dtype=np.float32)
                residual = x + (probability@values).transpose(0, 2, 1, 3).reshape(1, len(ids), self.h) @ self.w(stem+'.attn_output.weight').T
                normalized = self.norm(residual, control)
                gate = self.linear(normalized, stem+'.ffn_gate'); up = self.linear(normalized, stem+'.ffn_up')
                down = (gate/(F(1)+np.exp(-gate))*up) @ self.w(stem+'.ffn_down.weight').T
                x = down if control == 'missing_ffn_residual' else residual+down
            hidden = self.norm(x, control)
            head = self.w('token_embd.weight' if self.tied else 'output.weight')
            result = {'last_hidden_state': hidden, 'logits': hidden@head.T}
            for layer in range(self.layers):
                for kind in ('key', 'value'): result[f'present.{layer}.{kind}'] = state[layer][kind].copy()
            assert all(np.isfinite(a).all() for a in result.values()), ('nonfinite independent arithmetic', control, ids, pos)
            outputs.append(result)
        return outputs
