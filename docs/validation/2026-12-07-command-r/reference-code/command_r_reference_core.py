"""Independent original command-r GGUF arithmetic. Source only; no Native expected values."""
from __future__ import annotations
import numpy as np
F = np.float32


class Source:
    def __init__(self, reader):
        self.reader = reader
        allowed = {'embedding_length', 'block_count', 'feed_forward_length', 'context_length', 'vocab_size', 'attention.head_count', 'attention.head_count_kv', 'attention.key_length', 'attention.value_length', 'attention.layer_norm_epsilon', 'attention.causal', 'rope.dimension_count', 'rope.freq_base', 'rope.scaling.type', 'rope.scaling.factor', 'rope.scale_linear', 'logit_scale'}
        unknown = {key: value for key, value in reader.metadata.items() if key.startswith('command-r.') and key[10:] not in allowed}
        assert reader.architecture == 'command-r' and not unknown, ('original architecture/facts', reader.architecture, unknown)
        self.h = self.integer('embedding_length')
        self.q = self.integer('attention.head_count')
        self.kv = self.integer('attention.head_count_kv', self.q)
        self.d = self.integer('attention.key_length', self.h // self.q)
        self.r = self.integer('rope.dimension_count', self.d)
        self.i = self.integer('feed_forward_length')
        self.layers = self.integer('block_count')
        self.context = self.integer('context_length')
        assert self.h == self.q*self.d and self.q % self.kv == 0 and self.integer('attention.value_length', self.d) == self.d, ('head geometry', self.h, self.q, self.kv, self.d)
        assert self.r <= self.d and self.r % 2 == 0, ('partial even rotary prefix', self.r, self.d)
        self.eps = self.number('attention.layer_norm_epsilon')
        self.base = self.number('rope.freq_base', 10000)
        assert self.eps > 0 and self.base > 0, ('epsilon/base', self.eps, self.base)
        assert reader.metadata.get('command-r.attention.causal', True) is True, ('causal', reader.metadata.get('command-r.attention.causal'))
        kind = reader.metadata.get('command-r.rope.scaling.type')
        assert kind in (None, 'none', 'linear'), ('ordinary rotary scaling', kind)
        assert not ('command-r.rope.scaling.factor' in reader.metadata and 'command-r.rope.scale_linear' in reader.metadata), 'overlapping rotary factors'
        self.factor = self.number('rope.scaling.factor', reader.metadata.get('command-r.rope.scale_linear', 1))
        assert self.factor > 0 and (kind != 'none' or self.factor == F(1)), ('ordinary factor', kind, self.factor)
        self.scale_fact = self.number('logit_scale', 0)
        self.gain = F(1) if self.scale_fact == F(0) else self.scale_fact
        self.fused = self.has('blk.0.attn_qkv.weight')
        self.bias = self.has('blk.0.attn_qkv.bias') if self.fused else self.has('blk.0.attn_q.bias')
        self.qk_norm = self.has('blk.0.attn_q_norm.weight')
        assert all(int(reader.get_tensor_type(name)) == 0 for name in reader.tensor_names), 'authored original F32 source only'
        emb = self.w('token_embd.weight')
        assert emb.ndim == 2 and emb.shape[1] == self.h, ('token table', emb.shape, self.h)
        self.v = emb.shape[0]
        assert self.integer('vocab_size', self.v) == self.v, ('original vocab', self.v)
        expected = {'token_embd.weight', 'output_norm.weight'}
        assert self.w('output_norm.weight').shape == (self.h,), ('final original gamma', self.w('output_norm.weight').shape, self.h)
        for layer in range(self.layers):
            stem = f'blk.{layer}'
            norm = stem+'.attn_norm.weight';expected.add(norm)
            assert self.w(norm).shape == (self.h,), (norm, self.w(norm).shape, self.h)
            for role, shape in [('attn_output', (self.h,self.h)), ('ffn_gate',(self.i,self.h)), ('ffn_up',(self.i,self.h)), ('ffn_down',(self.h,self.i))]:
                name=stem+'.'+role+'.weight';expected.add(name)
                assert self.w(name).shape == shape, ('original projection',name,self.w(name).shape,shape)
            roles = [('qkv',self.h+2*self.kv*self.d)] if self.fused else [('q',self.h),('k',self.kv*self.d),('v',self.kv*self.d)]
            for role,width in roles:
                name=stem+'.attn_'+role+'.weight';expected.add(name)
                assert self.w(name).shape == (width,self.h), (name,self.w(name).shape,width,self.h)
                if self.bias:
                    name=stem+'.attn_'+role+'.bias';expected.add(name)
                    assert self.w(name).shape == (width,), (name,self.w(name).shape,width)
            if self.qk_norm:
                for role,heads in [('q',self.q),('k',self.kv)]:
                    name=stem+'.attn_'+role+'_norm.weight';expected.add(name)
                    assert self.w(name).shape == (heads,self.d), (name,self.w(name).shape,heads,self.d)
        actual=set(reader.tensor_names)
        assert actual == expected, ('closed tied scale-only original tensor inventory', {'extra':sorted(actual-expected),'missing':sorted(expected-actual)})

    def has(self, name): return name in self.reader.tensor_names

    def w(self, name):
        value=self.reader.get_tensor(name).astype(np.float32)
        assert np.isfinite(value).all(), ('nonfinite original coefficient',name)
        return value

    def integer(self,name,default=None):
        value=self.reader.metadata.get('command-r.'+name,default)
        assert isinstance(value,(int,np.integer)) and not isinstance(value,(bool,np.bool_)) and value > 0, ('positive original integer',name,value)
        return int(value)

    def number(self,name,default=None):
        value=self.reader.metadata.get('command-r.'+name,default)
        assert isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,(bool,np.bool_)) and np.isfinite(value), ('finite numeric original metadata',name,value)
        with np.errstate(over='ignore',under='ignore',invalid='ignore'): converted=F(value)
        assert np.isfinite(converted), ('finite Float32 original metadata',name,value,converted)
        return converted

    def unit_norm(self,x,control):
        if control == 'rms_not_layer':
            return x / np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
        centered=x-np.mean(x,axis=-1,keepdims=True,dtype=np.float32)
        return centered / np.sqrt(np.mean(centered*centered,axis=-1,keepdims=True,dtype=np.float32)+self.eps)

    def hidden_norm(self,x,name,control):
        n=self.unit_norm(x,control)
        return n if control == 'drop_hidden_gamma' else n*self.w(name)

    def head_norm(self,x,name,control):
        shape=x.shape
        n=self.unit_norm(x.reshape(*shape[:-2],-1),None).reshape(shape) if control == 'flattened_qk_norm' else self.unit_norm(x,None)
        gamma=self.w(name)
        if control == 'drop_qk_gamma': return n
        if control == 'shared_head_gamma': gamma=np.broadcast_to(gamma[0:1],gamma.shape)
        return n*gamma

    def linear(self,x,stem,control):
        y=x@self.w(stem+'.weight').T
        return y+self.w(stem+'.bias') if control != 'dropped_qkv_bias' and self.has(stem+'.bias') else y

    def run(self,chunks,positions,control=None):
        assert len(chunks)==len(positions) and sum(map(len,chunks))<=6
        state=[{kind:np.zeros((1,self.kv,0,self.d),np.float32) for kind in ('key','value')} for _ in range(self.layers)]
        outputs=[]
        for ids,pos in zip(chunks,positions,strict=True):
            assert len(ids)==len(pos)>0 and all(type(i) is int and 0<=i<self.v for i in ids) and all(type(p) is int and p>=0 for p in pos), ('token/position request',ids,pos)
            x=self.w('token_embd.weight')[np.asarray([ids],np.int64)]
            for layer in range(self.layers):
                stem=f'blk.{layer}';n=self.hidden_norm(x,stem+'.attn_norm.weight',control)
                if self.fused:q,k,v=np.split(self.linear(n,stem+'.attn_qkv',control),[self.h,self.h+self.kv*self.d],axis=-1)
                else:q,k,v=[self.linear(n,stem+'.attn_'+kind,control) for kind in 'qkv']
                q=q.reshape(1,len(ids),self.q,self.d);k=k.reshape(1,len(ids),self.kv,self.d);v=v.reshape(1,len(ids),self.kv,self.d)
                if self.qk_norm:
                    q=self.head_norm(q,stem+'.attn_q_norm.weight',control);k=self.head_norm(k,stem+'.attn_k_norm.weight',control)
                width=self.d if control == 'full_rotary' else self.r
                frequency=self.base**(-F(2)*np.arange(width//2,dtype=np.float32)/F(width))
                factor=F(1) if control == 'ignore_frequency' else self.factor
                angle=np.asarray([pos],np.float32)[...,None]/factor*frequency
                cos,sin=np.cos(angle)[...,None,:],np.sin(angle)[...,None,:]
                def rotate(a):
                    prefix,tail=a[...,:width],a[...,width:]
                    if control == 'wrong_split_half':
                        left,right=np.split(prefix,2,axis=-1);rot=np.concatenate((left*cos-right*sin,right*cos+left*sin),axis=-1)
                    else:
                        left,right=prefix[...,0::2],prefix[...,1::2];rot=np.empty_like(prefix)
                        rot[...,0::2]=left*cos-right*sin;rot[...,1::2]=left*sin+right*cos
                    return np.concatenate((rot,tail),axis=-1)
                q,k=rotate(q),rotate(k)
                past=state[layer]['key'].shape[2]
                state[layer]['key']=np.concatenate((state[layer]['key'],k.transpose(0,2,1,3)),axis=2)
                state[layer]['value']=np.concatenate((state[layer]['value'],v.transpose(0,2,1,3)),axis=2)
                keys,values=[np.repeat(state[layer][kind],self.q//self.kv,axis=1) for kind in ('key','value')]
                scores=q.transpose(0,2,1,3)@keys.transpose(0,1,3,2)/F(np.sqrt(self.d))
                visible=np.arange(keys.shape[2])[None,:]<=np.arange(past,past+len(ids))[:,None]
                scores=np.where(visible[None,None],scores,-np.inf)
                prob=np.exp(scores-np.max(scores,axis=-1,keepdims=True));prob/=np.sum(prob,axis=-1,keepdims=True,dtype=np.float32)
                attn=(prob@values).transpose(0,2,1,3).reshape(1,len(ids),self.h)@self.w(stem+'.attn_output.weight').T
                ffn_input=self.hidden_norm(x+attn,stem+'.attn_norm.weight',control) if control == 'sequential_ffn_input' else n
                gate=ffn_input@self.w(stem+'.ffn_gate.weight').T;up=ffn_input@self.w(stem+'.ffn_up.weight').T
                down=(gate/(F(1)+np.exp(-gate))*up)@self.w(stem+'.ffn_down.weight').T
                # Match the pinned factory's source arithmetic order, not its Native implementation.
                x=(down+x)+attn
            hidden=self.hidden_norm(x,'output_norm.weight',control)
            gain=F(0) if control == 'zero_scale_not_identity' else F(1) if control == 'ignore_logit_scale' else self.gain
            result={'last_hidden_state':hidden,'logits':(hidden@self.w('token_embd.weight').T)*gain}
            for layer in range(self.layers):
                for kind in ('key','value'):result[f'present.{layer}.{kind}']=state[layer][kind].copy()
            assert all(np.isfinite(a).all() for a in result.values()), ('nonfinite independent arithmetic',control,ids,pos)
            outputs.append(result)
        return outputs
