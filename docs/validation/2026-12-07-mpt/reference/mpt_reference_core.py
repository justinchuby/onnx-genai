"""Independent original MPT GGUF F32 mathematics; no Native expectations."""
from __future__ import annotations
import numpy as np
F = np.float32

class Source:
    def __init__(self, reader):
        self.reader = reader
        assert reader.architecture == 'mpt'
        facts={'block_count','embedding_length','context_length','vocab_size','feed_forward_length','attention.head_count','attention.head_count_kv','attention.key_length','attention.value_length','attention.layer_norm_epsilon','attention.causal','attention.clamp_kqv','attention.max_alibi_bias'}
        unknown={k:v for k,v in reader.metadata.items() if k.startswith('mpt.') and k[4:] not in facts}
        assert not unknown, ('unconsumed MPT architecture facts',unknown)
        assert reader.metadata.get('mpt.attention.causal',True) is True, ('original causal MPT profile requires Boolean true or absent',reader.metadata.get('mpt.attention.causal'))
        self.h = self.integer('embedding_length')
        self.q = self.integer('attention.head_count')
        self.kv = self.integer('attention.head_count_kv', self.q)
        self.d = self.h // self.q
        self.layers = self.integer('block_count')
        self.i = self.integer('feed_forward_length')
        self.context = self.integer('context_length')
        assert self.h == self.q*self.d and self.q % self.kv == 0
        for field in ('attention.key_length','attention.value_length'):
            actual=self.integer(field,self.d)
            assert actual==self.d, ('original MPT head width',field,actual,self.d)
        self.eps = self.number('attention.layer_norm_epsilon')
        self.max_bias = self.number('attention.max_alibi_bias', 0)
        self.clip = self.number('attention.clamp_kqv', 0)
        assert self.eps > 0
        assert all(int(reader.get_tensor_type(n)) == 0 for n in reader.tensor_names)
        self.v = self.w('token_embd.weight').shape[0]
        assert self.w('token_embd.weight').shape == (self.v, self.h)
        assert self.integer('vocab_size',self.v)==self.v, ('original MPT vocabulary size',reader.metadata.get('mpt.vocab_size'),self.v)
        self.learned = self.has('position_embd.weight')
        self.tied = not self.has('output.weight')
        expected = {'token_embd.weight', 'output_norm.weight'}
        if self.learned:
            expected.add('position_embd.weight')
            assert self.w('position_embd.weight').shape == (self.context,self.h)
        if not self.tied:
            expected.add('output.weight')
            assert self.w('output.weight').shape == (self.v,self.h)
        roles = [('output_norm', (self.h,))]
        for layer in range(self.layers):
            s = f'blk.{layer}'
            roles += [(s+'.attn_norm',(self.h,)),(s+'.ffn_norm',(self.h,)),
                      (s+'.attn_qkv',(self.h+2*self.kv*self.d,self.h)),
                      (s+'.attn_output',(self.h,self.h)),
                      (s+'.ffn_up',(self.i,self.h)),(s+'.ffn_down',(self.h,self.i))]
        for stem,shape in roles:
            expected.add(stem+'.weight')
            assert self.w(stem+'.weight').shape == shape, (stem,shape)
            if self.has(stem+'.bias'):
                expected.add(stem+'.bias')
                assert self.w(stem+'.bias').shape == (shape[0],)
        assert set(reader.tensor_names) == expected, (set(reader.tensor_names)-expected,expected-set(reader.tensor_names))

    def has(self,name): return name in self.reader.tensor_names
    def w(self,name):
        x=self.reader.get_tensor(name).astype(np.float32)
        assert np.isfinite(x).all(), name
        return x
    def integer(self,name,default=None):
        x=self.reader.metadata.get('mpt.'+name,default)
        assert isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_)) and x>0,(name,x)
        return int(x)
    def number(self,name,default=None):
        x=self.reader.metadata.get('mpt.'+name,default)
        assert isinstance(x,(int,float,np.integer,np.floating)) and not isinstance(x,(bool,np.bool_)) and np.isfinite(x),(name,x)
        with np.errstate(over='ignore',under='ignore'): y=F(x)
        assert np.isfinite(y),(name,x,y)
        return y
    def norm(self,x,stem,control):
        center=x if control=='rms_not_layer' else x-np.mean(x,axis=-1,keepdims=True,dtype=np.float32)
        y=center/np.sqrt(np.mean(center*center,axis=-1,keepdims=True,dtype=np.float32)+self.eps)
        y=y*self.w(stem+'.weight')
        if self.has(stem+'.bias') and control!='drop_norm_bias': y=y+self.w(stem+'.bias')
        return y
    def linear(self,x,stem,control):
        y=x@self.w(stem+'.weight').T
        if self.has(stem+'.bias') and control!='drop_projection_bias': y=y+self.w(stem+'.bias')
        return y
    def slopes(self,control):
        if self.max_bias<=0 or control=='drop_alibi': return np.zeros(self.q,np.float32)
        p=1<<(self.q.bit_length()-1)
        m0=F(2)**(-self.max_bias/F(p));m1=F(2)**(-self.max_bias/F(2*p))
        a=np.asarray([m0**F(h+1) if h<p else m1**F(2*(h-p)+1) for h in range(self.q)],np.float32)
        if control=='shared_slope': a[:]=a[0]
        if control=='reverse_slopes': a=a[::-1].copy()
        return a
    def run(self,chunks,positions,control=None):
        assert len(chunks)==len(positions)
        state=[{k:np.zeros((1,self.kv,0,self.d),np.float32) for k in ('key','value')} for _ in range(self.layers)]
        history=np.empty((1,0),np.int32); outputs=[]
        for ids,pos in zip(chunks,positions,strict=True):
            assert len(ids)==len(pos)>0 and all(type(i)is int and 0<=i<self.v for i in ids)
            assert all(type(p)is int and -(1<<31)<=p<(1<<31) for p in pos)
            current=np.asarray([pos],np.int32);past=history.shape[1];history=np.concatenate((history,current),axis=1)
            x=self.w('token_embd.weight')[np.asarray([ids],np.int64)]
            if self.learned and control!='drop_learned_positions':
                assert all(0<=p<self.context for p in pos)
                x=x+self.w('position_embd.weight')[current.astype(np.int64)]
            distance_positions=history.astype(np.int64)
            queries=current.astype(np.int64)
            if control=='ordinal_distance':
                distance_positions=np.arange(history.shape[1],dtype=np.int64)[None,:]
                queries=np.arange(past,history.shape[1],dtype=np.int64)[None,:]
            if control=='cast_before_sub':
                distances=np.abs(distance_positions.astype(np.float32)[:,None,:]-queries.astype(np.float32)[:,:,None])
            else:
                distances=np.abs(distance_positions[:,None,:]-queries[:,:,None]).astype(np.float32)
            visible=history[:,None,:].astype(np.int64)<=current[:,:,None].astype(np.int64)
            if control=='append_causal': visible=np.arange(history.shape[1])[None,None,:]<=np.arange(past,history.shape[1])[None,:,None]
            sign=F(1) if control=='positive_distance' else F(-1)
            bias=sign*self.slopes(control)[None,:,None,None]*distances[:,None,:,:]
            for layer in range(self.layers):
                s=f'blk.{layer}';n=self.norm(x,s+'.attn_norm',control)
                z=self.linear(n,s+'.attn_qkv',control)
                if self.clip>0 and control!='drop_clip': z=np.clip(z,-self.clip,self.clip)
                q,k,v=np.split(z,[self.h,self.h+self.kv*self.d],axis=-1)
                q=q.reshape(1,len(ids),self.q,self.d).transpose(0,2,1,3)
                k=k.reshape(1,len(ids),self.kv,self.d).transpose(0,2,1,3)
                v=v.reshape(1,len(ids),self.kv,self.d).transpose(0,2,1,3)
                for kind,a in [('key',k),('value',v)]: state[layer][kind]=np.concatenate((state[layer][kind],a),axis=2)
                keys,values=[np.repeat(state[layer][kind],self.q//self.kv,axis=1) for kind in ('key','value')]
                scores=(q@keys.transpose(0,1,3,2))/F(np.sqrt(self.d))+bias
                scores=np.where(visible[:,None,:,:],scores,-np.inf)
                probabilities=np.exp(scores-np.max(scores,axis=-1,keepdims=True))
                probabilities/=np.sum(probabilities,axis=-1,keepdims=True,dtype=np.float32)
                attended=(probabilities@values).transpose(0,2,1,3).reshape(1,len(ids),self.h)
                residual=x+self.linear(attended,s+'.attn_output',control)
                up=self.linear(self.norm(residual,s+'.ffn_norm',control),s+'.ffn_up',control)
                if control=='gelu_erf':
                    import math
                    activated=F(.5)*up*(F(1)+np.asarray([math.erf(float(a)/np.sqrt(2)) for a in up.flat],np.float32).reshape(up.shape))
                else: activated=F(.5)*up*(F(1)+np.tanh(F(np.sqrt(2/np.pi))*up*(F(1)+F(.044715)*up*up)))
                x=residual+self.linear(activated,s+'.ffn_down',control)
            hidden=self.norm(x,'output_norm',control)
            head='token_embd.weight' if self.tied else 'output.weight'
            result={'last_hidden_state':hidden,'logits':hidden@self.w(head).T,'present_position_history':history.copy()}
            for layer in range(self.layers):
                for kind in ('key','value'): result[f'present.{layer}.{kind}']=state[layer][kind].copy()
            assert all(np.isfinite(a).all() for a in result.values())
            outputs.append(result)
        return outputs
