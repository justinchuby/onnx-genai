"""Same original mixed-quant GPT2 source: independent NumPy + actual HF rows.

Source-only draft. Run only after Root verifies/downloads the pinned real file.
No original HF F32 weights, Native arrays, or generated ONNX enter reference math.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import runpy
import stat
import sys
import time

MODEL_BYTES = 111285760
MODEL_SHA256 = '73b8c6f1c90c8cfe21bc381febf21f1db6f48e6e3bdd3c9586d8a7d41701619a'
ATOL = RTOL = 0.0002


def fail(message):
    raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def bounded_json(path, limit=2*1024**2):
    with Path(path).open('rb') as stream:
        info=os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0<info.st_size<=limit:fail(f'{path}: require positive regular JSON <= {limit} bytes')
        raw=stream.read(limit+1)
        if len(raw)!=info.st_size or len(raw)>limit:fail(f'{path}: JSON changed during bounded read')
    def nonfinite(value):fail(f'{path}: nonfinite JSON {value!r} is not evidence')
    return json.loads(raw,parse_constant=nonfinite),hashlib.sha256(raw).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def identity(info):return [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns]


class Deadline:
    def __init__(self, seconds):self.end=time.monotonic()+seconds
    def check(self, label):
        if time.monotonic()>self.end:raise TimeoutError(f'{label}: reference deadline reached; retain failure and use an external process watchdog')


class OriginalSource:
    """A single verified original descriptor; actual raw GGUF tensor views."""
    def __init__(self,path,header,np,GGUFReader,dequantize,deadline):
        self.np,self.dequantize,self.deadline=np,dequantize,deadline
        self.path=Path(path);self.stream=self.path.open('rb');self.reader=None;self.tensors={}
        try:
            self.initial=identity(os.fstat(self.stream.fileno()))
            if not stat.S_ISREG(os.fstat(self.stream.fileno()).st_mode) or self.initial[2]!=MODEL_BYTES:fail(f'{path}: expected exact original regular {MODEL_BYTES}-byte GGUF')
            self.recheck('before GGUF mapping')
            self.stream.seek(0);self.reader=GGUFReader(self.stream,mode='r')
            if sys.byteorder!='little' or self.reader.byte_order!='I':fail('this source reference requires the audited little-endian original; do not silently reinterpret bytes')
            if int(self.reader.data_offset)!=int(header['data_offset']) or int(self.reader.alignment)!=32:fail('original data offset/alignment differs from pinned complete header')
            self.metadata={key:value.contents() for key,value in self.reader.fields.items() if key.startswith('gpt2.') or key in ['general.architecture','general.quantization_version','tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id']}
            for key,value in header['metadata'].items():
                if key.startswith('gpt2.') or key in ['general.architecture','general.quantization_version','tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id']:
                    if self.metadata.get(key)!=value:fail(f'{key}: actual scalar metadata differs from audited original header')
            self.architecture=self.metadata.get('general.architecture')
            if self.architecture!='gpt2':fail('pinned source must have canonical gpt2 architecture')
            self.tensors={tensor.name:tensor for tensor in self.reader.tensors}
            if len(self.tensors)!=len(self.reader.tensors) or set(self.tensors)!=set(header['tensors']):fail('original tensor roles duplicate or differ from pinned header')
            self.tensor_names=list(self.tensors);self.storage={}
            for name,tensor in self.tensors.items():
                expected=header['tensors'][name];wire=[int(x) for x in tensor.shape]
                if wire!=expected['wire_shape'] or int(tensor.tensor_type)!=expected['ggml_type'] or int(tensor.data_offset)-int(self.reader.data_offset)!=expected['relative_offset']:fail(f'{name}: original shape/type/offset differs from audited header')
                if int(tensor.data_offset)<int(self.reader.data_offset) or int(tensor.data_offset)+int(tensor.n_bytes)>MODEL_BYTES:fail(f'{name}: original payload extent is outside pinned source')
                self.storage[name]=int(tensor.tensor_type)
            from collections import Counter
            if {str(k):v for k,v in Counter(self.storage.values()).items()}!=header['tensor_types']:fail('actual mixed storage census differs; Q4_K_M filename is not a dtype declaration')
            self.validate_geometry()
        except BaseException:
            self.close();raise
    def recheck(self,label):
        self.deadline.check(label);before=identity(os.fstat(self.stream.fileno()))
        if before!=self.initial:fail(f'{label}: retained original descriptor identity changed')
        self.stream.seek(0);digest=hashlib.sha256()
        for block in iter(lambda:self.stream.read(8*1024**2),b''):
            digest.update(block);self.deadline.check(label)
        if identity(os.fstat(self.stream.fileno()))!=before or digest.hexdigest()!=MODEL_SHA256:fail(f'{label}: original full SHA/identity differs; no reference output is accepted')
    def shape(self,name):
        if name not in self.tensors:fail(f'original source tensor {name!r} is required; do not synthesize parameters')
        return tuple(reversed(tuple(int(x) for x in self.tensors[name].shape)))
    def validate_geometry(self):
        md=self.metadata
        self.h=int(md['gpt2.embedding_length']);self.layers=int(md['gpt2.block_count']);self.heads=int(md['gpt2.attention.head_count']);self.ff=int(md['gpt2.feed_forward_length']);self.context=int(md['gpt2.context_length'])
        if min(self.h,self.layers,self.heads,self.ff,self.context)<=0 or self.h%self.heads:fail('original GPT2 geometry is not positive/integral')
        self.vocab=self.shape('token_embd.weight')[0]
        roles={'token_embd.weight':(self.vocab,self.h),'position_embd.weight':(self.context,self.h),'output_norm.weight':(self.h,),'output_norm.bias':(self.h,),'output.weight':(self.vocab,self.h)}
        for layer in range(self.layers):
            stem=f'blk.{layer}'
            for norm in ['attn_norm','ffn_norm']:
                roles[stem+f'.{norm}.weight']=(self.h,);roles[stem+f'.{norm}.bias']=(self.h,)
            for role,rows,cols in [('attn_qkv',3*self.h,self.h),('attn_output',self.h,self.h),('ffn_up',self.ff,self.h),('ffn_down',self.h,self.ff)]:
                roles[stem+f'.{role}.weight']=(rows,cols);roles[stem+f'.{role}.bias']=(rows,)
        if set(roles)!=set(self.tensors):fail('pinned full GPT2 source has missing/extra semantic roles; do not silently ignore a variant')
        for name,shape in roles.items():
            if self.shape(name)!=shape:fail(f'{name}: actual logical {self.shape(name)} differs from source geometry {shape}')
        self.geometry={'hidden':self.h,'layers':self.layers,'query_heads':self.heads,'head_width':self.h//self.heads,'ffn':self.ff,'source_context':self.context,'vocabulary':self.vocab,'explicit_untied_head':True}
    def get_tensor(self,name):
        self.deadline.check('decode '+name);tensor=self.tensors[name]
        value=self.dequantize(tensor.data,tensor.tensor_type)
        if tuple(value.shape)!=self.shape(name):fail(f'{name}: decoded logical shape differs; no ad-hoc transpose/reshape is allowed')
        value=value.astype(self.np.float32,copy=True)
        if not self.np.isfinite(value).all():fail(f'{name}: original decoded coefficients are nonfinite')
        return value
    def close(self):
        self.tensors.clear();self.reader=None
        if not self.stream.closed:self.stream.close()


def hf_rows(source,chunks,positions,np,torch,GPT2Config,GPT2LMHeadModel,DynamicCache,deadline):
    # Real GPT2 normally ties embedding/head. This original quantized container
    # has Q4_K embedding AND distinct Q6_K head: tying would change its weights.
    config=GPT2Config(vocab_size=source.vocab,n_positions=source.context,n_embd=source.h,n_layer=source.layers,n_head=source.heads,n_inner=source.ff,activation_function='gelu_new',layer_norm_epsilon=float(source.metadata['gpt2.attention.layer_norm_epsilon']),tie_word_embeddings=False,bos_token_id=int(source.metadata['tokenizer.ggml.bos_token_id']),eos_token_id=int(source.metadata['tokenizer.ggml.eos_token_id']),attn_pdrop=0.,embd_pdrop=0.,resid_pdrop=0.,scale_attn_weights=True,scale_attn_by_inverse_layer_idx=False,reorder_and_upcast_attn=False)
    config._attn_implementation='eager';torch.set_num_threads(1)
    model=GPT2LMHeadModel(config).cpu().float().eval()
    def parameter(name,transpose=False):
        value=source.get_tensor(name)
        return torch.from_numpy((value.T if transpose else value).copy())
    state={'transformer.wte.weight':parameter('token_embd.weight'),'transformer.wpe.weight':parameter('position_embd.weight'),'lm_head.weight':parameter('output.weight')}
    for suffix in ['weight','bias']:state[f'transformer.ln_f.{suffix}']=parameter(f'output_norm.{suffix}')
    for layer in range(source.layers):
        for hf,raw,conv1d in [('ln_1','attn_norm',False),('ln_2','ffn_norm',False),('attn.c_attn','attn_qkv',True),('attn.c_proj','attn_output',True),('mlp.c_fc','ffn_up',True),('mlp.c_proj','ffn_down',True)]:
            for suffix in ['weight','bias']:state[f'transformer.h.{layer}.{hf}.{suffix}']=parameter(f'blk.{layer}.{raw}.{suffix}',conv1d and suffix=='weight')
    if set(state)!=set(model.state_dict()):fail('actual pinned HF GPT2 state keys differ; re-audit, never fill fake arrays or relax strict loading')
    model.load_state_dict(state,strict=True);state.clear()
    if model.transformer.wte.weight.data_ptr()==model.lm_head.weight.data_ptr():fail('actual HF aliased original differently quantized embedding/head')
    cache=DynamicCache(config=config);rows=[];steps=[];offset=0
    with torch.no_grad():
        for ids,pos in zip(chunks,positions,strict=True):
            deadline.check('before actual HF forward')
            out=model.transformer(input_ids=torch.tensor([ids],dtype=torch.int64),position_ids=torch.tensor([pos],dtype=torch.int64),attention_mask=torch.ones((1,offset+len(ids)),dtype=torch.int64),past_key_values=cache,use_cache=True)
            cache=out.past_key_values;value=model.lm_head(out.last_hidden_state).numpy()
            if value.dtype!=np.float32 or value.shape!=(1,len(ids),source.vocab) or not np.isfinite(value).all():fail('actual HF returned incompatible/nonfinite complete vocabulary rows')
            row=value[0,-1].copy();rows.append(row);offset+=len(ids);steps.append({'consumed_ids':ids,'queried_logit_position':offset-1,'argmax':int(np.argmax(row))})
            deadline.check('after actual HF forward')
    return np.stack(rows),steps


def write_rows(output,rows,steps,source,source_pins,inputs_sha,np,label):
    output.mkdir(exist_ok=False);raw=np.asarray(rows,dtype='<f4').tobytes();(output/'logits.f32').write_bytes(raw)
    record={'status':'generated independent same-original-quantized-source reference; Native acceptance separate','reference':label,'model_sha256':MODEL_SHA256,'model_bytes':MODEL_BYTES,'geometry':source.geometry,'storage':source.storage,'inputs_sha256':inputs_sha,'source_pins':source_pins,'steps':steps,'outputs':{'shape':[len(steps),source.vocab],'dtype':'float32','raw_endian':'little','logits_raw_sha256':hashlib.sha256(raw).hexdigest()},'scope':'two complete queried vocabulary rows; original GGUF weights decoded toF32 and F32 arithmetic; no upstream F32 weights or Native arrays used as expected; not Native full-KV or allpromptrows'}
    save(output/'receipt.json',record);return record


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',type=Path,required=True);parser.add_argument('--repo-root',type=Path,required=True);parser.add_argument('--inputs-json',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--max-seconds',type=float,default=900);parser.add_argument('--native-prefix',type=Path);parser.add_argument('--native-stdout',type=Path);args=parser.parse_args()
    if args.max_seconds<=0 or not args.max_seconds<86400:fail('supply positive bounded --max-seconds below1day and an external watchdog')
    if bool(args.native_prefix)!=bool(args.native_stdout):fail('supply both Native prefix/stdout or neither; comparisons happen only after independent forwards')
    out=args.out.resolve();model=args.model.resolve(strict=True)
    if out.exists() or out.is_relative_to(model.parent):fail('use a fresh output directory outside original model directory; no source/cache writes are allowed')
    deadline=Deadline(args.max_seconds);package=Path(__file__).resolve().parent;pins,pins_sha=bounded_json(package/'source-pins.json');header,header_sha=bounded_json(package/'audited-header.json')
    if header_sha!=pins['audited_header']['sha256']:fail('bundled audited header changed')
    inputs,inputs_sha=bounded_json(args.inputs_json)
    if inputs.get('schema')!='gpt2-original-gguf-inputs-v1' or inputs.get('model_sha256')!=MODEL_SHA256:fail('inputs must explicitly bind the pinned original model and measured tokenizer IDs')
    ids=inputs.get('prompt_ids');cap=inputs.get('context_ceiling')
    if not isinstance(ids,list) or not ids or any(type(i)is not int or i<0 for i in ids) or type(cap)is not int or not 1<len(ids)+1<=cap:fail('supply nonempty exact token IDs and positive context ceiling leaving one cached position')
    repo=args.repo_root.resolve(strict=True);math_path=repo/pins['tiny_math']['relative_path'];compare_path=repo/pins['comparator']['relative_path']
    for role,path in [('tiny_math',math_path),('comparator',compare_path)]:
        if sha(path)!=pins[role]['sha256']:fail(f'{role}: merged source differs from reviewed pin; re-audit before executing')
    try:actual_versions={name:importlib.metadata.version(name) for name in pins['runtime_versions']}
    except importlib.metadata.PackageNotFoundError as error:fail(f'missing reviewed reference dependency {error}; use the pinned Python environment, not an arbitrary system python')
    if actual_versions!=pins['runtime_versions']:fail('actual reference package versions differ from reviewed pins; re-audit rather than substitute an oracle')
    import numpy as np
    import gguf
    from gguf import GGUFReader
    from gguf.quants import dequantize
    import torch
    from transformers import GPT2Config,GPT2LMHeadModel,DynamicCache
    actual_sources={'gguf_reader':Path(inspect.getfile(GGUFReader)),'gguf_quants':Path(inspect.getfile(dequantize)),'hf_config':Path(inspect.getfile(GPT2Config)),'hf_model':Path(inspect.getfile(GPT2LMHeadModel)),'hf_activations':Path(inspect.getfile(GPT2LMHeadModel)).parents[2]/'activations.py','gguf_constants':Path(inspect.getfile(GGUFReader)).with_name('constants.py')}
    for role,path in actual_sources.items():
        if sha(path)!=pins[role]['sha256']:fail(f'{role}: actual installed source differs from pin {path}; no substitute oracle')
    out.mkdir();source=None;summary={'status':'running','runner_sha256':sha(__file__),'pins_sha256':pins_sha,'atol':ATOL,'rtol':RTOL,'actual_runtime':{name:importlib.metadata.version(name) for name in ['numpy','gguf','torch','transformers']},'Native_outputs_used_as_math_inputs':False,'native_source_identity_verified':False,'native_provenance_requirement':'Separate actual Root source SHA/size, binary/build identity and process command/exit receipt required; probe stdout only carries numerical/history fields','python':sys.version,'platform':sys.platform}
    try:
        source=OriginalSource(model,header,np,GGUFReader,dequantize,deadline)
        if cap>source.context or any(i>=source.vocab for i in ids):fail('prompt IDs/context exceed actual source vocabulary/position table')
        chunks=[ids,[ids[-1]]];positions=[list(range(len(ids))),[len(ids)]]
        math=runpy.run_path(str(math_path));literal_reference=math['reference']
        deadline.check('before independent NumPy forward');arrays=literal_reference(source,chunks,positions);deadline.check('after independent NumPy forward')
        numpy_rows=np.stack([step['logits'][0,-1].copy() for step in arrays])
        if numpy_rows.dtype!=np.float32 or numpy_rows.shape!=(2,source.vocab) or not np.isfinite(numpy_rows).all():fail('NumPy complete rows must be actual finite F32')
        steps=[];length=0
        for chunk,row in zip(chunks,numpy_rows,strict=True):length+=len(chunk);steps.append({'consumed_ids':chunk,'queried_logit_position':length-1,'argmax':int(np.argmax(row))})
        write_rows(out/'numpy',numpy_rows,steps,source,pins,inputs_sha,np,'merged pureGPT2 NumPy equations over originalmixedGGUF')
        del arrays
        hf,hf_steps=hf_rows(source,chunks,positions,np,torch,GPT2Config,GPT2LMHeadModel,DynamicCache,deadline)
        write_rows(out/'hf',hf,hf_steps,source,pins,inputs_sha,np,'actual pinned GPT2HF eagerCPU from SAME decodedGGUF, explicituntiedhead')
        comparator=runpy.run_path(str(compare_path))
        # compare_row accepts plain Python floats; cast only the observations,
        # never alter model values or tolerances.
        summary['HF_vs_NumPy']=[comparator['compare_row']([float(x)for x in a],[float(x)for x in b],ATOL,RTOL)for a,b in zip(numpy_rows,hf,strict=True)]
        if any(row['failed_values'] for row in summary['HF_vs_NumPy']):fail('samequant-source actualHF versusNumPy exceeds frozen checkpoint rule; investigate, never relax tolerance')
        if args.native_prefix:
            summary['Native_vs_NumPy']=comparator['run'](out/'numpy',args.native_prefix,args.native_stdout,ATOL,RTOL)
            summary['Native_vs_HF']=comparator['run'](out/'hf',args.native_prefix,args.native_stdout,ATOL,RTOL)
            if any(not summary[name]['status'].startswith('passed') for name in ['Native_vs_NumPy','Native_vs_HF']):fail('complete original-source Native rows exceed frozen rule; retain difference, do not attribute it away as quantization')
            summary['greedy_ids_equal']=all(row['reference_argmax']==row['candidate_argmax'] for name in ['Native_vs_NumPy','Native_vs_HF'] for row in summary[name]['rows'])
            if not summary['greedy_ids_equal']:fail('fullrowtolerance passed but actualgreedyIDs differ; greedy parity is not established')
            summary['status']='passed complete supplied-candidate/NumPy/HF numerical-history comparisons; Native execution/source/build identity external'
        else:summary['status']='generated independent references; Native numerical acceptance NOT performed'
        source.recheck('after all independent forwards');summary['source_unchanged']=True;summary['geometry']=source.geometry;summary['retained_original_descriptor_identity']=source.initial
        for role,path in actual_sources.items():
            if sha(path)!=pins[role]['sha256']:fail(f'{role}: primary source changed during reference')
        for role,path in [('tiny_math',math_path),('comparator',compare_path)]:
            if sha(path)!=pins[role]['sha256']:fail(f'{role}: reviewed math/comparator changed during reference')
        if sha(package/'source-pins.json')!=pins_sha or sha(package/'audited-header.json')!=header_sha:fail('bundled source facts changed during reference')
        save(out/'summary.json',summary)
    except BaseException as error:
        summary.update(status='failed',error=repr(error));save(out/'failure.json',summary);raise
    finally:
        if source is not None:source.close()


if __name__=='__main__':main()
