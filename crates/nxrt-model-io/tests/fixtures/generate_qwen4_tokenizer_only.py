"""Reproduce tokenizer-only GGUF from pinned original official source data.

No model/weights, network, library environment or vocabulary truncation. Run
under the same resource lock as the subsequent Rust acceptance driver.
"""
from pathlib import Path
import hashlib,json,struct,sys
REV='849378c8db0d4537b7c6731738147378729d8920'
EXPECTED={
 'tokenizer-compat/tokenizer.json':'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e',
 'tokenizer_config.json':'905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15',
 'tiktoken.model':'0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def string(value):
 b=value.encode('utf-8');return struct.pack('<Q',len(b))+b

def looks_special(token):
 # Pinned conversion/base.py does_token_look_special: these false-special
 # AddedTokens still become CONTROL, rather than USER_DEFINED, in GGUF.
 return (token in ('<pad>', '<mask>', '<2mass>', '[@BOS@]')
  or (token.startswith('<|') and token.endswith('|>'))
  or (token.startswith('<｜') and token.endswith('｜>'))
  or (token.startswith('<unused') and token.endswith('>')))

def main():
 source=Path(sys.argv[1]);output=Path(sys.argv[2]);output.mkdir(exist_ok=False)
 for name,sha in EXPECTED.items():
  if digest(source/name)!=sha:raise ValueError(f'original pinned source mismatch: {name}; fetch exact HF revision {REV}')
 compat=json.loads((source/'tokenizer-compat/tokenizer.json').read_text());config=json.loads((source/'tokenizer_config.json').read_text())
 vocab=compat['model']['vocab'];count=248320
 # Exact conversion/base.py get_vocab_base() row census: named source rows,
 # explicit AddedTokens, then missing rows become [PAD{id}] of UNUSED type5.
 tokens=[f'[PAD{i}]' for i in range(count)];types=[5]*count
 for spelling,id in vocab.items():
  assert 0<=id<count;tokens[id]=spelling;types[id]=1
 for token in compat['added_tokens']:
  id=token['id'];assert 0<=id<count;tokens[id]=token['content'];types[id]=3 if token['special'] or looks_special(token['content']) else 4
 assert len(vocab)==248044 and len(compat['added_tokens'])==33
 assert len(set(tokens))==count
 assert types.count(1)==248044 and types.count(3)==33 and types.count(4)==0 and types.count(5)==243
 merges=[' '.join(pair) if isinstance(pair,list) else pair for pair in compat['model']['merges']]
 def array_str(values):return struct.pack('<IQ',8,len(values))+b''.join(map(string,values))
 facts=[('general.name',8,string('Pinned Qwen4 tokenizer-only original vocabulary')),
  ('tokenizer.ggml.model',8,string('gpt2')),('tokenizer.ggml.pre',8,string('qwen4')),
  ('tokenizer.ggml.tokens',9,array_str(tokens)),('tokenizer.ggml.token_type',9,struct.pack('<IQ',5,len(types))+struct.pack(f'<{len(types)}i',*types)),
  ('tokenizer.ggml.merges',9,array_str(merges)),('tokenizer.ggml.add_bos_token',7,b'\x00'),('tokenizer.ggml.add_eos_token',7,b'\x00')]
 # The tokenizer config names actual boundary tokens. No guessed ID assignment.
 ids={value:id for id,value in enumerate(tokens)}
 for field,key in [('eos_token','tokenizer.ggml.eos_token_id'),('pad_token','tokenizer.ggml.padding_token_id')]:
  value=config.get(field)
  if value is not None:
   if isinstance(value,dict):value=value['content']
   facts.append((key,4,struct.pack('<I',ids[value])))
 blob=b'GGUF'+struct.pack('<IQQ',3,0,len(facts))+b''.join(string(key)+struct.pack('<I',kind)+data for key,kind,data in facts)
 path=output/'qwen4-tokenizer-only.gguf';path.write_bytes(blob)
 receipt={'status':'generated tokenizer-only source; no Rust execution','hf_revision':REV,'converter_revision':'230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d',
  'source_sha256':EXPECTED,'output':str(path),'bytes':len(blob),'sha256':digest(path),'tensors':0,'rows':count,'base_rows':len(vocab),'named_special_rows':types.count(3),'user_defined_rows':types.count(4),'unused_rows':types.count(5),'merges':len(merges),
  'exact_scope':'converter token/pre/type/merge layout with tokenizer-config boundary facts; not a model conversion or a claim every native reserved spelling exists in GGUF'}
 (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
