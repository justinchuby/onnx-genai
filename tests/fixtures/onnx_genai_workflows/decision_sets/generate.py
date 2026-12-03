"""Reproducible numeric fixture; standard library only, no downloaded model."""
import json,math,shutil
from pathlib import Path

def emit(root, tokenizer):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    nodes=[];initializers=[]
    def const(name,values,dtype,shape):
        field='float_data'if dtype==1 else'int64_data'
        initializers.append('initializer { name: '+json.dumps(name)+' data_type: '+str(dtype)+' '+''.join('dims: '+str(d)+' 'for d in shape)+''.join(field+': '+repr(v)+' 'for v in values)+'}')
    def op(kind,inputs,output,**attributes):
        nodes.append('node { '+''.join('input: '+json.dumps(n)+' 'for n in inputs)+'output: '+json.dumps(output)+' op_type: '+json.dumps(kind)+' '+''.join('attribute { name: '+json.dumps(k)+' i: '+str(v)+' type: INT } 'for k,v in attributes.items())+'}')
    const('axes03',[0,1],7,[2]);const('axis0',[0],7,[1]);const('axis1',[1],7,[1]);const('axislast',[-1],7,[1]);const('rolecolumn',[0],7,[])
    const('embedding',[(i-4)/8 for i in range(32)],1,[32,1]);const('role_weights',[1.,2.,3.,4.,5.,6.],1,[6])
    label_weights=[(-1.)**i*(i+1)/16 for i in range(32)]
    const('label_weights',label_weights,1,[32]);const('label_row',label_weights,1,[1,32])
    op('Squeeze',['tokens','axis0'],'flat_tokens');op('Gather',['embedding','flat_tokens'],'embedded',axis=0)
    op('Gather',['token_spans','rolecolumn'],'roles',axis=1);op('Gather',['role_weights','roles'],'role_scale',axis=0)
    op('Unsqueeze',['role_scale','axis1'],'role_column');op('Mul',['embedded','role_column'],'typed_values')
    op('Squeeze',['attention_bias','axes03'],'attention');op('Softmax',['attention'],'attention_weights',axis=-1)
    op('MatMul',['attention_weights','typed_values'],'context');op('Gather',['context','answer_positions'],'answer_context',axis=0)
    op('MatMul',['answer_context','label_row'],'label_logits')
    op('Gather',['answer_context','label_questions'],'option_context',axis=0);op('Squeeze',['option_context','axis1'],'option_context_flat')
    op('Gather',['label_weights','label_ids'],'group_weights',axis=0);op('Cast',['label_mask'],'group_mask',to=1)
    op('Mul',['group_weights','group_mask'],'masked_weights');op('ReduceSum',['masked_weights','axislast'],'label_weight',keepdims=0)
    op('Mul',['option_context_flat','label_weight'],'scores');op('ReduceMax',['scores','axis0'],'score_max',keepdims=0)
    op('Sub',['scores','score_max'],'shifted_scores');op('Exp',['shifted_scores'],'positive_scores')
    op('Unsqueeze',['label_questions','axis0'],'qrow');op('Unsqueeze',['label_questions','axis1'],'qcolumn')
    op('Equal',['qrow','qcolumn'],'same_question');op('Cast',['same_question'],'question_membership',to=1)
    op('Unsqueeze',['positive_scores','axis1'],'score_column');op('MatMul',['question_membership','score_column'],'denominator_column')
    op('Squeeze',['denominator_column','axis1'],'denominators');op('Div',['positive_scores','denominators'],'probabilities');op('Size',['tokens'],'prompt_tokens')
    shapes={'tokens':(7,[1,'sequence']),'token_spans':(7,['sequence',4]),'attention_bias':(1,[1,1,'sequence','sequence']),
        'answer_positions':(7,['questions']),'label_ids':(7,['offered','label_tokens']),'label_mask':(7,['offered','label_tokens']),'label_questions':(7,['offered'])}
    def typed(kind,name,dtype,shape):
        dims=''.join('dim { '+('dim_value: '+str(d)if isinstance(d,int)else'dim_param: '+json.dumps(d))+' } 'for d in shape)
        return kind+' { name: '+json.dumps(name)+' type { tensor_type { elem_type: '+str(dtype)+' shape { '+dims+'} } } }'
    model='ir_version: 11\nopset_import { domain: "" version: 18 }\ngraph { name: "typed_set_attention_fixture"\n'+'\n'.join(nodes+initializers+[typed('input',name,*value)for name,value in shapes.items()]+[typed('output','probabilities',1,['offered']),typed('output','label_logits',1,['questions',32]),typed('output','prompt_tokens',7,[])])+'\n}\n'
    (root/'model.onnx.textproto').write_text(model);shutil.copyfile(tokenizer,root/'tokenizer.json')
    names={name:'set.'+name for name in shapes}
    inputs={}
    for name,(dtype,shape)in shapes.items():
        role={'kind':'runtime','version':'1.0','role':'prompt_tokens'}if name=='tokens'else{'kind':'opaque'}
        source={'kind':'request'}if name=='tokens'else{'kind':'application','name':names[name]}
        inputs[names[name]]={'contract':{'dtype':'float32'if dtype==1 else'int64','shape':shape},'role':role,'source':source,'required':True}
        if name=='tokens':inputs[names[name]]['contract']['batch_layout']={'kind':'request_aligned','axis':0}
    outputs={name:{'contract':{'dtype':dtype,'shape':shape},'family':{'kind':'materialized'},'role':'tensor','stage':'pre_adapter'}for name,dtype,shape in [('probabilities','float32',['offered']),('label_logits','float32',['questions',32]),('prompt_tokens','int64',[])]}
    metadata={'schema_version':'v1.24','package':{'tokenizer':{'algorithm':'word_level','vocab_size':32,'artifacts':[{'location':'tokenizer.json'}],'special_tokens':{'bos_token_id':2,'eos_token_id':[3]}}},
      'profiles':{'decision_head':{'kind':'decision','version':'4','outputs':{name:name for name in outputs},'decision':{
        'input_policy':{'state':'payload_or_null','instructions':{'kind':'required','payload':'text'},'default_type':'choice','choice':{'kind':'dynamic','minimum':2,'order':'request','descriptions':'payload','nonempty_keys':True},'score':{'minimum':2,'maximum':3,'descriptions':'payload','legend':'structured'},'noul':{'order':'false_first','criteria':{'kind':'strict','descriptions':'payload'}}},'max_options':3,'variants':'direct','choice_confidence':'uniform_margin','score_confidence':'mode_distance','score':'expected_level',
        'set':{'execution':{'mode':'packed','max_questions':2,'spoken':'reject'},'media_order':'declared_mixed','attention':'causal',
          'recipe':{'shared':{'source':'rendered','template':'{{ state }}'},'question':{'source':'rendered','template':'{{ instructions }}'},'option':{'source':'rendered','template':'{{ option.description }}'},'answer':{'source':'literal','text':'the','parse_special':False}},
          'inputs':{name:names[name]for name in shapes if name!='tokens'},'span_codes':{'shared':0,'choice':1,'score':2,'noul':3,'option':4,'answer':5},'labels':['hello','world','the']}}}},
      'pipeline':{'workflow':{'storage_policy':'private_host','publication_mode':'commit_only','manifest':{},'inputs':inputs,'outputs':outputs,'components':{'head':{'implementation':{'kind':'onnx','artifact':'model.onnx.textproto'}}},
        'steps':[{'kind':'invoke','component':'head','inputs':names,'outputs':{name:'head.'+name for name in outputs}}]+[{'kind':'emit','value':'head.'+name,'output':name,'mode':'replace'}for name in outputs]}}}
    (root/'inference_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
if __name__=='__main__':
    import sys
    emit(Path(sys.argv[1]),Path(sys.argv[2]))
