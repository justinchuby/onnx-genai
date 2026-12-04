"""Dynamic decision-head media fixture: explicit encoded ports, no downloaded model."""
from pathlib import Path
import importlib.util, json, shutil, sys

def emit(root, base_root, assets):
    root,base_root,assets=Path(root),Path(base_root),Path(assets)
    spec=importlib.util.spec_from_file_location('typed_decision_fixture',base_root/'generate.py')
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    base.emit(root,base_root/'tokenizer.json')
    original=(root/'model.onnx.textproto').read_text()
    def model(spoken):
        fields=[('state_image','image_bytes',1e-5),('state_audio','audio_bytes',2e-6)]
        if spoken:fields.append(('spoken','spoken_bytes',3e-6))
        def node(kind,inputs,output,**attrs):
            return 'node { '+''.join('input: '+json.dumps(n)+' 'for n in inputs)+'output: '+json.dumps(output)+' op_type: '+json.dumps(kind)+' '+''.join('attribute { name: '+json.dumps(k)+' i: '+str(v)+' type: INT } 'for k,v in attrs.items())+'}'
        extra=[];initializers=[];inputs=[];previous=None
        for name,symbol,scale in fields:
            inputs.append('input { name: '+json.dumps(name)+' type { tensor_type { elem_type: 2 shape { dim { dim_param: '+json.dumps(symbol)+' } } } } }')
            initializers.append('initializer { name: '+json.dumps(name+'_scale')+' data_type: 1 float_data: '+repr(scale)+' }')
            extra.extend([node('Cast',[name],name+'_f32',to=1),node('ReduceSum',[name+'_f32','axis0'],name+'_sum',keepdims=0),node('Mul',[name+'_sum',name+'_scale'],name+'_offset')])
            if previous is None:previous=name+'_offset'
            else:
                extra.append(node('Add',[previous,name+'_offset'],name+'_combined'));previous=name+'_combined'
        extra.append(node('Add',['typed_values_base',previous],'typed_values'))
        lines=original.splitlines();matches=[i for i,l in enumerate(lines)if 'output: "typed_values"'in l]
        assert len(matches)==1;i=matches[0];lines[i]=lines[i].replace('output: "typed_values"','output: "typed_values_base"');lines[i+1:i+1]=extra
        assert lines[-1]=='}';lines[-1:-1]=initializers+inputs
        return '\n'.join(lines)+'\n'
    (root/'model.onnx.textproto').write_text(model(False));(root/'model-spoken.onnx.textproto').write_text(model(True))
    metadata=json.loads((root/'inference_metadata.json').read_text());workflow=metadata['pipeline']['workflow'];decision=metadata['profiles']['decision_head']['decision']
    decision['media']=[{'kind':'image','input':'state.image'},{'kind':'audio','input':'state.audio'}]
    decision['spoken_instructions']='question.audio'
    decision['set']['media_order']='grouped_kinds';decision['set']['execution']['spoken']='independent'
    decision['set']['recipe']['question']['template']='{% if spoken_instructions %}world{% else %}{{ instructions }}{% endif %}'
    for name,symbol in [('state.image','image_bytes'),('state.audio','audio_bytes'),('question.audio','spoken_bytes')]:
        workflow['inputs'][name]={'contract':{'dtype':'uint8','shape':[symbol]},'role':{'kind':'opaque'},'source':{'kind':'application','name':name},'required':name!='question.audio'}
    workflow['inputs']['question.audio']['present_as']='spoken.present'
    head=workflow['steps'][0];plain_inputs=dict(head['inputs'],state_image='state.image',state_audio='state.audio')
    def invoke(component,spoken):
        values=dict(plain_inputs)
        if spoken:values['spoken']='question.audio'
        return {'kind':'invoke','component':component,'inputs':values,'outputs':{n:component+'.'+n for n in workflow['outputs']}}
    workflow['components']={'plain':{'implementation':{'kind':'onnx','artifact':'model.onnx.textproto'}},'spoken':{'implementation':{'kind':'onnx','artifact':'model-spoken.onnx.textproto'}}}
    workflow['steps'][0]={'kind':'branch','predicate':'spoken.present','cases':{'false':invoke('plain',False),'true':invoke('spoken',True)},'outputs':{'head.'+n:{'cases':{'false':'plain.'+n,'true':'spoken.'+n}}for n in workflow['outputs']}}
    (root/'inference_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    for name in ['white.png','black.png']:shutil.copyfile(assets/name,root/name)
if __name__=='__main__':emit(*sys.argv[1:])
