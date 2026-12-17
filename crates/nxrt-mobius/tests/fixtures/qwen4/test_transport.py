"""Pure transport countercontrols; no GGUF/model or Native reference execution."""
from pathlib import Path
import copy, hashlib, json, runpy
import numpy as np
source=Path(__file__).with_name('reference.py')
m=runpy.run_path(str(source))
wanted={'tokens':np.array([[2,3]],np.int64),'hidden':np.array([[[0.25,-0.5]]],np.float32),'mask':np.array([[True,False]],np.bool_)}
actual={key:m['encode'](value) for key,value in wanted.items()}
m['compare_outputs'](actual,wanted,'positive')
rejected=[]
for case in ['wrong_i64_label','wrong_f32_label','missing_key','extra_key','fractional_i64_carrier','integer_bool_carrier','wrong_shape','short_values','wrong_value','boolean_f32_carrier','wrong_bool_value']:
    bad=copy.deepcopy(actual)
    if case=='wrong_i64_label':bad['tokens']['dtype']='F32'
    elif case=='wrong_f32_label':bad['hidden']['dtype']='I64'
    elif case=='missing_key':del bad['hidden']
    elif case=='extra_key':bad['unrequested']=copy.deepcopy(bad['hidden'])
    elif case=='fractional_i64_carrier':bad['tokens']['values'][0]=2.5
    elif case=='integer_bool_carrier':bad['mask']['values'][0]=1
    elif case=='wrong_shape':bad['hidden']['shape']=[2]
    elif case=='short_values':bad['hidden']['values'].pop()
    elif case=='boolean_f32_carrier':bad['hidden']['values'][0]=True
    elif case=='wrong_bool_value':bad['mask']['values'][0]=False
    else:bad['hidden']['values'][0]=0.75
    try:m['compare_outputs'](bad,wanted,case)
    except (ValueError,AssertionError):rejected.append(case)
    else:raise AssertionError(f'{case} incorrectly accepted')
assert len(rejected)==11
print(json.dumps({'status':'passed pure transport comparison controls only','accepted':1,'rejected':rejected,'reference_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'test_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'full_model_run':False,'Native_run':False},indent=2))
