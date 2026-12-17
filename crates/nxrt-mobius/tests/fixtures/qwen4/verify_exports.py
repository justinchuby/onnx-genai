"""Read-only terminal acceptance checks after actual Root-controlled execution."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('run_dir',type=Path);args=p.parse_args();root=args.run_dir
    oracle=Path(__file__).with_name('reference.py')
    sources=[];proof=[]
    for role in ['native-hybrid','native-task']:
        d=root/role;doc=json.loads((d/'export.json').read_text());source=d/'synthetic-qwen4exp.gguf';digest=sha(source)
        assert doc['source_gguf_sha256']==digest
        assert doc['raw_export_sha256']==sha(d/'raw-export.json')
        receipt=json.loads((root/(role+'-numpy')/'receipt.json').read_text())
        assert receipt['status']=='passed independent reference generation and actual Native comparison',receipt
        assert receipt['native_compared'] is True
        assert receipt['source_sha256']==digest and receipt['oracle_sha256']==sha(oracle)
        assert receipt['compared_output_arrays']==50
        assert receipt['native_intermediate_diagnostics_compared'] is False
        assert len(receipt['wrongcontrols'])==9
        for name,control in receipt['wrongcontrols'].items():
            assert control['final_arrays_beyond_tolerance'] or control['local_arrays_beyond_same_tolerance'],name
        states={'gconv','grecurrent','ple_tokens','ple_conv','key','value','pooled','tail'};outputs=states|{'hidden','logits'}
        with np.load(root/(role+'-numpy')/'expected.npz',allow_pickle=False) as expected:
            for run,count in [('whole',1),('chunked',4)]:
                actual=doc[run]['steps'];assert len(actual)==count
                for i,step in enumerate(actual):
                    assert set(step['outputs'])==outputs
                    for name in outputs:
                        array=expected[f'{run}.{i}.outputs.{name}']
                        assert list(array.shape)==step['outputs'][name]['shape']
        sources.append(digest);proof.append({'role':role,'source_sha256':digest,'receipt_sha256':sha(root/(role+'-numpy')/'receipt.json'),'compared_output_arrays':50,'scope':'whole+4chunk actual Native outputs against original-source independent NumPy; local diagnostics saved, not Native-intermediate proof'})
    assert sources[0]==sources[1],'hand-composed backbone and public GGUF Task must use identical original synthetic bytes'
    print(json.dumps({'status':'verified existing actual terminal receipts','cohorts':proof,'same_original_gguf':True},indent=2))
if __name__=='__main__':main()
