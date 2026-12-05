"""Bind an actual Native raw export to its exact tiny source, without rewriting it."""
from pathlib import Path
import argparse, hashlib, json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('raw_export',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    raw=args.raw_export.resolve(strict=True)
    if raw.stat().st_size>8*1024*1024:
        raise ValueError('tiny Native export exceeds 8MiB bound')
    document=json.loads(raw.read_text())
    if document.get('version')!=1 or document.get('synthetic') is not True:
        raise ValueError('expected synthetic Native protocol version1')
    source=Path(document['source_gguf']).resolve(strict=True)
    if source.parent!=raw.parent or source.name!='synthetic-qwen4exp.gguf':
        raise ValueError('source must be the actual adjacent exported tiny GGUF')
    if source.stat().st_size!=document['source_gguf_bytes'] or source.stat().st_size>1024*1024:
        raise ValueError('actual source length changed or exceeds 1MiB fixture bound')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    document['source_gguf_sha256']=digest
    document['source_hash_status']='bound to actual unchanged exported bytes'
    document['raw_export_sha256']=hashlib.sha256(raw.read_bytes()).hexdigest()
    document['hash_binding_helper_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # No upgrade from source-only to a numerical comparison claim here.
    document['independent_reference_status']='pending separate scalar/NumPy comparison'
    with args.output.open('x') as stream:
        json.dump(document,stream,indent=2,allow_nan=False)
        stream.write('\n')

if __name__=='__main__':
    main()
