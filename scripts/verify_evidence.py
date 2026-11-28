"""Verify all recorded runs and their source/executable provenance, without rerunning a benchmark."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from run_experiment import ROOT, load_run, verify_run

def sha(data): return hashlib.sha256(data).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--legacy',type=Path,help='Optional original OpenMP reference directory')
    parser.add_argument('--record-lf-hashes',action='store_true',help='Record LF hashes only after verifying every original raw source hash')
    args=parser.parse_args()
    directory=args.directory.resolve()
    path=directory/'environment.json'
    metadata=json.loads(path.read_text(encoding='utf-8'))
    reference_entry=next(x for x in metadata['runs'] if x['variant']=='sequential_1')
    reference=load_run(directory/reference_entry['directory'])
    if args.legacy:
        verify_run(reference,load_run(args.legacy.resolve()))
        print('PASS: identical model/data/results to original OpenMP reference')
    groups=Counter(); directories=set(); maximum=0.
    expected={t['id']:t for t in reference['trials']}
    for item in metadata['runs']:
        if item['directory'] in directories: raise ValueError('Duplicate run directory in manifest')
        directories.add(item['directory'])
        run=load_run(directory/item['directory'])
        cuda=run['summary']['mode']=='cuda'
        verify_run(run,reference,tolerance=1e-9 if cuda else 1e-12)
        groups[(run['summary']['order'],item['variant'],item['warmup'])]+=1
        if cuda:
            maximum=max(maximum,max(abs(float(t['validation_loss'])-float(expected[t['id']]['validation_loss'])) for t in run['trials']))
    variants={item['variant'] for item in metadata['runs']}
    for order in ('original','shuffled'):
        for variant in variants:
            if groups[(order,variant,True)]!=1 or groups[(order,variant,False)]!=metadata['repeats']:
                raise ValueError(f'Incomplete repetition count: {order}/{variant}')
    if maximum!=metadata['max_cuda_loss_difference']: raise ValueError('Incorrect recorded maximum CUDA difference')
    print(f'PASS: {len(directories)} runs, {sum(not x["warmup"] for x in metadata["runs"])} measured; winner {reference["summary"]["best_id"]}; max CUDA loss difference {maximum:.17g}')
    normalized={}
    for name,expected_hash in metadata['source_sha256'].items():
        data=(ROOT/name).read_bytes()
        normalized[name]=sha(data.replace(b'\r\n',b'\n'))
        if args.record_lf_hashes:
            if sha(data)!=expected_hash: raise ValueError(f'Original source changed before LF provenance capture: {name}')
        elif sha(data)!=expected_hash and normalized[name]!=metadata.get('source_lf_sha256',{}).get(name):
            raise ValueError(f'Source checksum mismatch: {name}')
    if args.record_lf_hashes:
        metadata['source_lf_sha256']=normalized
        metadata['source_hash_note']='source_sha256 records exact bytes used on Torus. source_lf_sha256 normalizes only CRLF to LF for Git checkouts; captured after checking every original raw hash. No code or measurement changed.'
        path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checked=0
    for name,expected_hash in metadata['executable_sha256'].items():
        executable=ROOT/'build'/name
        if executable.exists():
            if sha(executable.read_bytes())!=expected_hash: raise ValueError(f'Executable checksum mismatch: {name}')
            checked+=1
    print(f'PASS: {len(normalized)} source files; {checked} available executable checksums (absent binaries not checked)')

if __name__=='__main__': main()
