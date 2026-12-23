"""Apply the trained E1D0 checkpoint to real clinical mixtures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from final_code.deconvolution.predict import load_model,tensor

ROOT = Path(__file__).parent
torch.set_num_threads(2)
model = load_model('E1D0')
gene_map=pd.read_csv(ROOT/'data'/'gencode.v36.annotation.gtf.gene.probemap',sep='\t',dtype=str).sort_values('id').drop_duplicates('gene').set_index('gene').id.to_dict()
GENE_ORDER='ensembl_id'

@torch.inference_mode()
def predict(out):
    data = np.load(out.parent/'nmf.npz')
    ref = np.load(out/'reference.npz')
    genes=data['genes']
    order=np.asarray(sorted(range(len(genes)),key=lambda i:(gene_map.get(genes[i],'ZZZ'+genes[i]),genes[i])))
    restore=np.argsort(order)
    profiles = tensor(data['profiles'].T[:,order])
    references = tensor(ref['reference'].T[:,order])
    pairs = tensor(ref['pair'])
    bulk = data['bulk']
    predictions=[]
    refined=None
    for start in range(0,len(bulk),100):
        actual=bulk[start:start+100,order]
        padded=np.concatenate([actual,np.repeat(actual[-1:],100-len(actual),axis=0)])
        result=model(profiles,references,pairs,tensor(padded),shuffle_components=False)
        predictions.append(result.proportions.numpy()[:len(actual)])
        refined=result.refined_profiles.numpy()[:,restore]
    p=np.concatenate(predictions)
    if not (np.isfinite(p).all() and np.isfinite(refined).all() and np.allclose(p.sum(axis=1),1,atol=1e-5)):
        raise ValueError('Nonfinite or invalid fractions')
    labels=ref['labels']
    pd.DataFrame(p,index=data['samples'],columns=labels).to_csv(out/'E1D0_proportions.csv',index_label='sample')
    pd.DataFrame(data['proportions'],index=data['samples'],columns=labels).to_csv(out/'NMF_proportions.csv',index_label='sample')
    pd.DataFrame(refined.T,index=data['genes'],columns=labels).to_csv(out/'E1D0_profiles.csv',index_label='gene')
    error=np.linalg.norm(bulk-p@refined)/np.linalg.norm(bulk)
    (out/'prediction.json').write_text(json.dumps({'model':'E1D0','gene_order':GENE_ORDER,'patients':len(p),'reconstruction_error':float(error)},indent=2))
    print('predicted',out.relative_to(ROOT),round(error,4),flush=True)

if __name__=='__main__':
    for status in sorted((ROOT/'results').rglob('summary.json')):
        out=status.parent
        if (out/'prediction.json').exists() and json.loads((out/'prediction.json').read_text()).get('gene_order')==GENE_ORDER:
            continue
        try:
            predict(out)
        except Exception as exc:
            print('prediction failed',out,repr(exc),flush=True)
