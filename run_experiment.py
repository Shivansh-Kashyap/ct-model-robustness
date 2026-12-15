"""Reproducible training, calibration and separately gated test evaluation."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments'
SEEDS=[7,42,123]
BUDGETS=[.1,.3,1.]
ARMS=['resized28','native64']

def write_json(path, data):
    path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def model():
    return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((7,7)),nn.Flatten(),nn.Linear(1568,64),nn.ReLU(),nn.Linear(64,11))

def nll(logits, y, temperature=1.):
    z=logits/temperature
    return float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y]))

def metrics(logits,y,temperature=1.):
    p=softmax(logits/temperature,axis=1)
    pred=p.argmax(1)
    confidence=p.max(1)
    correct=pred==y
    ece=0.
    for j in range(15):
        mask=(confidence>=j/15)&((confidence<(j+1)/15) if j<14 else (confidence<=1))
        if mask.any():
            ece+=mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
    high=confidence>=.9
    return dict(accuracy=float(accuracy_score(y,pred)),
        macro_recall=float(recall_score(y,pred,labels=np.arange(11),average='macro',zero_division=0)),
        macro_f1=float(f1_score(y,pred,labels=np.arange(11),average='macro',zero_division=0)),
        per_class_recall=recall_score(y,pred,labels=np.arange(11),average=None,zero_division=0).tolist(),
        confusion_matrix=confusion_matrix(y,pred,labels=np.arange(11)).tolist(),
        nll=nll(logits,y,temperature),brier=float(np.mean(np.sum((p-np.eye(11)[y])**2,axis=1))),
        ece15=float(ece),high_confidence_count=int(high.sum()),
        high_confidence_errors=int((high&~correct).sum()),samples=len(y))

def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'frozen_protocol.json').exists(),'Protocol already frozen'
    with np.load(ROOT/'organamnist_64.npz') as d:
        y=d['train_labels'].reshape(-1)
        vy=d['val_labels'].reshape(-1)
    selection,calibration=train_test_split(np.arange(len(vy)),test_size=.5,random_state=2026,stratify=vy)
    arrays={'selection':selection,'calibration':calibration}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        per_class=[rng.permutation(np.flatnonzero(y==c)) for c in range(11)]
        for budget in BUDGETS:
            arrays[f's{seed}_b{int(budget*100)}']=np.concatenate([v[:round(len(v)*budget)] for v in per_class])
    assert not set(selection)&set(calibration)
    assert len(selection)+len(calibration)==len(vy)
    for seed in SEEDS:
        assert set(arrays[f's{seed}_b10'])<=set(arrays[f's{seed}_b30'])<=set(arrays[f's{seed}_b100'])
    np.savez(OUT/'splits.npz',**arrays)
    frozen={'files':{name:digest(ROOT/name) for name in ['Experiment Protocol.md','run_experiment.py']},
        'splits_sha256':digest(OUT/'splits.npz'),'torch':torch.__version__,'numpy':np.__version__,
        'seeds':SEEDS,'budgets':BUDGETS,'arms':ARMS,'selection_n':len(selection),'calibration_n':len(calibration)}
    write_json(OUT/'frozen_protocol.json',frozen)
    print('Prepared and froze protocol and paired split indices.',flush=True)

def verify_frozen():
    frozen=json.loads((OUT/'frozen_protocol.json').read_text())
    for name,value in frozen['files'].items():
        assert digest(ROOT/name)==value,f'Frozen file changed: {name}'
    assert digest(OUT/'splits.npz')==frozen['splits_sha256']

def load_images(arm,split,device):
    filename='organamnist.npz' if arm=='resized28' else 'organamnist_64.npz'
    with np.load(ROOT/filename) as d:
        x=torch.tensor(d[f'{split}_images'],dtype=torch.float32,device=device).unsqueeze(1)/255
        y=d[f'{split}_labels'].reshape(-1).copy()
    if arm=='resized28':
        x=F.interpolate(x,size=(64,64),mode='bilinear',align_corners=False)
    return x,y

def predict(net,x):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(v) for v in x.split(256)]).cpu().numpy().astype('float64')

def train():
    verify_frozen()
    assert torch.cuda.is_available()
    device=torch.device('cuda')
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True, warn_only=True)
    splits=np.load(OUT/'splits.npz')
    for arm in ARMS:
        x,y=load_images(arm,'train',device)
        vx,vy=load_images(arm,'val',device)
        selection=splits['selection']; calibration=splits['calibration']
        target=torch.tensor(y,device=device,dtype=torch.long)
        for budget in BUDGETS:
            for seed in SEEDS:
                name=f'{arm}_b{int(budget*100)}_s{seed}'
                run=OUT/name
                run.mkdir(exist_ok=True)
                if (run/'result.json').exists():
                    print('Already complete:',name,flush=True); continue
                indices=splits[f's{seed}_b{int(budget*100)}']
                torch.manual_seed(seed)
                net=model().to(device)
                initial=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
                optimizer=torch.optim.Adam(net.parameters(),lr=.001)
                generator=torch.Generator().manual_seed(seed+10000)
                best=float('inf'); stale=0; history=[]
                torch.cuda.synchronize(); start=time.perf_counter()
                for epoch in range(20):
                    net.train()
                    order=indices[torch.randperm(len(indices),generator=generator).numpy()]
                    total=0.
                    for batch_start in range(0,len(order),64):
                        batch=order[batch_start:batch_start+64]
                        optimizer.zero_grad(set_to_none=True)
                        loss=F.cross_entropy(net(x[batch]),target[batch])
                        loss.backward(); optimizer.step()
                        total+=float(loss.detach())*len(batch)
                    logits=predict(net,vx[selection])
                    score=nll(logits,vy[selection])
                    history.append(dict(epoch=epoch+1,training_loss=total/len(indices),selection_nll=score))
                    if score<best:
                        best=score; best_state=copy.deepcopy(net.state_dict()); best_epoch=epoch+1; stale=0
                    else: stale+=1
                    if stale>=5: break
                torch.cuda.synchronize(); seconds=time.perf_counter()-start
                net.load_state_dict(best_state)
                all_logits=predict(net,vx)
                fit=minimize_scalar(lambda t:nll(all_logits[calibration],vy[calibration],np.exp(t)),bounds=(-4,4),method='bounded')
                assert fit.success
                temperature=float(np.exp(fit.x))
                torch.save({k:v.cpu() for k,v in best_state.items()},run/'weights.pt')
                np.savez_compressed(run/'validation_predictions.npz',logits=all_logits,labels=vy)
                result=dict(run=name,arm=arm,budget=budget,seed=seed,training_n=len(indices),
                    initial_weights_sha256=initial,best_epoch=best_epoch,epochs_run=len(history),seconds=seconds,
                    temperature=temperature,history=history,
                    selection_raw=metrics(all_logits[selection],vy[selection]),
                    calibration_raw=metrics(all_logits[calibration],vy[calibration]),
                    calibration_scaled=metrics(all_logits[calibration],vy[calibration],temperature))
                write_json(run/'result.json',result)
                print(f'{name}: {len(history)} epochs, {seconds:.1f}s, selection macro recall={result["selection_raw"]["macro_recall"]:.4f}',flush=True)
                del net,optimizer,best_state
        del x,vx,target
        torch.cuda.empty_cache()

def test():
    verify_frozen()
    results=list(OUT.glob('*/result.json'))
    assert len(results)==18,'All 18 training runs required'
    assert not (OUT/'test_results.json').exists(),'Test evaluation already exists'
    device=torch.device('cuda')
    output=[]
    for arm in ARMS:
        x,y=load_images(arm,'test',device)
        for path in sorted(results):
            r=json.loads(path.read_text())
            if r['arm']!=arm: continue
            net=model().to(device)
            net.load_state_dict(torch.load(path.parent/'weights.pt',map_location=device,weights_only=True))
            logits=predict(net,x)
            np.savez_compressed(path.parent/'test_predictions.npz',logits=logits,labels=y)
            output.append(dict(run=r['run'],arm=arm,budget=r['budget'],seed=r['seed'],
                raw=metrics(logits,y),scaled=metrics(logits,y,r['temperature'])))
        del x
        torch.cuda.empty_cache()
    write_json(OUT/'test_results.json',output)
    print('Saved final test results for all18 frozen runs.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['prepare','train','test'])
    {'prepare':prepare,'train':train,'test':test}[p.parse_args().mode]()
