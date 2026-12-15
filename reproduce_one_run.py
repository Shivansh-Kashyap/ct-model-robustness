"""Guided reproduction of native64 / 10% labels / seed42, without test evaluation."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import run_experiment as experiment
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize_scalar

ROOT=Path(__file__).resolve().parent
REFERENCE=ROOT/'experiments'/'native64_b10_s42'
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')

def initial_hash(net):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()

def inspect():
    experiment.verify_frozen()
    with np.load(ROOT/'experiments'/'splits.npz') as d:
        indices=d['s42_b10'];selection=d['selection'];calibration=d['calibration']
    with np.load(ROOT/'organamnist_64.npz') as d:
        labels=d['train_labels'].reshape(-1)
        example=d['train_images'][int(indices[0])]
    torch.manual_seed(42)
    net=experiment.model()
    expected=json.loads((REFERENCE/'result.json').read_text())
    print('STAGE 1 — Data and splits')
    print(f'Training subset: {len(indices)} images; selection: {len(selection)}; calibration: {len(calibration)}')
    print('Training class counts, IDs0 through10:',np.bincount(labels[indices],minlength=11).tolist())
    print(f'Example source shape={example.shape}, dtype={example.dtype}; normalized range is within[0,1]')
    print('STAGE 2 — Model shapes for a batch of64 images')
    x=torch.zeros(64,1,64,64)
    with torch.no_grad():
        for layer in net:
            x=layer(x)
            print(f'{type(layer).__name__:22s} -> {tuple(x.shape)}')
    print('Trainable parameters:',sum(p.numel() for p in net.parameters()))
    print('Starting weights match original:',initial_hash(net)==expected['initial_weights_sha256'])
    print('STAGE 3 — Original reference, not a result of a new run')
    print(json.dumps({k:expected[k] for k in ['training_n','epochs_run','best_epoch','temperature']},indent=2))
    print('No training or test evaluation was performed. Read Step 3 Walkthrough.md before using the train command.')

def reproduce(args):
    experiment.verify_frozen()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; check the selected Python environment')
    # Each execution gets a fresh directory; frozen experiment files are never overwritten.
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output=ROOT/'reproductions'/('native64_b10_s42_'+args.device+'_'+stamp)
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    device=torch.device(args.device)
    x,y=experiment.load_images('native64','train',device)
    vx,vy=experiment.load_images('native64','val',device)
    with np.load(ROOT/'experiments'/'splits.npz') as d:
        indices=d['s42_b10'];selection=d['selection'];calibration=d['calibration']
    target=torch.tensor(y,device=device,dtype=torch.long)
    torch.manual_seed(42)
    net=experiment.model().to(device)
    start_hash=initial_hash(net)
    reference=json.loads((REFERENCE/'result.json').read_text())
    assert start_hash==reference['initial_weights_sha256']
    optimizer=torch.optim.Adam(net.parameters(),lr=args.learning_rate)
    generator=torch.Generator().manual_seed(10042)
    best=float('inf');stale=0;history=[]
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start=time.perf_counter()
    print('New reproduction folder:',output,flush=True)
    max_epochs = args.max_epochs
    patience = args.patience
    print(f'Device: {device}. Training uses {len(indices):,} images, batch size {args.batch_size}, up to {max_epochs} epochs. Early stopping patience: {patience} epochs.', flush=True)
    for epoch in range(max_epochs):
        epoch_start = time.perf_counter()
        net.train()
        order=indices[torch.randperm(len(indices),generator=generator).numpy()]
        total=0.
        for offset in range(0,len(order),args.batch_size):
            batch=order[offset:offset+args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x[batch]),target[batch])
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        # Checkpoint selection uses only the saved selection image indices.
        logits=experiment.predict(net,vx[selection])
        score=experiment.nll(logits,vy[selection])
        epoch_seconds = time.perf_counter() - epoch_start
        history.append(dict(epoch=epoch+1,training_loss=total/len(indices),selection_nll=score,seconds=epoch_seconds))
        print(f'Epoch{epoch+1:2d}: training loss={total/len(indices):.6f}; selection loss={score:.6f}; seconds={epoch_seconds:.3f}',flush=True)
        if score<best:
            best=score;best_state=copy.deepcopy(net.state_dict());best_epoch=epoch+1;stale=0
        else: stale+=1
        if stale >= patience:
            print(f'Early stopping at epoch {epoch + 1}. Lowest selection loss was at epoch {best_epoch}.', flush=True)
            break
    if device.type == 'cuda':
        torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    net.load_state_dict(best_state)
    logits=experiment.predict(net,vx)
    # Temperature is fitted after selecting weights, on different validation image indices.
    fit=minimize_scalar(lambda log_t:experiment.nll(logits[calibration],vy[calibration],np.exp(log_t)),
        bounds=(-4,4),method='bounded')
    assert fit.success
    temperature=float(np.exp(fit.x))
    result=dict(reference_run='native64_b10_s42',purpose='Learning reproduction; excluded from original18-run results',
        training_n=len(indices),seed=42,device=device.type,
        gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,torch_version=torch.__version__,
        settings=dict(max_epochs=max_epochs,patience=patience,batch_size=args.batch_size,
            learning_rate=args.learning_rate,cpu_threads=args.threads,dtype='float32',
            cpu_mkldnn_enabled=torch.backends.mkldnn.enabled),
        reproduction_script_sha256=experiment.digest(Path(__file__)),
        splits_sha256=experiment.digest(ROOT/'experiments'/'splits.npz'),
        initial_weights_sha256=start_hash,epochs_run=len(history),best_epoch=best_epoch,seconds=seconds,
        temperature=temperature,history=history,
        selection_raw=experiment.metrics(logits[selection],vy[selection]),
        calibration_raw=experiment.metrics(logits[calibration],vy[calibration]),
        calibration_scaled=experiment.metrics(logits[calibration],vy[calibration],temperature))
    with np.load(REFERENCE/'validation_predictions.npz') as original:
        assert np.array_equal(vy,original['labels'])
        comparison=dict(initial_weights_match=True,best_epoch_original=reference['best_epoch'],best_epoch_new=best_epoch,
            selection_macro_recall_original=reference['selection_raw']['macro_recall'],
            selection_macro_recall_new=result['selection_raw']['macro_recall'],
            temperature_original=reference['temperature'],temperature_new=temperature,
            validation_logits_max_absolute_difference=float(np.max(np.abs(logits-original['logits']))),
            validation_argmax_agreement=float(np.mean(logits.argmax(1)==original['logits'].argmax(1))),
            note='Exact bitwise agreement is not guaranteed because GPU pooling backward can be nondeterministic. Numerical differences are reported, not automatically accepted as scientific equivalence.')
    torch.save({k:v.cpu() for k,v in best_state.items()},output/'weights.pt')
    np.savez_compressed(output/'validation_predictions.npz',logits=logits,labels=vy)
    experiment.write_json(output/'result.json',result)
    experiment.write_json(output/'comparison.json',comparison)
    print(json.dumps(comparison,indent=2),flush=True)
    print('Saved reproduction. This command cannot establish who operated it or whether they understand it; complete the walkthrough notes yourself.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['inspect','train'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--max-epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--threads', type=int, default=6)
    args=parser.parse_args()
    if min(args.max_epochs,args.patience,args.batch_size,args.threads)<=0 or not np.isfinite(args.learning_rate) or args.learning_rate<=0:
        parser.error('Epochs, patience, batch size, threads and learning rate must be positive.')
    if args.mode=='inspect':
        inspect()
    else:
        reproduce(args)
