"""TASK-002 continuous-grid v2 baseline probe. Fixed TASK-001 architecture and settings."""
import csv, time, json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from preexp_common import load_multiagent_npz,save_json
from p3_lstm_forget_gate_probe import ProbeLSTM,prepare_agent_tensors,evaluate_groups
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'data/preexp_trainval_v2'

def load_multiagent_npz(path):
    with np.load(path,allow_pickle=False) as raw:
        return {k:raw[k] for k in ['history','future','agent_mask','agent_type','scene_tokens']}

# Reuse the exact baseline feature routine with selective loading in this process only.
import p3_lstm_forget_gate_probe as baseline
baseline.load_multiagent_npz=load_multiagent_npz

def dynamic_close(path):
    d=load_multiagent_npz(path); h=d['history']; mask=d['agent_mask']>.5; typ=d['agent_type']; flags=np.zeros_like(mask)
    sp=np.linalg.norm(np.diff(h,axis=2),axis=-1)/.5
    moving=(np.sum(sp>=.3,axis=-1)>=2)|(np.linalg.norm(h[:,:,-1]-h[:,:,0],axis=-1)>=1.)
    for s in range(len(h)):
        v=np.where(mask[s]&(typ[s]==1)&moving[s])[0];p=np.where(mask[s]&(typ[s]==2)&moving[s])[0]
        if not len(v) or not len(p):continue
        dist=np.linalg.norm(h[s,v][:,None]-h[s,p][None,:],axis=-1).min(axis=-1)
        flags[s,v]=np.any(dist<=10,axis=1);flags[s,p]=np.any(dist<=10,axis=0)
    return flags[mask],np.repeat(d['scene_tokens'],mask.sum(axis=1))

def main():
    OUT.mkdir(parents=True,exist_ok=True); start=time.perf_counter();torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert device.type=='cuda', 'TASK-002 requires CUDA for matched training'
    torch.backends.cudnn.benchmark=False
    trpath=ROOT/'data/trainval_v2/nuscenes_trainval_train_v2.npz'; vapath=ROOT/'data/trainval_v2/nuscenes_trainval_val_v2.npz'
    tr=prepare_agent_tensors(trpath);va=prepare_agent_tensors(vapath); dyn,sc=dynamic_close(vapath)
    loader=DataLoader(TensorDataset(torch.from_numpy(tr['feat']),torch.from_numpy(tr['target'])),batch_size=1024,shuffle=True)
    model=ProbeLSTM().to(device);opt=torch.optim.Adam(model.parameters(),lr=.001);loss_fn=torch.nn.MSELoss();hist=[];train_start=time.perf_counter()
    for ep in range(1,31):
        model.train(); total=0.
        for bx,by in loader:
            bx=bx.to(device);by=by.to(device);opt.zero_grad();pred,_=model(bx);loss=loss_fn(pred,by);loss.backward();opt.step();total+=loss.item()*len(bx)
        row=dict(epoch=ep,train_mse=total/len(tr['feat']));hist.append(row);print(json.dumps(row),flush=True)
    if device.type=='cuda':torch.cuda.synchronize()
    train_time=time.perf_counter()-train_start
    torch.save(dict(state_dict=model.state_dict(),seed=42,epochs=30,batch_size=1024,hidden_dim=64,input_dim=4,pred_len=12),OUT/'p3_probe_checkpoint.pt')
    preds=[];gates=[];model.eval()
    with torch.no_grad():
        for i in range(0,len(va['feat']),2048):
            pred,fg=model(torch.from_numpy(va['feat'][i:i+2048]).to(device));preds.append(pred.cpu().numpy());gates.append(fg.cpu().numpy())
    pred=np.concatenate(preds);fg=np.concatenate(gates)
    metrics=evaluate_groups(pred,va['target'],fg,va['agent_type'],va['close_vp'],va['abrupt'])
    metrics['Dynamic_Close_VP']=evaluate_groups(pred[dyn],va['target'][dyn],fg[dyn],va['agent_type'][dyn],va['close_vp'][dyn],va['abrupt'][dyn])['All']
    groups={'All':np.ones(len(dyn),bool),'Vehicle':va['agent_type']==1,'Pedestrian':va['agent_type']==2,'Smooth':~va['abrupt'],'Abrupt_SpeedJump>1.0':va['abrupt'],'Close_VP_<=10m':va['close_vp'],'Non_Close_VP':~va['close_vp'],'Dynamic_Close_VP':dyn}
    err=np.linalg.norm(pred-va['target'],axis=-1)
    np.savez_compressed(OUT/'p3_agent_metrics.npz',ade=err.mean(axis=-1),fde=err[:,-1],forget_gate_mean=fg.mean(axis=(1,2)),forget_gate_last_step=fg[:,-1].mean(axis=-1),scene_tokens=sc,agent_type=va['agent_type'],abrupt=va['abrupt'],close_vp=va['close_vp'],dynamic_close_vp=dyn)
    for key,sel in groups.items():metrics[key]['n_scenes']=int(len(np.unique(sc[sel])))
    result=dict(experiment='P3_trainval_v2_standard_lstm_forget_gate_probe',device=str(device),device_name=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',python=sys.version,torch_version=torch.__version__,numpy_version=np.__version__,seed=42,epochs=30,batch_size=1024,mini_batch_size=16,learning_rate=.001,hidden_dim=64,train_agents=len(tr['feat']),val_agents=len(va['feat']),train_seconds=train_time,total_seconds=time.perf_counter()-start,training_history=hist,val_metrics=metrics,checkpoint=str(OUT/'p3_probe_checkpoint.pt'),limitations=['Single seed, 30 fixed epochs, no early stopping or val-based selection. Batch increased from16 to1024; mini metrics are not a strictly matched training comparison.','Agent-window weighted metrics; overlapping samples not independent.','Complete-future eligibility creates survivorship selection; subgroup definitions use only history.','Forget-gate means do not prove gate causality or efficacy of a proposed HAD-LSTM modification.','Smooth means no historical speed jump>1m/s, not necessarily smooth heading. Non_Close_VP includes stationary and two-wheeler agents.'])
    save_json(result,OUT/'p3_lstm_probe.json')
    with (OUT/'p3_stratified_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['group']+list(metrics['All']));w.writeheader();w.writerows([dict(group=k,**v) for k,v in metrics.items()])
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()



