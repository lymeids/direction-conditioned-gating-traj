"""TASK-005. Same encoder, recurrence and decoder as the synchronous M4 controls."""
import torch
from torch import nn
from had_data import features
from had_models import Interaction, EMB

VARIANTS = ('OutputGate_Sym','Decoupled_DualGate','BothGates')


class GateAblation(nn.Module):
    def __init__(self,name):
        super().__init__()
        if name not in VARIANTS:
            raise ValueError(name)
        self.name = name
        self.hidden_dim = h = 63 if name=='BothGates' else 64
        self.social = Interaction('HAD_LSTM_Sym' if name=='OutputGate_Sym' else 'HAD_LSTM',h)
        self.x_gate = nn.Linear(4,4*h)
        self.h_gate = nn.Linear(h,4*h)
        if name=='Decoupled_DualGate':
            self.mod_forget = nn.Linear(EMB,h,bias=False)
            self.mod_output = nn.Linear(EMB,h,bias=False)
        else:
            self.mod = nn.Linear(2*EMB,2*h if name=='BothGates' else h,bias=False)
        self.decoder = nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,24))

    def route(self,m,z):
        if self.name=='Decoupled_DualGate':
            return self.mod_forget(m),self.mod_output(z)
        projected = self.mod(torch.cat((m,z),-1))
        if self.name=='BothGates':
            return projected.chunk(2,-1)
        return None,projected

    def forward(self,history,mask,types,hist_dt,trace=False):
        x,p,cls = features(history,mask,types,hist_dt)
        b,n,t,_ = x.shape
        active = mask[...,None]
        h = x.new_zeros((b,n,self.hidden_dim))
        c = torch.zeros_like(h)
        motion,sync,ordered = self.social.encode(x,cls)
        states,forget = [],[]
        for step in range(t):
            base = x[:,:,step,:4]
            z = self.social(p[:,:,step],base[...,2:4],mask,sync[:,:,step],ordered,[])
            i,f,g,o = (self.x_gate(base)+self.h_gate(h)).chunk(4,-1)
            df,do = self.route(motion[:,:,step],z)
            if df is not None:
                f = f+df
            f = f.sigmoid()*active
            c = (f*c+i.sigmoid()*g.tanh())*active
            h = (o+do).sigmoid()*c.tanh()
            if trace:
                states.append(h)
                forget.append(f)
        pred = (self.decoder(h)*active).view(b,n,12,2)
        if trace:
            return pred,dict(hidden=torch.stack(states,2),forget=torch.stack(forget,2))
        return pred
