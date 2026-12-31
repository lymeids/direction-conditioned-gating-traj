"""Reuse the immutable TASK-004 training loop, with scoped paths and model factory."""
import json
import platform
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run_m5_formal as formal
from m5_ablation_models import GateAblation, VARIANTS
from guard_m5_ablation import FORMAL, OUT, sha


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    run = OUT/'runs'
    run.mkdir(exist_ok=True,parents=True)
    frozen = FORMAL/'split_manifest.json'
    protocol = json.loads((FORMAL/'m5_summary.json').read_text())['protocol']
    assert sha(frozen)==protocol['split']
    copy = OUT/frozen.name
    if not copy.exists():
        copy.write_bytes(frozen.read_bytes())
    assert sha(copy)==sha(frozen)
    for k,digest in protocol['sources'].items():
        assert sha(Path(__file__).with_name(k))==digest
    actual = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),python=platform.python_version(),
                  numpy=np.__version__,cuda=torch.version.cuda,batch=formal.BS,epochs=formal.EPOCHS,
                  seeds=list(formal.SEEDS),optimizer='Adam',lr=.001,shuffle='seed*1000+epoch',
                  selector='first minimum dev ADE12')
    assert all(protocol[k]==v for k,v in actual.items()),actual
    protocol.update(task='TASK-005',plan=sha(OUT/'analysis_plan.md'))
    for name in ('m5_ablation_models.py','run_m5_ablation.py'):
        protocol['sources'][name] = sha(Path(__file__).with_name(name))
    print(datetime.now().astimezone(),protocol,flush=True)
    # Validate the complete recomputed membership against the byte-identical copy.
    # All training, scoring, checkpointing and timings are the original functions.
    with patch.multiple(formal,OUT=OUT,RUN=run,build_model=GateAblation):
        data = formal.split()
        assert sha(copy)==sha(frozen)
        for model in VARIANTS:
            for seed in formal.SEEDS:
                formal.train(model,seed,*data,protocol)
    print('FINISHED',datetime.now().astimezone())


if __name__=='__main__':
    main()
