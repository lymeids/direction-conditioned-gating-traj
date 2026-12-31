"""TASK-003 full-split CUDA smoke run. Metrics are diagnostics only."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from had_data import ROOT, DATA, Windows, inputs, offsets
from had_eval import Evaluator, group_masks
from had_models import FAMILY, build_model, count_params


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


@torch.inference_mode()
def evaluate(model, val, batch_size, device):
    model.eval()
    ev = Evaluator(device)
    first = next(val.batches(batch_size, device))
    x = inputs(first)
    for _ in range(3):
        model(*x)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        model(*x)
    end.record()
    end.synchronize()
    timing = dict(mean_ms=start.elapsed_time(end)/10, repetitions=10, warmup=3,
                  windows=len(x[0]), slots=x[0].shape[1], active=int(x[1].sum()))
    errors = []
    for batch in val.batches(batch_size, device):
        args = inputs(batch)
        pred, target = model(*args), offsets(batch)
        groups = group_masks(*args[:3])
        ev.update(pred, target, groups)
        errors.append((pred - target).norm(dim=-1)[args[1]].cpu())
    return ev.result(), timing, torch.cat(errors).numpy()


def run_one(name, train, val, cfg, out):
    device = "cuda"
    seed = cfg.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = build_model(name).to(device)
    n_params = count_params(model)
    epochs = []
    started = time.perf_counter()
    if n_params:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            total, agents, windows, batches = 0., 0, 0, 0
            for batch in train.batches(cfg.batch_size, device, seed + epoch - 1):
                opt.zero_grad(set_to_none=True)
                pred = model(*inputs(batch))
                valid = batch["agent_mask"]
                target = offsets(batch)
                diff = (pred - target)[valid]
                loss = diff.square().mean()
                loss.backward()
                opt.step()
                total += loss.detach().double() * len(diff)
                agents += len(diff)
                windows += len(valid)
                batches += 1
            mse = float(total / agents)
            if not np.isfinite(mse) or windows != len(train) or agents != int(train.tensors["agent_mask"].sum()):
                raise RuntimeError(f"Invalid epoch for {name}")
            step = dict(epoch=epoch, train_mse=mse, windows=windows, agent_windows=agents,
                        batches=batches, seconds=time.perf_counter()-t0)
            epochs.append(step)
            print(name, json.dumps(step), flush=True)
        if not torch.stack([p.isfinite().all() for p in model.parameters()]).all():
            raise FloatingPointError(name)
        torch.save(model.state_dict(), out / f"{name}.pt")
    started_eval = time.perf_counter()
    metrics, timing, errors = evaluate(model, val, cfg.batch_size, device)
    if len(errors) != int(val.tensors["agent_mask"].sum()):
        raise RuntimeError("Validation coverage mismatch")
    np.save(out / f"{name}_errors.npy", errors, allow_pickle=False)
    record = dict(parameters=n_params, hidden_dim=getattr(model, "hidden_dim", None),
                  epochs=epochs, trainable=bool(n_params), device=str(device),
                  inference_batch=timing, metrics=metrics, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  evaluation_seconds=time.perf_counter()-started_eval, elapsed_seconds=time.perf_counter()-started)
    save(out / f"{name}.json", record)
    print(name, "validation complete", n_params, "parameters", timing, flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=ROOT / "data/m4_smoke")
    cfg = parser.parse_args()
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.lr <= 0:
        parser.error("Epochs, batch size and learning rate must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required by TASK-003")
    out = cfg.out
    out.mkdir(exist_ok=True, parents=True)
    if any((out / f"{name}.json").exists() for name in FAMILY) or (out / "smoke_summary.json").exists():
        raise FileExistsError("Select a fresh --out directory to preserve existing smoke runs")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    train, val = Windows("train"), Windows("val")
    if train.scenes & val.scenes or train.tokens & val.tokens:
        raise RuntimeError("Overlapping train/validation split")
    manifest = json.loads((DATA / "dataset_manifest_v2.json").read_text(encoding="utf-8"))
    summary = dict(task="TASK-003", scope="M4 smoke only, single seed, no M5 performance claims",
                   seed=cfg.seed, epochs=cfg.epochs, batch_size=cfg.batch_size, lr=cfg.lr,
                   optimizer="Adam", loss="MSE over valid agents, 12 steps and both coordinates",
                   device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                   python=platform.python_version(), numpy=np.__version__, splits={}, models={},
                   units="ADE/FDE in m, agent-window weighted. Inference time is CUDA forward only.",
                   time_policy="Measured historical dt for features and CV velocity, nominal half-second forecast grid for CV and nominal 0.5 for TASK-002 strata",
                   origin="Recurrent displacement from first observation. Labels and predictions relative to last observation.",
                   protocol="CV evaluated once. Neural models trained from scratch, same per-epoch shuffle, final checkpoint.")
    for split, data in (("train", train), ("val", val)):
        digest = hashlib.sha256(data.path.read_bytes()).hexdigest()
        if digest != manifest["splits"][split]["sha256"]:
            raise ValueError("Input hash mismatch")
        summary["splits"][split] = dict(windows=len(data), scenes=len(data.scenes),
                                        agents=int(data.tensors["agent_mask"].sum()), sha256=digest)
    print(summary, flush=True)
    for name in FAMILY:
        summary["models"][name] = run_one(name, train, val, cfg, out)
    summary["elapsed_seconds"] = time.perf_counter() - t0
    save(out / "smoke_summary.json", summary)
    print("ALL MODELS COMPLETE", summary["elapsed_seconds"], "seconds", flush=True)


if __name__ == "__main__":
    main()
