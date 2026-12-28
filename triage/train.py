"""Fine-tune the classifier, saving the latest and best weights after every epoch.

    python -m triage.train --smoke     # time a few steps and report memory
    python -m triage.train             # full run
"""

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from .data import load_split
from .metrics import accuracy, macro_f1
from .model import GPT, GPTConfig, TicketClassifier, pretrained_gpt2
from .paths import ARTIFACTS, GPT2_DIR, RESULTS
from .tokenizer import MAX_TOKENS, encode, load_tokenizer, pad

CLASSES = 77


def parameter_groups(model, lr, decay, layer_decay):
    """Lower layers hold general language knowledge, so they get smaller updates."""
    groups = {}
    layers = model.gpt.cfg.layers
    for name, p in model.named_parameters():
        if name.startswith("head."):
            depth = layers + 1
        elif name.startswith("gpt.blocks."):
            depth = int(name.split(".")[2]) + 1
        elif name.startswith("gpt.norm"):
            depth = layers + 1
        else:
            depth = 0
        scale = layer_decay ** (layers + 1 - depth)
        wd = decay if p.ndim > 1 and depth > 0 else 0.0
        key = (scale, wd, name.startswith("head."))
        # The head starts from random values, so it learns faster than the body.
        group_lr = lr * scale * (10 if key[2] else 1)
        groups.setdefault(key, {"params": [], "lr": group_lr, "weight_decay": wd})["params"].append(p)
    return list(groups.values())


def batches(order, lengths, size, rng):
    """Shuffle, then group similar lengths inside large chunks to waste less padding."""
    chunk = size * 20
    out = []
    for start in range(0, len(order), chunk):
        part = order[start : start + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        out += [part[i : i + size] for i in range(0, len(part), size)]
    rng.shuffle(out)
    return out


@torch.inference_mode()
def predict_logits(model, sequences, device, size=64):
    model.eval()
    order = np.argsort([len(s) for s in sequences], kind="stable")
    out = np.zeros((len(sequences), CLASSES), dtype=np.float32)
    for start in range(0, len(order), size):
        part = order[start : start + size]
        ids, last = pad([sequences[i] for i in part])
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            logits = model(torch.from_numpy(ids).to(device), torch.from_numpy(last).to(device))
        out[part] = logits.float().cpu().numpy()
    return out


def save_weights(model, path):
    """Save in half precision (250 MB, not 500), via a rename so a crash cannot corrupt it."""
    temp = path.with_suffix(".tmp")
    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, temp)
    temp.replace(path)


def load_classifier(name, which="best"):
    """Rebuild the fine-tuned model from a checkpoint, in full precision."""
    model = TicketClassifier(GPT(GPTConfig(context_length=MAX_TOKENS)), CLASSES)
    state = torch.load(ARTIFACTS / "runs" / name / f"{which}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="first")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--layer-decay", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--smoothing", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    tok = load_tokenizer()
    x, y = load_split("train")
    x_tune, y_tune = load_split("tune")
    x, x_tune = encode(tok, x), encode(tok, x_tune)
    lengths = np.array([len(s) for s in x])
    print(f"{len(x)} training messages, longest {lengths.max()} tokens, device {device}", flush=True)

    gpt = pretrained_gpt2(GPT2_DIR / "model.safetensors", MAX_TOKENS, args.dropout)
    model = TicketClassifier(gpt, CLASSES).to(device)
    opt = torch.optim.AdamW(parameter_groups(model, args.lr, args.weight_decay, args.layer_decay))
    steps_per_epoch = math.ceil(len(x) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = total // 10

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.smoothing)

    folder = ARTIFACTS / "runs" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0

    for epoch in range(args.epochs):
        rng = np.random.default_rng(args.seed + epoch)
        model.train()
        began, running, seen = time.perf_counter(), 0.0, 0
        plan = batches(rng.permutation(len(x)), lengths, args.batch, rng)
        for step, part in enumerate(plan[:40] if args.smoke else plan):
            ids, last = pad([x[i] for i in part])
            with torch.autocast(device, torch.float16, enabled=device == "cuda"):
                logits = model(torch.from_numpy(ids).to(device), torch.from_numpy(last).to(device))
                loss = loss_fn(logits, torch.from_numpy(y[part]).to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if scaler.get_scale() >= before:  # a skipped step must not advance the schedule
                sched.step()
            running += loss.item() * len(part)
            seen += len(part)
            if step % 100 == 0:
                print(f"epoch {epoch + 1} step {step}/{len(plan)} loss {running / seen:.3f}", flush=True)
        seconds = time.perf_counter() - began
        if args.smoke:
            per_step = seconds / 40
            peak = torch.cuda.max_memory_reserved() / 2**30 if device == "cuda" else 0
            print(f"smoke: {per_step:.3f} s/step, about {per_step * total / 60:.1f} min for "
                  f"{args.epochs} epochs, peak GPU {peak:.2f} GB", flush=True)
            return
        pred = predict_logits(model, x_tune, device).argmax(1)
        row = {"epoch": epoch + 1, "loss": running / seen, "tune_accuracy": accuracy(y_tune, pred),
               "tune_macro_f1": macro_f1(y_tune, pred, CLASSES), "seconds": round(seconds, 1)}
        history.append(row)
        print(json.dumps(row), flush=True)
        save_weights(model, folder / "latest.pt")
        if row["tune_accuracy"] > best:
            best = row["tune_accuracy"]
            save_weights(model, folder / "best.pt")
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"training_{args.name}.json").write_text(
            json.dumps({"args": vars(args), "best_tune_accuracy": best, "history": history}, indent=2))
    print(f"done, best tune accuracy {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
