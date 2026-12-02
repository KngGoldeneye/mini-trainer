"""
Train Mini-GPT on <data_dir>/train.txt, evaluate on <data_dir>/val.txt.
Defaults are the v3 model (8 layers, 8 heads, d_model 384, 4,096 BPE merges, ~15.8M params).

  python train.py                                # local: data/ -> checkpoints/
  python train.py --iters 3000 --lr 8e-4
  python train.py --reuse_tokenizer --resume     # continue after an interruption
  python train.py --out_dir /content/drive/MyDrive/tiny_model   # e.g. Google Colab

Paths and device come from runtime.py: --data_dir / MINI_GPT_DATA_DIR,
--out_dir / MINI_GPT_OUT_DIR, --device / MINI_GPT_DEVICE (auto = cuda > tpu > mps > cpu).
Mixed precision: float16 + gradient scaling on CUDA; bfloat16 on TPU, through
PyTorch/XLA ("xla" device) or the native PyTorch "tpu" device.

Everything is written to the output directory as training goes, so a
disconnect loses at most --save_every steps:
  model.pt        best weights by validation loss (what generate.py / export_web.py use)
  last.pt         latest weights + optimizer state, every --save_every steps (for --resume)
  final.pt        weights at the last step, written when training ends
  tokenizer.json  the BPE tokenizer
  losses.csv      train/val loss and validation perplexity
Files are saved atomically (temp file + rename), so a cut-off write can't corrupt them.
"""
import argparse, contextlib, math, os, sys, time
import torch
import runtime
from bpe import BPETokenizer
from model import GPT, GPTConfig, checkpoint_dict

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=None, help="folder with train.txt and val.txt (default: data)")
p.add_argument("--out_dir", default=None, help="folder for checkpoints, tokenizer, logs (default: checkpoints)")
p.add_argument("--device", default=None, help="auto (default), cuda, tpu, mps or cpu")
p.add_argument("--amp", choices=["auto", "bf16", "fp16", "on", "off"], default="auto",
               help="mixed precision: auto picks bf16 on Ampere+/TPU and fp16 on older CUDA; bf16/fp16 force dtype")
p.add_argument("--iters", type=int, default=1600)
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--grad_accum", type=int, default=1, help="micro-batches accumulated per optimizer step")
p.add_argument("--block_size", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--min_lr", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=150)
p.add_argument("--weight_decay", type=float, default=0.1)
p.add_argument("--grad_clip", type=float, default=1.0)
p.add_argument("--dropout", type=float, default=0.15)
p.add_argument("--short_block", type=int, default=256,
               help="train at this shorter context first (faster on CPU), then switch to --block_size")
p.add_argument("--short_frac", type=float, default=0.7,
               help="fraction of steps at --short_block; 0 trains at full context throughout")
p.add_argument("--n_layer", type=int, default=8)
p.add_argument("--n_head", type=int, default=8)
p.add_argument("--n_embd", type=int, default=384)
p.add_argument("--mlp_hidden", type=int, default=1024)
p.add_argument("--merges", type=int, default=4096)
p.add_argument("--compile", action="store_true", help="torch.compile the model (faster on GPU; ignored on TPU)")
p.add_argument("--eval_every", type=int, default=100)
p.add_argument("--save_every", type=int, default=None, help="steps between last.pt saves (default: eval_every)")
p.add_argument("--eval_windows", type=int, default=128, help="fixed validation windows per eval")
p.add_argument("--patience", type=int, default=5, help="evals without improvement before stopping")
p.add_argument("--reuse_tokenizer", action="store_true", help="load tokenizer.json from the output directory")
p.add_argument("--resume", action="store_true",
               help="continue from last.pt (or model.pt) in the output directory on the same schedule")
p.add_argument("--rewarm", type=int, default=50, help="LR re-warmup steps when resuming without optimizer state")
args = p.parse_args()
args.grad_accum = max(1, args.grad_accum)
save_every = args.save_every or args.eval_every

# ---------- environment ----------
DATA, OUT = runtime.data_dir(args.data_dir), runtime.out_dir(args.out_dir)
dev = runtime.device(args.device)
torch.manual_seed(1337)
if dev.type == "cpu":
    torch.set_num_threads(os.cpu_count())
if dev.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True     # faster matmuls on Ampere+ (no effect on T4)
on_xla, on_tpu = runtime.is_xla(dev), runtime.is_tpu(dev)
if args.amp == "off":
    use_amp, amp_dtype = False, torch.float32
elif args.amp in ("bf16", "fp16"):
    if dev.type in ("cpu", "mps"):
        print(f"note: --amp {args.amp} isn't used on {dev.type}; training in float32")
        use_amp, amp_dtype = False, torch.float32
    else:
        use_amp = True
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
else:
    use_amp = args.amp == "on" or (dev.type == "cuda" or on_tpu)
    if on_tpu:
        amp_dtype = torch.bfloat16
    elif dev.type == "cuda":
        bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    else:
        amp_dtype = torch.float16
if use_amp and runtime.is_native_tpu(dev) and not runtime.autocast_works("tpu", amp_dtype):
    print("note: torch.autocast('tpu', bfloat16) isn't supported by this backend; training in float32")
    use_amp = False
if not use_amp:
    amp_ctx = contextlib.nullcontext
else:                                            # device_type is "cuda", "xla" or "tpu"
    amp_ctx = lambda: torch.autocast(device_type=dev.type, dtype=amp_dtype)
# float16 needs loss scaling to keep small gradients from underflowing; bfloat16 doesn't
scaler = torch.amp.GradScaler(dev.type, enabled=True) if use_amp and amp_dtype == torch.float16 else None
xm = runtime.xla() if on_xla else None
path = lambda name: os.path.join(OUT, name)
precision = f" + {'bfloat16' if amp_dtype == torch.bfloat16 else 'float16'} mixed precision" if use_amp else ""
print(f"device: {runtime.describe(dev)}{precision}")
print(f"data: {DATA}\noutput: {OUT}")

# ---------- tokenizer + data ----------
with open(os.path.join(DATA, "train.txt"), encoding="utf-8") as f:
    train_text = f.read()
with open(os.path.join(DATA, "val.txt"), encoding="utf-8") as f:
    val_text = f.read()
if (args.reuse_tokenizer or args.resume) and os.path.exists(path("tokenizer.json")):
    tok = BPETokenizer.load(path("tokenizer.json"))
else:
    t0 = time.time()
    tok = BPETokenizer.train(train_text, args.merges, verbose=False)   # train split only
    tok.save(path("tokenizer.json"))
    print(f"tokenizer: {args.merges} merges in {time.time() - t0:.0f}s")
train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)
print(f"vocab {len(tok)} | train {len(train_ids):,} tokens ({len(train_text) / max(1, len(train_ids)):.2f} chars/token)"
      f" | val {len(val_ids):,} tokens")

B, T = args.batch_size, args.block_size
if len(train_ids) <= T + 1:
    raise SystemExit(f"train.txt too short ({len(train_ids)} tokens) for block_size={T}. "
                     f"Build a larger dataset or reduce --block_size.")
if len(val_ids) <= T + 1:
    raise SystemExit(f"val.txt too short ({len(val_ids)} tokens) for block_size={T}. "
                     f"Build a larger dataset or reduce --block_size.")
# fixed, evenly spaced validation windows: the same text is scored at every eval
max_start = len(val_ids) - T - 1
n_win = max(1, min(args.eval_windows, max_start))
val_starts = torch.linspace(0, max(0, max_start - 1), n_win).long().tolist()


def get_batch(t=T):
    # same number of tokens per step whatever the context length
    b = B * T // t
    ix = torch.randint(len(train_ids) - t - 1, (b,))
    x = torch.stack([train_ids[i:i + t] for i in ix])
    y = torch.stack([train_ids[i + 1:i + t + 1] for i in ix])
    if dev.type == "cuda":
        return x.pin_memory().to(dev, non_blocking=True), y.pin_memory().to(dev, non_blocking=True)
    return x.to(dev), y.to(dev)


short_until = int(args.iters * args.short_frac) if args.short_block < T else 0


@torch.no_grad()
def evaluate(model):
    model.eval()
    tot = 0.0
    with amp_ctx():
        for k in range(0, len(val_starts), B):
            s = val_starts[k:k + B]
            x = torch.stack([val_ids[i:i + T] for i in s]).to(dev)
            y = torch.stack([val_ids[i + 1:i + T + 1] for i in s]).to(dev)
            tot += model(x, y)[1].item() * len(s)
        tr = sum(model(*get_batch())[1].item() for _ in range(8)) / 8
    model.train()
    runtime.synchronize(dev)                     # finish queued work so the logged time is accurate
    return tr, tot / len(val_starts)


# ---------- model ----------
cfg = GPTConfig(vocab_size=len(tok), block_size=T, n_layer=args.n_layer, n_head=args.n_head,
                n_embd=args.n_embd, mlp_hidden=args.mlp_hidden, dropout=args.dropout)
raw_model = GPT(cfg).to(dev)          # checkpoints always come from the uncompiled module
opt = raw_model.configure_optimizer(args.lr, args.weight_decay)
model = raw_model
start_it, best, bad, rewarm_until, from_last = 0, float("inf"), 0, 0, False
if args.resume:
    if os.path.exists(path("last.pt")):                      # exact resume
        # load on CPU first: works whatever device saved it (CUDA, TPU, CPU), then
        # load_state_dict copies the weights and optimizer state onto this device
        ck = torch.load(path("last.pt"), map_location="cpu")
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler") and scaler is not None:
            scaler.load_state_dict(ck["scaler"])      # a CUDA run's loss scale; unused on TPU
        start_it, best, bad = ck["step"] + 1, ck["best_val_loss"], ck.get("bad_evals", 0)
        from_last = True        # last.pt is written right after the eval at start_it, so skip repeating it
        note = "from last.pt with optimizer state"
    elif os.path.exists(path("model.pt")):                   # resume from the best weights only
        ck = torch.load(path("model.pt"), map_location="cpu")
        raw_model.load_state_dict(ck["model"])
        start_it, best = ck["step"] + 1, ck["val_loss"]
        if os.path.exists(path("optim.pt")):
            opt.load_state_dict(torch.load(path("optim.pt"), map_location="cpu"))
            note = "from model.pt with optimizer state"
        else:
            rewarm_until = start_it + args.rewarm
            note = f"from model.pt without optimizer state (re-warming LR over {args.rewarm} steps)"
    else:
        raise SystemExit(f"--resume: no last.pt or model.pt in {OUT}")
    print(f"resuming at step {start_it} {note}; best val loss so far {best:.3f}")
if args.compile and on_tpu:
    print("note: --compile ignored on TPU")
elif args.compile:
    model = torch.compile(raw_model)
print(f"model: {raw_model.num_params() / 1e6:.2f}M parameters | {args.n_layer} layers, {args.n_head} heads, "
      f"d_model {args.n_embd}, SwiGLU {args.mlp_hidden}, context {T}, RoPE + RMSNorm")
print(f"one epoch = {max(1, len(train_ids) // (B * args.grad_accum * T))} steps; validating on {n_win * T:,} tokens at context {T}")
if short_until:
    print(f"context schedule: {args.short_block} tokens for steps 0-{short_until - 1}, then {T}")


def lr_at(it):
    if it < rewarm_until:                        # fresh Adam moments after a resume: ease back in
        return lr_at_schedule(it) * (it - start_it + 1) / args.rewarm
    return lr_at_schedule(it)


def lr_at_schedule(it):
    if it < args.warmup:
        return args.lr * (it + 1) / args.warmup
    prog = min(1.0, (it - args.warmup) / max(1, args.iters - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))


def save_last(it):
    runtime.atomic_save({**checkpoint_dict(raw_model, it, best), "optimizer": opt.state_dict(),
                         "scaler": scaler.state_dict() if scaler is not None else None,
                         "best_val_loss": best, "bad_evals": bad, "args": vars(args)}, path("last.pt"))


# ---------- train ----------
header = "step,train_loss,val_loss,val_ppl,lr\n"
kept = []
if args.resume and os.path.exists(path("losses.csv")):
    keep_upto = start_it if from_last else start_it - 1
    with open(path("losses.csv"), encoding="utf-8") as f:
        kept = [l for l in f.read().splitlines()[1:] if l and int(l.split(",")[0]) <= keep_upto]
log = open(path("losses.csv"), "w", encoding="utf-8")
log.write(header + "".join(l + "\n" for l in kept)); log.flush()

t0, it, stopped_early = time.time(), start_it, False
for it in range(start_it, args.iters + 1):
    lr = lr_at(it)
    for g in opt.param_groups:
        g["lr"] = lr
    already_done = from_last and it == start_it and any(l.startswith(f"{it},") for l in kept)
    if (it % args.eval_every == 0 or it == args.iters) and not already_done:
        tr, va = evaluate(model)
        log.write(f"{it},{tr:.4f},{va:.4f},{math.exp(va):.2f},{lr:.6f}\n"); log.flush()
        mark = ""
        if va < best:
            best, bad, mark = va, 0, "  * best saved"
            runtime.atomic_save(checkpoint_dict(raw_model, it, va), path("model.pt"))
        else:
            bad += 1
        print(f"step {it:5d} | train {tr:.3f} | val {va:.3f} | val ppl {math.exp(va):7.2f} "
              f"| lr {lr:.2e} | {time.time() - t0:5.0f}s{mark}", flush=True)
        if bad >= args.patience:
            print(f"early stop: val loss has not improved for {bad} evals")
            stopped_early = True
            break
    if it == args.iters:
        break                                    # final eval done; no extra step
    if it % save_every == 0 and it > start_it:
        save_last(it - 1)                        # weights after step it-1 = state before step it
    if it == short_until and short_until and it > start_it:
        print(f"step {it:5d} | switching to the full {T}-token context", flush=True)
    ctx_len = args.short_block if it < short_until else T
    opt.zero_grad(set_to_none=True)
    for _ in range(args.grad_accum):
        x, y = get_batch(ctx_len)
        with amp_ctx():
            _, loss = model(x, y)
        scaled_loss = loss / args.grad_accum
        if scaler is not None:                   # CUDA float16
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        if on_xla and args.grad_accum > 1:
            runtime.sync(dev)
    if scaler is not None:                       # CUDA float16
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
    else:                                        # TPU bfloat16 (XLA or native), CUDA bf16, MPS / CPU float32
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        if on_xla:
            xm.optimizer_step(opt)               # all-reduces gradients across cores, then steps
        else:
            opt.step()                           # CUDA-less eager devices, incl. native "tpu"
    runtime.sync(dev)                            # XLA: run this step's graph now; no-op elsewhere
    if os.path.exists(path(".stop")):
        try:
            os.remove(path(".stop"))
        except OSError:
            pass
        save_last(it)
        runtime.atomic_save(checkpoint_dict(raw_model, it, best), path("final.pt"))
        log.close()
        print(f"paused at step {it}. best val loss {best:.3f} "
              f"(perplexity {math.exp(best):.2f}) in {path('model.pt')}; resume checkpoint in {path('last.pt')}",
              flush=True)
        sys.exit(0)

save_last(it - 1)                                # every step before `it` has been applied
runtime.atomic_save(checkpoint_dict(raw_model, it, best), path("final.pt"))
log.close()
print(f"{'stopped early' if stopped_early else 'finished'} at step {it}. best val loss {best:.3f} "
      f"(perplexity {math.exp(best):.2f}) in {path('model.pt')}; final weights in {path('final.pt')}")
