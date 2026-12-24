"""Fine-tune a HF transformer (ChemBERTa-2, MoLFormer-XL, Qwen3-0.6B) on SMILES with a masked multi-label BCE head.
Best epoch by mean valid ROC-AUC; writes per-molecule test probabilities."""
import argparse, os, json, time, numpy as np, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from data import split_for, write_preds, ROOT
MODELS = {"chemberta2": ("DeepChem/ChemBERTa-77M-MLM", 5e-5, 256, {}),
          "molformer": ("ibm/MoLFormer-XL-both-10pct", 3e-5, 202, {"trust_remote_code": True, "deterministic_eval": True, "revision": "7b12d946c181a37f6012b9dc3b002275de070314"}),
          "qwen3": ("Qwen/Qwen3-0.6B", 2e-5, 256, {})}
EPOCHS = {"bace": 20, "bbbp": 20, "clintox": 20, "sider": 20, "tox21": 15, "hiv": 5}

def mean_auc(Y, P):
    a = [roc_auc_score(Y[m, j], P[m, j]) for j in range(Y.shape[1]) for m in [~np.isnan(Y[:, j])] if len(np.unique(Y[m, j])) == 2]
    return float(np.mean(a)) if a else float("nan")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--task"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="ogb"); ap.add_argument("--fold", type=int, default=None); ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    tag = f"seed{a.seed}" + (f"_fold{a.fold}" if a.fold is not None else "")
    out = os.path.join(ROOT, "out", a.protocol, a.model, a.task, tag + ".csv")
    if os.path.exists(out): print("exists", out); return
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    name, lr, maxlen, kw = MODELS[a.model]
    smiles, Y, ycols, tr, va, te = split_for(a.task, a.protocol, a.fold)
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=kw.get("trust_remote_code", False), revision=kw.get("revision"))
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(ycols), **kw).cuda()
    model.config.pad_token_id = tok.pad_token_id
    nparam = sum(p.numel() for p in model.parameters())
    print(f"loaded {name} class={type(model).__name__} params={nparam/1e6:.1f}M task={a.task} T={len(ycols)} n_tr={len(tr)} n_va={len(va)} n_te={len(te)}", flush=True)
    def batches(idx, shuffle):
        idx = rng.permutation(idx) if shuffle else idx
        for i in range(0, len(idx), a.bs):
            b = idx[i:i + a.bs]; enc = tok([smiles[j] for j in b], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
            yield b, {k: v.cuda() for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    def predict(idx):
        model.eval(); P = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b, enc in batches(idx, False): P.append(torch.sigmoid(model(**enc).logits.float()).cpu().numpy())
        model.train(); return np.concatenate(P)
    E = int(os.environ.get("EPOCHS_OVERRIDE", EPOCHS[a.task])); steps = E * ((len(tr) + a.bs - 1) // a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    best = (-1, None, -1); t0 = time.time(); model.train()
    for ep in range(E):
        for b, enc in batches(tr, True):
            y = torch.tensor(Y[b], dtype=torch.float32, device="cuda"); m = ~torch.isnan(y)
            with torch.autocast("cuda", dtype=torch.bfloat16): logit = model(**enc).logits.float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit[m], y[m])
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        v = mean_auc(Y[va], predict(va))
        print(f"ep{ep} loss={loss.item():.4f} valid_auc={v:.4f} t={time.time()-t0:.0f}s", flush=True)
        if not np.isnan(v) and v > best[0]: best = (v, predict(te), ep)
    if best[1] is None: best = (float('nan'), predict(te), E - 1)
    write_preds(out, te, Y[te], best[1], ycols)
    meta = dict(model=a.model, hf_id=name, params=nparam, task=a.task, protocol=a.protocol, fold=a.fold, seed=a.seed,
                best_epoch=best[2], valid_auc=best[0], test_auc=mean_auc(Y[te], best[1]), secs=time.time() - t0)
    json.dump(meta, open(out.replace(".csv", ".json"), "w")); print("DONE", json.dumps(meta), flush=True)

if __name__ == "__main__": main()
