"""Deep-model matrix: 4 genuinely different GNN architectures x 6 tasks x seeds, on the
pinned OGB deterministic scaffold split. Writes per-molecule test predictions with a hash.
Portable: runs on any CUDA device. Task 0 for
r/seed comparability with the shallow heads in measure_r_seed.py.
"""
import os, sys, json, time, hashlib, argparse, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool, GIN, GCN, GAT
from torch_geometric.nn.models import AttentiveFP
from ogb.utils import smiles2graph
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from sklearn.metrics import roc_auc_score
from ogb_data import load_ogb

OUT = os.path.join(os.path.dirname(__file__), '..')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
GRAPH_CACHE = os.path.join(OUT, '..', 'data', 'graph_cache')
os.makedirs(GRAPH_CACHE, exist_ok=True)


def build_graphs(name):
    cache = os.path.join(GRAPH_CACHE, f'{name}.pt')
    smiles, Y, tasks, split = load_ogb(name)
    if os.path.exists(cache):
        data_list = torch.load(cache, weights_only=False)
        return data_list, Y, split
    data_list = []
    for smi in smiles:
        g = smiles2graph(smi)
        d = Data(x=torch.tensor(g['node_feat'], dtype=torch.long),
                 edge_index=torch.tensor(g['edge_index'], dtype=torch.long),
                 edge_attr=torch.tensor(g['edge_feat'], dtype=torch.long))
        data_list.append(d)
    torch.save(data_list, cache)
    return data_list, Y, split


class Net(nn.Module):
    def __init__(self, arch, emb=128, layers=4, heads=4):
        super().__init__()
        self.arch = arch
        self.atom = AtomEncoder(emb)
        if arch == 'gin':
            self.gnn = GIN(emb, emb, layers, dropout=0.3)
        elif arch == 'gcn':
            self.gnn = GCN(emb, emb, layers, dropout=0.3)
        elif arch == 'gat':
            self.gnn = GAT(emb, emb, layers, dropout=0.3, heads=heads)
        elif arch == 'attentivefp':
            self.bond = BondEncoder(emb)
            self.gnn = AttentiveFP(emb, emb, 1, edge_dim=emb, num_layers=layers, num_timesteps=2, dropout=0.3)
        if arch != 'attentivefp':
            self.head = nn.Linear(emb, 1)

    def forward(self, data):
        x = self.atom(data.x)
        if self.arch == 'attentivefp':
            e = self.bond(data.edge_attr)
            return self.gnn(x, data.edge_index, e, data.batch).view(-1)
        h = self.gnn(x, data.edge_index)
        return self.head(global_mean_pool(h, data.batch)).view(-1)


def run(name, arch, seed, task=0, epochs=60, bs=128):
    torch.manual_seed(seed); np.random.seed(seed)
    data_list, Y, (tr, va, te) = build_graphs(name)
    y = Y[:, task].astype(np.float32)
    for i, d in enumerate(data_list):
        d.y = torch.tensor([y[i]])
    tr = [j for j in tr if not np.isnan(y[j])]
    def mk(idx): return DataLoader([data_list[j] for j in idx], batch_size=bs, shuffle=False)
    ytr = y[tr]; pos = float((ytr == 1).sum()); neg = len(ytr) - pos
    pw = torch.tensor(neg / max(pos, 1.0), device=DEV)
    model = Net(arch).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    trl = DataLoader([data_list[j] for j in tr], batch_size=bs, shuffle=True)
    tel = mk(te)
    for ep in range(epochs):
        model.train()
        for b in trl:
            b = b.to(DEV); opt.zero_grad()
            out = model(b)
            loss = F.binary_cross_entropy_with_logits(out, b.y, pos_weight=pw)
            loss.backward(); opt.step()
    model.eval(); preds = []
    with torch.no_grad():
        for b in tel:
            b = b.to(DEV); preds.append(torch.sigmoid(model(b)).cpu().numpy())
    p = np.concatenate(preds)
    yte = y[te]; m = ~np.isnan(yte)
    auc = roc_auc_score(yte[m], p[m])
    # write per-molecule test predictions
    pdir = os.path.join(OUT, 'artifact', 'predictions_deep', name); os.makedirs(pdir, exist_ok=True)
    arr = np.column_stack([np.array(te)[m], yte[m], p[m]])
    fn = os.path.join(pdir, f'{arch}_s{seed}.csv')
    np.savetxt(fn, arr, delimiter=',', header='test_idx,label,score', comments='', fmt=['%d', '%d', '%.6f'])
    h = hashlib.sha256(open(fn, 'rb').read()).hexdigest()[:12]
    return auc, h


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV'])
    ap.add_argument('--archs', nargs='+', default=['gin', 'gcn', 'gat', 'attentivefp'])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        t = time.time(); auc, h = run('BACE', 'gin', 0, epochs=15)
        print(f"SMOKE BACE/gin/s0: AUC={auc:.4f} hash={h} {time.time()-t:.1f}s dev={DEV}", flush=True)
        sys.exit(0)
    log = []
    for name in a.datasets:
        for arch in a.archs:
            for s in range(a.seeds):
                t = time.time(); auc, h = run(name, arch, s, epochs=a.epochs)
                rec = {'dataset': name, 'arch': arch, 'seed': s, 'auc': round(auc, 4), 'hash': h, 'sec': round(time.time()-t, 1)}
                log.append(rec); print(f"{name}/{arch}/s{s}: AUC={auc:.4f} ({rec['sec']}s)", flush=True)
                json.dump(log, open(os.path.join(OUT, 'artifact', 'gnn_matrix.json'), 'w'), indent=1)
    print("MATRIX DONE", len(log), "runs")
