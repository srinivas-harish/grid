"""OGB MoleculeNet data, the pinned OGB scaffold split, and a deterministic 10-fold scaffold partition."""
import os, io, zipfile, urllib.request, numpy as np, pandas as pd
ROOT = os.environ.get("REBUT", "/scratch/ssh9964/rebut")
TASKS = ["bace", "bbbp", "clintox", "sider", "tox21", "hiv"]
TEST_N = {"bace": 152, "bbbp": 204, "clintox": 148, "sider": 143, "tox21": 784, "hiv": 4113}
URL = "https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/{}.zip"

def fetch(task):
    d = os.path.join(ROOT, "data", task)
    if not os.path.exists(os.path.join(d, "ok")):
        os.makedirs(d, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL.format(task), timeout=300).read()))
        z.extractall(d); open(os.path.join(d, "ok"), "w").write("ok")
    return d

def _find(d, *parts):
    for r, _, fs in os.walk(d):
        p = os.path.join(r, parts[-1])
        if parts[-1] in fs and all(x in r for x in parts[:-1]): return p
    raise FileNotFoundError(parts)

def load(task):
    d = fetch(task)
    df = pd.read_csv(_find(d, "mapping", "mol.csv.gz"))
    smiles = df["smiles"].tolist()
    ycols = [c for c in df.columns if c not in ("smiles", "mol_id")]
    Y = df[ycols].to_numpy(dtype=float)
    sp = {k: pd.read_csv(_find(d, "scaffold", f"{k}.csv.gz"), header=None)[0].to_numpy() for k in ("train", "valid", "test")}
    assert len(sp["test"]) == TEST_N[task], (task, len(sp["test"]))
    return smiles, Y, ycols, sp

def scaffold_folds(smiles, k=10):
    """Bemis-Murcko scaffolds with chirality (as OGB); largest scaffold sets first, each to the lightest fold."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    groups = {}
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        key = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=True) if m is not None else f"bad{i}"
        groups.setdefault(key, []).append(i)
    sets = sorted(groups.values(), key=lambda g: (len(g), g[0]), reverse=True)
    fold = np.full(len(smiles), -1); load_ = np.zeros(k, int)
    for g in sets:
        f = int(np.argmin(load_)); fold[g] = f; load_[f] += len(g)
    return fold

def split_for(task, protocol, fold=None):
    smiles, Y, ycols, sp = load(task)
    if protocol == "ogb":
        return smiles, Y, ycols, sp["train"], sp["valid"], sp["test"]
    fp = os.path.join(ROOT, "data", task, "folds10.npy")
    if not os.path.exists(fp):
        np.save(fp + ".tmp.npy", scaffold_folds(smiles)); os.replace(fp + ".tmp.npy", fp)
    f = np.load(fp); te = np.where(f == fold)[0]; va = np.where(f == (fold + 1) % 10)[0]
    tr = np.where((f != fold) & (f != (fold + 1) % 10))[0]
    return smiles, Y, ycols, tr, va, te

def write_preds(path, idx, Y, P, ycols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {"idx": idx}
    for j, c in enumerate(ycols): out[f"y_{c}"] = Y[:, j]; out[f"p_{c}"] = P[:, j]
    tmp = path + ".tmp"; pd.DataFrame(out).to_csv(tmp, index=False); os.replace(tmp, path)
    assert len(pd.read_csv(path)) == len(idx)
