#!/bin/bash
# Environment on /scratch (uv-managed Python 3.11 + torch cu124 wheels); pre-downloads the four checkpoints and the six OGB datasets.
set -e; R=/scratch/ssh9964/rebut; mkdir -p $R/bin $R/logs $R/hf; cd $R
export UV_CACHE_DIR=$R/uvcache UV_PYTHON_INSTALL_DIR=$R/py HF_HOME=$R/hf
[ -x bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$R/bin UV_NO_MODIFY_PATH=1 sh
[ -x env/bin/python ] || bin/uv venv env --python 3.11
bin/uv pip install --python env/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
bin/uv pip install --python env/bin/python "transformers>=4.53,<5" "numpy<2.3" pandas scikit-learn rdkit lightgbm unimol_tools huggingface_hub
source $R/code/envrc
python -c "import torch,transformers,rdkit,lightgbm,unimol_tools;print('ENV', torch.__version__, transformers.__version__, torch.cuda.is_available())"
python -c "
from huggingface_hub import snapshot_download
for m in ['DeepChem/ChemBERTa-77M-MLM','ibm/MoLFormer-XL-both-10pct','Qwen/Qwen3-0.6B']: print('HF', snapshot_download(m))
from data import load, TASKS, split_for
for t in TASKS: s,Y,c,sp=load(t); print('DATA', t, len(s), {k:len(v) for k,v in sp.items()})
for t in ['bace','bbbp','clintox','sider','tox21']: split_for(t,'cv',0)
print('SETUP_OK')"
