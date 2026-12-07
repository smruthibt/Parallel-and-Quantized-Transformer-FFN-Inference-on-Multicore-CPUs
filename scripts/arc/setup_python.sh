#!/usr/bin/env bash
# Run once on the ARC login node, from the project copy, before step 21 (D-73):
#   scripts/arc/setup_python.sh
# Creates .venv with the pinned packages of requirements.txt (PyTorch from its CPU-only wheel index, so
# no CUDA libraries are installed) and downloads GPT-2 small and the WikiText-2 test split into the
# Hugging Face cache (~/.cache/huggingface). The batch job reads them offline (job.sbatch sets
# HF_HUB_OFFLINE=1), so compute nodes need no internet access. Output, package list and file
# checksums are appended to results/slurm/python_setup.txt; a last step loads everything offline.
# The interpreter must exist on the compute nodes as well: the login node has /usr/bin/python3.12, the
# compute nodes have only 3.6-3.11. So the venv is built on a standalone CPython (PY_VERSION, the Mac's
# version) that uv installs into the shared home: uv itself goes into ~/.local/uv-tool (from PyPI), the
# interpreter into ~/.local/share/uv/python. An existing .venv on another interpreter is re-pointed
# (venv --upgrade; same minor version, so the installed packages stay valid).
#   PY_VERSION (default 3.12.12)   MODELS (default gpt2)
set -eu -o pipefail
cd "$(dirname "$0")/../.."
PY_VERSION=${PY_VERSION:-3.12.12}
MODELS=${MODELS:-gpt2}
UV=$HOME/.local/uv-tool/bin/uv
mkdir -p results/slurm
{
  echo "== $(date '+%F %T') on $(hostname): CPython $PY_VERSION via uv, models: $MODELS"
  [[ -x $UV ]] || { python3.12 -m venv "$HOME/.local/uv-tool" && "$HOME/.local/uv-tool/bin/pip" install uv; }
  "$UV" --version
  "$UV" python install --no-bin "$PY_VERSION"
  PY=$("$UV" python find --no-project "$PY_VERSION")
  echo "interpreter: $PY ($("$PY" --version 2>&1))"
  if [[ ! -x .venv/bin/python ]]; then
    "$PY" -m venv .venv
  elif [[ $(readlink -f .venv/bin/python) != $(readlink -f "$PY") ]]; then
    echo "re-pointing .venv from $(readlink -f .venv/bin/python) to $PY"
    "$PY" -m venv --upgrade .venv
    # venv --upgrade rewrites pyvenv.cfg but keeps an interpreter link whose target exists (on the login node)
    ln -sfn "$PY" ".venv/bin/python${PY_VERSION%.*}"
  fi
  [[ $(readlink -f .venv/bin/python) == $(readlink -f "$PY") ]] || { echo ".venv/bin/python is not $PY"; exit 1; }
  ls -l .venv/bin/python*
  cat .venv/pyvenv.cfg
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)"
  .venv/bin/python -m pip install -r requirements.txt
  echo "== installed packages"
  .venv/bin/python -m pip freeze
  echo "== downloads"
  .venv/bin/python - $MODELS <<'EOF'
import hashlib, os, sys
sys.path.insert(0, "scripts")
from huggingface_hub import hf_hub_download, snapshot_download
from perplexity import HF_IDS, WIKITEXT

def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

for name in sys.argv[1:]:
    d = snapshot_download(HF_IDS[name], allow_patterns=["*.json", "*.txt", "model.safetensors"],
                          ignore_patterns=["*/*"])   # top-level files only (not onnx/ and the like)
    for f in sorted(os.listdir(d)):
        if os.path.isfile(os.path.join(d, f)):
            print(f"{HF_IDS[name]}/{f} sha256={sha(os.path.join(d, f))}")
p = hf_hub_download(repo_id=WIKITEXT[0], filename=WIKITEXT[1], repo_type="dataset")
print(f"{WIKITEXT[0]}/{WIKITEXT[1]} sha256={sha(p)}")
EOF
  echo "== offline check (as the batch job reads them: HF_HUB_OFFLINE=1)"
  HF_HUB_OFFLINE=1 .venv/bin/python - $MODELS <<'EOF'
import sys
sys.path.insert(0, "scripts")
from perplexity import HF_IDS, wikitext_ids
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

for name in sys.argv[1:]:
    tok = GPT2TokenizerFast.from_pretrained(HF_IDS[name])
    model = GPT2LMHeadModel.from_pretrained(HF_IDS[name])
    print(f"{name}: {sum(p.numel() for p in model.parameters())} parameters")
ids, path, sha = wikitext_ids(tok)
print(f"WikiText-2 test: {ids.numel()} tokens, sha256={sha}")
EOF
  echo "== done $(date '+%F %T')"
} 2>&1 | tee -a results/slurm/python_setup.txt
