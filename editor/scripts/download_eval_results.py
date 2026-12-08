from huggingface_hub import snapshot_download
from pathlib import Path
p=snapshot_download('Son-Of-Zeus/halo-weditor-eval-results',repo_type='dataset',local_dir=Path(__file__).resolve().parent.parent/'results/hf_eval')
print(p)
