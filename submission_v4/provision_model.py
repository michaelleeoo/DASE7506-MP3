"""Download the immutable public base before entering offline reproduction."""
import argparse
from huggingface_hub import snapshot_download

parser=argparse.ArgumentParser()
parser.add_argument('--output',default='models/qwen3-0.6b')
args=parser.parse_args()
print(snapshot_download('Qwen/Qwen3-0.6B',revision='c1899de289a04d12100db370d81485cdf75e47ca',
    allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','LICENSE','README.md'],local_dir=args.output))
