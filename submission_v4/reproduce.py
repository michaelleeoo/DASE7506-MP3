"""Run from the unchanged official package root; all prediction is offline."""
import argparse,os,subprocess,sys
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--split',choices=['test','validation'],default='test')
parser.add_argument('--base-model',default=os.environ.get('MP3_BASE_MODEL'))
parser.add_argument('--adapter',default=os.environ.get('MP3_ADAPTER_DIR'))
parser.add_argument('--output-dir',default='outputs')
args=parser.parse_args()
if not Path('mp3_sql/data/manifest.json').is_file():parser.error('Run from the unchanged official package root.')
if not args.base_model or not args.adapter:parser.error('Provide --base-model and --adapter, or MP3_BASE_MODEL and MP3_ADAPTER_DIR.')
source=Path(__file__).resolve().parent;output=Path(args.output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,MP3_BASE_MODEL=str(Path(args.base_model).resolve()),MP3_ADAPTER_DIR=str(Path(args.adapter).resolve()),
         MP3_MODEL_DEVICE='cpu',MP3_MODEL_LOG=str(output/(args.split+'-model-log.jsonl')),
         HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',
         OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
env['PYTHONPATH']=str(source)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
if hasattr(os,'sched_setaffinity'):
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
Path(env['MP3_MODEL_LOG']).write_text('',encoding='utf8')
commands=[['check_data'],['predict','--split',args.split,'--workers','1','--method',str(source/'submission.py'),
          '--checkpoint',str(source/'config.json'),'--output',str(output/(args.split+'.json'))],
          ['score','--split',args.split,'--workers','4','--predictions',str(output/(args.split+'.json')),
           '--output',str(output/(args.split+'-score.json'))]]
for module,*rest in commands:
    subprocess.run([sys.executable,'-X','utf8','-m','mp3_sql.'+module]+rest,env=env,check=True)
