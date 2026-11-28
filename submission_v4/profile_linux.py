"""Bound a reproduction to four Linux CPUs and measure official subprocesses."""
import argparse,json,os,platform,resource,subprocess,sys,time
from pathlib import Path
import psutil

parser=argparse.ArgumentParser()
parser.add_argument('--method',required=True)
parser.add_argument('--checkpoint',required=True)
parser.add_argument('--split',default='test',choices=['test','validation'])
parser.add_argument('--prefix',default='outputs/final-test')
args=parser.parse_args()
allowed=sorted(os.sched_getaffinity(0))[:4];os.sched_setaffinity(0,allowed)
env=dict(os.environ,MP3_MODEL_DEVICE='cpu',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',USE_TF='0')
runs=[]
for module,extra in [('predict',['--workers','1','--method',args.method,'--checkpoint',args.checkpoint,'--output',args.prefix+'.json']),
                     ('score',['--workers','4','--predictions',args.prefix+'.json','--output',args.prefix+'-score.json'])]:
    command=[sys.executable,'-X','utf8','-m','mp3_sql.'+module,'--split',args.split]+extra
    before=resource.getrusage(resource.RUSAGE_CHILDREN)
    start=time.perf_counter();process=subprocess.Popen(command,env=env);parent=psutil.Process(process.pid);peak=0
    while process.poll() is None:
        try:
            rss=0
            for p in [parent]+parent.children(recursive=True):
                try:rss+=p.memory_info().rss
                except psutil.Error:pass
            peak=max(peak,rss)
        except psutil.Error:pass
        time.sleep(.02)
    if process.returncode:raise SystemExit(process.returncode)
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    entry={'module':module,'wall_seconds':time.perf_counter()-start,'cpu_seconds':after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
           'sampled_peak_process_tree_rss_bytes':peak,'command':command}
    runs.append(entry);print(json.dumps(entry),flush=True)
Path(args.prefix+'-resources.json').write_text(json.dumps({'platform':platform.platform(),'python':sys.version,'cpu_affinity':allowed,'runs':runs,
    'measurement':'CPU: Linux wait/rusage including descendants; aggregate RSS: 20ms sampling.'},indent=2),encoding='utf8')
