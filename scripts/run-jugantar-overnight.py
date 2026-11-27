"""Run the overnight queue sequentially and retain diagnostics for every attempt."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timedelta


ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT/'logs'
RUNS = ROOT/'runs'
SCRIPTS = ROOT/'scripts'
PLAN = (
    dict(name='01-yolov10x-full-1024',weights='md2_PT_indicdlp_FT.pt',data='full',imgsz=1024,batch=2),
    dict(name='02-yolov10x-screened-1024',weights='md2_PT_indicdlp_FT.pt',data='screened',imgsz=1024,batch=2),
    dict(name='03-yolo26m-full-1024',weights='yolo26m.pt',data='full',imgsz=1024,batch=2),
    dict(name='04-yolov10x-full-1280',weights='md2_PT_indicdlp_FT.pt',data='full',imgsz=1280,batch=2),
)


def now():
    return datetime.now().astimezone()


def record(state):
    path = LOGS/'queue-status.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
    temp.replace(path)
    print(state['updated'], state['stage'], state.get('current',''), flush=True)


def invoke(script, args, logfile):
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONUTF8='1', YOLO_CONFIG_DIR=str(ROOT/'ultralytics-config'),
               WANDB_MODE='disabled')
    with logfile.open('w',encoding='utf-8') as f:
        return subprocess.run([sys.executable,str(SCRIPTS/script),*args],cwd=ROOT,env=env,
                              stdout=f,stderr=subprocess.STDOUT,check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=datetime.fromisoformat,required=True)
    parser.add_argument('--epochs',type=int,default=30)
    opts = parser.parse_args()
    LOGS.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    state = dict(pid=os.getpid(),started=now().isoformat(),deadline=opts.deadline.isoformat(),
                 experiments=[],stage='starting',updated=now().isoformat())

    def update(stage, current=''):
        state.update(stage=stage,current=current,updated=now().isoformat())
        record(state)

    keep_awake = ctypes.windll.kernel32.SetThreadExecutionState if os.name == 'nt' else None
    if keep_awake:
        keep_awake(0x80000001)
    try:
        update('preflight')
        if not (ROOT/'data'/'split-summary.json').is_file():
            raise RuntimeError('Dataset preparation is incomplete')
        for e in PLAN:
            result = dict(**e, attempts=[])
            state['experiments'].append(result)
            if now() >= opts.deadline - timedelta(minutes=25):
                result['status'] = 'deferred; less than 25 minutes before deadline'
                continue
            if not (ROOT/'weights'/e['weights']).is_file():
                result['status'] = 'checkpoint missing'
                continue
            chosen = None
            for batch in (e['batch'], 1) if e['batch'] > 1 else (1,):
                name = e['name'] if batch==e['batch'] else f"{e['name']}-batch1"
                logfile = LOGS/f'{name}.log'
                if (RUNS/name/'weights'/'best.pt').is_file():
                    chosen = name
                    result['status'] = 'previous checkpoint available'
                    break
                if (RUNS/name).exists():
                    name += '-retry-'+now().strftime('%H%M%S')
                    logfile = LOGS/f'{name}.log'
                update('training', name)
                started = now()
                args = ['--weights',e['weights'],'--data',e['data'],'--name',name,
                        '--batch',str(batch),'--imgsz',str(e['imgsz']),'--epochs',str(opts.epochs),
                        '--end-by',(opts.deadline-timedelta(minutes=20)).isoformat()]
                code = invoke('train-jugantar.py',args,logfile)
                result['attempts'].append(dict(name=name,batch=batch,exit=code,seconds=(now()-started).total_seconds(),log=logfile.name))
                if code == 0 and (RUNS/name/'weights'/'best.pt').is_file():
                    chosen = name
                    result['status'] = 'trained'
                    break
                contents = logfile.read_text(encoding='utf-8', errors='replace').casefold()
                if 'out of memory' not in contents and 'outofmemoryerror' not in contents:
                    break
            if chosen is None:
                result['status'] = 'failed; see experiment log'
                update('training failed', e['name'])
                continue
            result['checkpoint'] = str((RUNS/chosen/'weights'/'best.pt').relative_to(ROOT))
            if (SCRIPTS/'evaluate-jugantar.py').is_file():
                update('evaluating', chosen)
                result['evaluation_exit'] = invoke('evaluate-jugantar.py',
                   ['--name',chosen,'--weights',result['checkpoint'],'--imgsz','1024'],LOGS/f'{chosen}-evaluation.log')
            update('experiment recorded',chosen)
        if (SCRIPTS/'evaluate-jugantar.py').is_file() and (ROOT/'weights'/'md2_PT_indicdlp_FT.pt').is_file():
            update('evaluating original checkpoint')
            state['baseline_evaluation_exit'] = invoke('evaluate-jugantar.py',
                 ['--name','00-indicdlp-original-1024','--weights','weights/md2_PT_indicdlp_FT.pt','--imgsz','1024'],
                 LOGS/'00-baseline-evaluation.log')
        if (SCRIPTS/'summarize-jugantar.py').is_file():
            update('summarizing results')
            state['summary_exit'] = invoke('summarize-jugantar.py',[],LOGS/'result-summary.log')
        update('queue complete')
    except Exception as err:
        state['error'] = str(err)
        update('queue stopped')
        raise
    finally:
        if keep_awake:
            keep_awake(0x80000000)


if __name__ == '__main__':
    main()
