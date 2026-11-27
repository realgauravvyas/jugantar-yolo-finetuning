"""Run the larger YOLO26 candidate after the original queue releases the GPU."""

import argparse
import ctypes
from datetime import datetime, timedelta
import importlib
import json
import os


queue=importlib.import_module('run-jugantar-overnight')
NAME='05-yolo26x-full-1024'
MODEL='yolo26x.pt'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-pid',type=int,required=True)
    parser.add_argument('--deadline',type=datetime.fromisoformat,required=True)
    opts=parser.parse_args()
    state={'pid':os.getpid(),'after_pid':opts.after_pid,'deadline':opts.deadline.isoformat(),'attempts':[]}

    def update(status, **details):
        state.update(status=status,updated=queue.now().isoformat(),**details)
        file=queue.LOGS/'yolo26x-status.json'
        tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2),encoding='utf-8')
        tmp.replace(file)
        print(state['updated'],status,flush=True)

    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint]
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    kernel.SetThreadExecutionState(0x80000001)
    try:
        update('waiting for the four-run main queue')
        handle=kernel.OpenProcess(0x00100000,False,opts.after_pid)
        if handle:
            try:
                while kernel.WaitForSingleObject(handle,30000)==258:
                    if queue.now() >= opts.deadline-timedelta(minutes=75):
                        update('deferred: the main queue still owns the GPU near the morning cutoff')
                        return
            finally:
                kernel.CloseHandle(handle)
        if not (queue.ROOT/'weights'/MODEL).is_file():
            update('verified YOLO26x checkpoint missing')
            return
        if queue.now() >= opts.deadline-timedelta(minutes=75):
            update('deferred: less than 75 minutes left in the overnight window')
            return
        for batch in (2,1):
            name=NAME if batch==2 else NAME+'-batch1'
            logfile=queue.LOGS/f'{name}.log'
            update('training',current=name,batch=batch)
            started=queue.now()
            code=queue.invoke('train-jugantar.py',
                              ['--weights',MODEL,'--data','full','--name',name,'--batch',str(batch),
                               '--imgsz','1024','--epochs','30','--end-by',
                               (opts.deadline-timedelta(minutes=20)).isoformat()],logfile)
            state['attempts'].append(dict(batch=batch,code=code,seconds=(queue.now()-started).total_seconds(),log=logfile.name))
            best=queue.RUNS/name/'weights'/'best.pt'
            if code==0 and best.is_file():
                checkpoint=str(best.relative_to(queue.ROOT))
                update('evaluating',checkpoint=checkpoint)
                evaluation=queue.invoke('evaluate-jugantar.py',['--name',name,'--weights',checkpoint,'--imgsz','1024'],
                                        queue.LOGS/f'{name}-evaluation.log')
                if evaluation:
                    update('trained; evaluation failed',evaluation_exit=evaluation)
                    return
                summary=queue.invoke('summarize-jugantar.py',[],queue.LOGS/'result-summary-with-yolo26x.log')
                update('complete' if summary==0 else 'evaluated; summary failed',summary_exit=summary)
                return
            failure=logfile.read_text(encoding='utf-8',errors='replace').casefold()
            if 'out of memory' not in failure and 'outofmemoryerror' not in failure:
                break
        update('failed; see the experiment log')
    except Exception as error:
        update('stopped',error=str(error))
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    main()
