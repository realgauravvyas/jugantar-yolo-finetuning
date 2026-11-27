"""Train one predeclared five-class document-layout experiment on the local GPU."""

import argparse
from datetime import datetime
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--data', choices=('full', 'screened'), required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--imgsz', type=int, required=True)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--end-by', type=datetime.fromisoformat)
    opts = parser.parse_args()
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'ultralytics-config'))
    os.environ.setdefault('WANDB_MODE', 'disabled')

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this overnight run')
    for weight in (ROOT/'weights'/opts.weights, ROOT/'data'/f'jugantar-{opts.data}.yaml'):
        if not weight.is_file():
            raise FileNotFoundError(weight)
    print(f'CUDA device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}', flush=True)
    model = YOLO(str(ROOT/'weights'/opts.weights))

    def end_by_deadline(trainer):
        if datetime.now(opts.end_by.tzinfo) >= opts.end_by:
            print('Stopping after this epoch because the time limit was reached.', flush=True)
            trainer.stop = True

    if opts.end_by is not None:
        model.add_callback('on_fit_epoch_end', end_by_deadline)
    model.train(data=str(ROOT/'data'/f'jugantar-{opts.data}.yaml'), project=str(ROOT/'runs'),name=opts.name,
                epochs=opts.epochs,imgsz=opts.imgsz,batch=opts.batch,device=0,workers=2,amp=True,
                optimizer='SGD',lr0=0.003,lrf=0.1,momentum=0.937,weight_decay=0.0005,patience=12,
                seed=42,deterministic=True,save=True,save_period=10,cache=False,rect=False,nbs=64,
                plots=True,exist_ok=False,fliplr=0.0,flipud=0.0,degrees=0.0,mosaic=0.0,mixup=0.0,
                hsv_h=0.0,hsv_s=0.0,hsv_v=0.12,translate=0.035,scale=0.20,verbose=False)


if __name__ == '__main__':
    train()
