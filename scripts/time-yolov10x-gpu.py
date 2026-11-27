import gc
import json
import statistics
from time import perf_counter

import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel


def measure(size, batch_size):
    model = DetectionModel('yolov10x.yaml', nc=5, verbose=False).cuda().train()
    model.args = get_cfg()
    optimizer = torch.optim.SGD(model.parameters(), lr=0, momentum=0.937, foreach=False)
    indices = torch.arange(batch_size, device='cuda').repeat_interleave(60)
    labels = torch.randint(0, 5, (len(indices), 1), device='cuda').float()
    boxes = 0.8 * torch.rand((len(indices), 4), device='cuda') + 0.1
    boxes[:, 2:] *= 0.15
    batch = dict(img=torch.rand(batch_size, 3, size, size, device='cuda'),
                 batch_idx=indices, cls=labels, bboxes=boxes)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for index in range(13):
        torch.cuda.synchronize()
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            loss, _ = model(batch)
        loss.sum().backward()
        optimizer.step()
        torch.cuda.synchronize()
        if index >= 4:
            times.append(perf_counter() - start)
    return dict(size=size,batch=batch_size,median_step_s=statistics.median(times),
                steps_s=[round(t,3) for t in times], peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(4)
    for size, batch_size in ((832,2), (1024,2), (1280,1)):
        try:
            print(json.dumps(measure(size,batch_size)), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps(dict(size=size,batch=batch_size,error='CUDA OOM')), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
