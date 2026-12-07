"""Persistent exact-version metric process; stdin/stdout carry framed local messages."""
import pickle
import struct
import sys
import time
import numpy as np
import torch
from PIL import Image
from .metrics import Metrics, box_alpha


def receive(stream):
    header=stream.read(8)
    if not header:return None
    if len(header)!=8:raise EOFError('Truncated message header')
    length=struct.unpack('<Q',header)[0]
    if length>64<<20:raise ValueError('Oversize local metric message')
    chunks=[];remaining=length
    while remaining:
        block=stream.read(remaining)
        if not block:raise EOFError('Truncated message')
        chunks.append(block);remaining-=len(block)
    # Only our own child/parent pipe writes these messages.
    return pickle.loads(b''.join(chunks))


def send(stream,value):
    data=pickle.dumps(value,protocol=5)
    payload=memoryview(struct.pack('<Q',len(data))+data)
    while payload:
        written=stream.write(payload)
        if not written:raise BrokenPipeError('Metric pipe closed')
        payload=payload[written:]
    stream.flush()


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    import torchvision,PIL
    assert torch.__version__.split('+')[0]=='2.7.1'
    assert torchvision.__version__.split('+')[0]=='0.22.1'
    assert np.__version__=='1.26.4' and PIL.__version__=='11.1.0'
    metrics=Metrics()
    send(sys.stdout.buffer,{'ready':True,'python':sys.version,'torch':torch.__version__,
                           'torchvision':torchvision.__version__,'numpy':np.__version__,'Pillow':PIL.__version__})
    with torch.inference_mode():
        while (request:=receive(sys.stdin.buffer)) is not None:
            pictures=[Image.fromarray(p) for p in request['pixels']]
            result={'features':metrics.features(pictures),'dino':None,'dino_common':None,'region':None}
            box=request.get('box')
            if box:
                result['dino']=metrics.distances(pictures,box,parity=request.get('parity',False))
                common=request.get('common_box')
                result['dino_common']=result['dino'] if common==box else metrics.distances(pictures,common)
                if request.get('region'):
                    gt,src= pictures[:2];pred=pictures[6] # gt,input,t150,t200,t250,t300,t350,t400
                    alpha=box_alpha(box)
                    # Order inside,outside,gt_crop,input_crop,t350_crop.
                    special=[Image.composite(pred,src,alpha),Image.composite(src,pred,alpha),
                             gt.crop(box),src.crop(box),pred.crop(box)]
                    result['region']=metrics.features(special)
            send(sys.stdout.buffer,result)


if __name__=='__main__':main()
