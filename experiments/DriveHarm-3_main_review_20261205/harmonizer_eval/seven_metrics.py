"""Seven-metric extension primitives; no repair model or training code is changed."""
import os
os.environ['XFORMERS_DISABLED'] = '1'
import sys
from itertools import product
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from .common import ROOT, WH

RUN = ROOT/'runs/seven_metrics_512x288_20261206'
OUT = RUN/'evaluation'
DINO = ROOT/'models/metrics/dinov2_vitb14_pretrain.pth'
DETECTOR = ROOT/'models/metrics/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'
CLASSES = {'vehicle.car':3, 'vehicle.bus.bendy':6, 'vehicle.bus.rigid':6, 'vehicle.truck':8}


def configure():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def projected_box(row, token):
    """Recover native box from canonical asset binding, then project in CV axes."""
    meta = row['camera_metadata']; binding = row['asset_bindings'][token]
    world_box = np.asarray(row['world_transforms'][token],np.float64) @ np.linalg.inv(np.asarray(binding['box_from_asset'],np.float64))
    train_gl = np.eye(4); train_gl[:3] = meta['model_camera_to_world']
    cam_box = np.diag([1.,-1.,-1.,1.]) @ np.linalg.inv(train_gl) @ np.asarray(meta['train_from_world']) @ world_box
    signs = np.asarray(list(product((-1.,1.),repeat=3)))
    corners = signs * np.asarray(binding['native_dimensions_wlh'])[None,:] / 2
    xyz = (np.c_[corners,np.ones(8)] @ cam_box.T)[:,:3]
    points = list(xyz[xyz[:,2]>=.5])
    for i in range(8):
        for j in range(i+1,8):
            if np.count_nonzero(signs[i]!=signs[j])!=1: continue
            a,b = xyz[i],xyz[j]
            if (a[2]<.5) != (b[2]<.5): points.append(a+(.5-a[2])/(b[2]-a[2])*(b-a))
    if not points: return None
    points=np.asarray(points); uvw=points@np.asarray(meta['K']).T; uv=uvw[:,:2]/uvw[:,2:]
    box=np.r_[uv.min(0),uv.max(0)]
    box[[0,2]]=np.clip(box[[0,2]],0,row['width'])*WH[0]/row['width']
    box[[1,3]]=np.clip(box[[1,3]],0,row['height'])*WH[1]/row['height']
    return box.tolist() if np.all(box[2:]>box[:2]) else None


def iou_matrix(a,b):
    a=np.asarray(a,np.float64).reshape(-1,4); b=np.asarray(b,np.float64).reshape(-1,4)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    intersection=wh.prod(2)
    return intersection/np.maximum(1e-12,(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-intersection)


def linear_sum_assignment(cost):
    """Exact rectangular Hungarian assignment, with zero-cost dummy detections."""
    cost=np.asarray(cost,np.float64)
    n,original_m=cost.shape
    if not n or not original_m: return np.array([],int),np.array([],int)
    m=max(n,original_m)
    cost=np.pad(cost,((0,0),(0,m-original_m)))
    u=np.zeros(n+1);v=np.zeros(m+1);p=np.zeros(m+1,int);way=np.zeros(m+1,int)
    for i in range(1,n+1):
        p[0]=i;j0=0;minimum=np.full(m+1,np.inf);used=np.zeros(m+1,bool)
        while True:
            used[j0]=True;i0=p[j0];delta=np.inf;j1=0
            for j in range(1,m+1):
                if used[j]:continue
                current=cost[i0-1,j-1]-u[i0]-v[j]
                if current<minimum[j]:minimum[j]=current;way[j]=j0
                if minimum[j]<delta:delta=minimum[j];j1=j
            for j in range(m+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:minimum[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    pairs=sorted((p[j]-1,j-1) for j in range(1,original_m+1) if p[j])
    return np.asarray([a for a,b in pairs],int),np.asarray([b for a,b in pairs],int)


def match(refs, detections):
    values=np.zeros(len(refs),np.float64); matches=np.full(len(refs),-1,np.int64)
    for label in sorted({r['label'] for r in refs}):
        ri=[i for i,r in enumerate(refs) if r['label']==label]
        di=[i for i,d in enumerate(detections) if d['label']==label]
        if not di: continue
        matrix=iou_matrix([refs[i]['geometry_box'] for i in ri],[detections[i]['box'] for i in di])
        rows,cols=linear_sum_assignment(-matrix)
        for i,j in zip(rows,cols):
            if matrix[i,j]>0: values[ri[i]]=matrix[i,j]; matches[ri[i]]=di[j]
    return values,matches


def temporal(frames):
    assert len(frames)==16
    return 1-float(np.abs(np.diff(np.asarray(frames,dtype=np.int16),axis=0)).mean(dtype=np.float64))/255


class Dino:
    def __init__(self):
        sys.path.insert(0,str(ROOT/'vendor/dinov2_seven'))
        from dinov2.hub.backbones import dinov2_vitb14
        self.model=dinov2_vitb14(pretrained=False)
        self.model.load_state_dict(torch.load(DINO,map_location='cpu',weights_only=True),strict=True)
        self.model=self.model.cuda().eval().requires_grad_(False)
        self.transform=transforms.Compose([transforms.Resize((224,224),interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])

    @torch.inference_mode()
    def __call__(self,pictures):
        x=torch.stack([self.transform(p) for p in pictures]).cuda()
        f=self.model.forward_features(x)['x_norm_clstoken'].float()
        return torch.nn.functional.normalize(f,dim=-1).cpu().numpy()


class Detector:
    def __init__(self):
        self.model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=91,
            box_score_thresh=.5,box_nms_thresh=.5,box_detections_per_img=100,min_size=800,max_size=1333)
        self.model.load_state_dict(torch.load(DETECTOR,map_location='cpu',weights_only=True),strict=True)
        self.model=self.model.cuda().eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self,pictures):
        tensors=[torch.from_numpy(np.array(p)).permute(2,0,1).cuda().float()/255 for p in pictures]
        out=self.model(tensors); result=[]
        for row in out:
            boxes=row['boxes'].cpu().tolist(); scores=row['scores'].cpu().tolist(); labels=row['labels'].cpu().tolist()
            result.append([{'box':b,'score':s,'label':l} for b,s,l in zip(boxes,scores,labels) if l in (3,6,8) and s>=.5])
        return result
