import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

class Pairs(torch.utils.data.Dataset):
    def __init__(self,path):
        self.rows=list(map(json.loads,Path(path).read_text().splitlines()))
        assert self.rows

    def __len__(self):return len(self.rows)

    @staticmethod
    def image(path):
        with Image.open(path) as im:
            # Same full-view geometry for source and target, no random crops.
            im=im.convert('RGB').resize((1024,576),Image.Resampling.LANCZOS)
            return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1

    def __getitem__(self,i):
        row=self.rows[i]
        return dict(source=self.image(row['paths']['input']).unsqueeze(1),
                    target=self.image(row['paths']['gt']),id=row['exposure_id'],scene=row['scene'],camera=row['camera'])
