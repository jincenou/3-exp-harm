from datetime import timedelta
import os
import torch
import torch.distributed as dist

dist.init_process_group('gloo', timeout=timedelta(seconds=30))
value = torch.tensor([dist.get_rank() + 1.])
dist.all_reduce(value)
assert value.item() == 3 and dist.get_world_size() == 2
print('LOCAL_COMMUNICATION_PASSED', dist.get_rank(), os.environ['MASTER_ADDR'], flush=True)
dist.destroy_process_group()
