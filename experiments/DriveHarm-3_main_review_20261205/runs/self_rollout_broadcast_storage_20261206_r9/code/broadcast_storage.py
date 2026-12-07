"""Keep broadcast sharing when storing saved tensors on CPU.

Only zero-stride dimensions of length > 1 are collapsed. Such a dimension
addresses the identical original storage element at every index. Expand
restores the logical shape and sharing without numerical computation.
Other layouts keep the installed save_on_cpu behavior unchanged.
"""
import torch


class BroadcastPreservingSaveOnCPU:
    def __init__(self):
        self.original = torch.autograd.graph.save_on_cpu(pin_memory=False)
        self.packs = self.unpacks = self.collapsed = 0
        self.logical_bytes = self.compact_logical_bytes = 0

    def pack(self, tensor):
        with torch.no_grad():
            shape = tuple(tensor.shape)
            axes = [i for i, (size, stride) in enumerate(zip(shape, tensor.stride()))
                    if size > 1 and stride == 0]
            compact = tensor
            for axis in axes:
                compact = compact.narrow(axis, 0, 1)
            self.packs += 1
            self.collapsed += bool(axes)
            self.logical_bytes += tensor.numel() * tensor.element_size()
            self.compact_logical_bytes += compact.numel() * compact.element_size()
            return self.original.pack_hook(compact), shape

    def unpack(self, payload):
        packed, shape = payload
        with torch.no_grad():
            compact = self.original.unpack_hook(packed)
            self.unpacks += 1
            return compact if tuple(compact.shape) == shape else compact.expand(shape)

    def context(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)

    def report(self):
        return {'packed_tensors': self.packs, 'unpacked_tensors': self.unpacks,
                'broadcast_tensors_stored_once': self.collapsed,
                'original_logical_bytes': self.logical_bytes,
                'compact_logical_bytes': self.compact_logical_bytes,
                'logical_saved_bytes': self.logical_bytes - self.compact_logical_bytes,
                'not_peak_live_memory_measurement': True,
                'dtype_changed': False, 'quantization': False, 'recomputation': False,
                'formal_training': False}
