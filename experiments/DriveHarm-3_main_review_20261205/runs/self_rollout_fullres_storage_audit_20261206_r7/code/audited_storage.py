"""Observe the installed save_on_cpu hooks without changing their outputs.

Checks apply to tensors entering these hooks. Nested PyTorch checkpoint hooks
can own other saved tensors; this is not a claim to intercept every activation.
Additional copies/checks intentionally make this an instrumented diagnostic.
"""
import collections
import hashlib
import inspect
import torch


def digest(tensor):
    value = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


class AuditedSaveOnCPU:
    def __init__(self):
        self.original = torch.autograd.graph.save_on_cpu(pin_memory=False)
        self.packed = 0
        self.unpacked = 0
        self.checked_bytes_pack = 0
        self.checked_bytes_unpack = 0
        self.failures = []
        self.layout_changes = collections.Counter()
        self.dtypes = collections.Counter()
        self.shapes = collections.Counter()
        self.source_sha256 = hashlib.sha256(
            inspect.getsource(torch.autograd.graph.save_on_cpu).encode()).hexdigest()

    def pack(self, tensor):
        with torch.no_grad():
            packed = self.original.pack_hook(tensor)
            restored = self.original.unpack_hook(packed)
            if (restored.shape != tensor.shape or restored.dtype != tensor.dtype
                    or restored.device != tensor.device or not torch.equal(restored, tensor)):
                self.failures.append('pack_restore_value_shape_dtype_device_mismatch')
                raise RuntimeError(self.failures[-1])
            original_stride = tuple(tensor.stride())
            restored_stride = tuple(restored.stride())
            if original_stride != restored_stride:
                self.layout_changes[str((tuple(tensor.shape), original_stride, restored_stride))] += 1
            metadata = (tuple(tensor.shape), str(tensor.dtype), str(tensor.device), digest(packed[1]))
            self.packed += 1
            self.checked_bytes_pack += tensor.numel() * tensor.element_size()
            self.dtypes[str(tensor.dtype)] += 1
            self.shapes[str(tuple(tensor.shape))] += 1
            return packed, metadata

    def unpack(self, payload):
        packed, (shape, dtype, device, checksum) = payload
        with torch.no_grad():
            restored = self.original.unpack_hook(packed)
            if (tuple(restored.shape) != shape or str(restored.dtype) != dtype
                    or str(restored.device) != device or digest(restored) != checksum):
                self.failures.append('backward_restore_bytes_shape_dtype_device_mismatch')
                raise RuntimeError(self.failures[-1])
            self.unpacked += 1
            self.checked_bytes_unpack += restored.numel() * restored.element_size()
            return restored

    def context(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)

    def report(self):
        return {
            'status': 'no_mismatch_observed' if not self.failures else 'failed',
            'torch_version': torch.__version__,
            'installed_save_on_cpu_source_sha256': self.source_sha256,
            'pack_restore_tensor_equal_checks': self.packed,
            'actual_backward_unpack_byte_hash_checks': self.unpacked,
            'logical_bytes_checked_at_pack': self.checked_bytes_pack,
            'logical_bytes_checked_at_unpack': self.checked_bytes_unpack,
            'failures': self.failures,
            'dtype_counts': dict(self.dtypes),
            'shape_counts': dict(self.shapes),
            'pack_restore_stride_changes': dict(self.layout_changes),
            'scope': 'Only tensors entering the installed save_on_cpu hooks; no GPU-only full-resolution reference is asserted.',
            'formal_training': False,
        }
