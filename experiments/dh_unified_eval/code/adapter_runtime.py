"""Keep the common backbone context and original FP32 adapter parameters."""
import functools
import torch


def scope_adapter_autocast(modules):
    """Run each unchanged adapter forward under its original BF16 autocast.

    Applying autocast to the entire backbone changes saved baseline pixels.
    Limit it to the existing adapter module, which needs FP32 parameter casts;
    the VAE and other DiT modules retain the shared history protocol context.
    No resolution, weights, layers or decoder execution are changed.
    """
    for module in modules.values():
        original=module.forward

        @functools.wraps(original)
        def forward(*args, _original=original, **kwargs):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return _original(*args,**kwargs)

        module.forward=forward
