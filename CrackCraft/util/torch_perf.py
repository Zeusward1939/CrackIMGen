import os
from contextlib import nullcontext


def configure_torch_performance(torch_module, opt=None):

    benchmark = bool(getattr(opt, 'cudnn_benchmark', True))
    allow_tf32 = bool(getattr(opt, 'tf32', True))
    torch_module.backends.cudnn.benchmark = benchmark
    if hasattr(torch_module.backends, 'cuda') and hasattr(torch_module.backends.cuda, 'matmul'):
        torch_module.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch_module.backends, 'cudnn'):
        torch_module.backends.cudnn.allow_tf32 = allow_tf32
    if hasattr(torch_module, 'set_float32_matmul_precision'):
        default_precision = 'high' if allow_tf32 else 'highest'
        torch_module.set_float32_matmul_precision(
            os.environ.get('TORCH_FLOAT32_MATMUL_PRECISION', default_precision))


def amp_is_enabled(torch_module, opt):
    return bool(getattr(opt, 'amp', False)) and torch_module.cuda.is_available()


def resolve_amp_dtype(torch_module, opt):

    name = str(getattr(opt, 'amp_dtype', 'auto')).lower()
    if name == 'auto':
        supported = getattr(torch_module.cuda, 'is_bf16_supported', lambda: False)()
        name = 'bf16' if supported else 'fp16'
    if name == 'bf16':
        return torch_module.bfloat16
    if name == 'fp16':
        return torch_module.float16
    raise ValueError('Unsupported AMP dtype: %s' % name)


def autocast_context(torch_module, opt):
    if not amp_is_enabled(torch_module, opt):
        return nullcontext()
    return torch_module.autocast(
        device_type='cuda', dtype=resolve_amp_dtype(torch_module, opt))


def create_grad_scaler(torch_module, opt):

    enabled = amp_is_enabled(torch_module, opt) and \
        resolve_amp_dtype(torch_module, opt) == torch_module.float16
    try:
        return torch_module.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):
        return torch_module.cuda.amp.GradScaler(enabled=enabled)


def describe_performance_mode(torch_module, opt):
    amp_name = 'off'
    if amp_is_enabled(torch_module, opt):
        amp_name = str(resolve_amp_dtype(torch_module, opt)).replace('torch.', '')
    return 'AMP=%s channels_last=%s TF32=%s cudnn_benchmark=%s' % (
        amp_name,
        bool(getattr(opt, 'channels_last', False)),
        bool(getattr(opt, 'tf32', True)),
        bool(getattr(opt, 'cudnn_benchmark', True)),
    )
