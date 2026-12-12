"""Execute the native NF4 CUDA backend; no downloads and no quality claim."""
import json

# Configure scoped caches before importing CUDA libraries.
import check_env  # noqa: F401
import bitsandbytes as bnb
import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU fallback")
    torch.manual_seed(0)
    layer = bnb.nn.Linear4bit(64, 32, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    y.float().square().mean().backward()
    torch.cuda.synchronize()
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    print(json.dumps(dict(status="PASS", backend="NF4 CUDA forward/backward", shape=list(y.shape),
                          torch=torch.__version__, cuda=torch.version.cuda, bitsandbytes=bnb.__version__,
                          gpu=torch.cuda.get_device_name())))


if __name__ == "__main__":
    main()
