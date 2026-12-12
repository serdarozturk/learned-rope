"""Check that PyTorch and Warp both see the GPU and can run a kernel."""
import torch
import warp as wp

print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("  device:", torch.cuda.get_device_name(0))
    x = torch.randn(4096, 4096, device="cuda")
    print("  matmul ok:", float((x @ x).sum().item()) == float((x @ x).sum().item()))

wp.init()
print("warp", wp.__version__, "devices:", [str(d) for d in wp.get_cuda_devices()])


@wp.kernel
def scale(a: wp.array(dtype=float), s: float):
    i = wp.tid()
    a[i] = a[i] * s


a = wp.array([1.0, 2.0, 3.0], dtype=float, device="cuda:0")
wp.launch(scale, dim=3, inputs=[a, 2.0], device="cuda:0")
print("  warp kernel ok:", a.numpy().tolist())
