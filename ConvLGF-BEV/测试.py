import torch

# 检查 CUDA 是否可用
print("CUDA 是否可用:", torch.cuda.is_available())

# 检查当前 CUDA 设备名称
if torch.cuda.is_available():
    print("当前 CUDA 设备:", torch.cuda.get_device_name(0))
else:
    print("CUDA 不可用，使用的是 CPU")

# 创建一个张量
x = torch.tensor([1.0, 2.0, 3.0])

# 尝试将张量移动到 CUDA 设备
if torch.cuda.is_available():
    x_cuda = x.to('cuda')
    print("张量已移至 CUDA:", x_cuda)
    print("张量所在设备:", x_cuda.device)
else:
    print("CUDA 不可用，张量仍在 CPU 上")

print("PyTorch 版本:", torch.__version__)
print("CUDA 版本:", torch.version.cuda)  # 如果 CUDA 不可用，这里会报错

# 测试 CUDA 计算
if torch.cuda.is_available():
    a = torch.randn(1000, 1000).to('cuda')
    b = torch.randn(1000, 1000).to('cuda')
    c = a @ b  # 矩阵乘法
    print("CUDA 计算成功，结果形状:", c.shape)
else:
    print("CUDA 不可用，无法测试 GPU 计算")
