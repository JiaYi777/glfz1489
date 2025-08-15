import torch
import random
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from PIL import Image


def apply_rgb_jitter(img_tensor):
    """
    应用随机RGB抖动增强
    img_tensor: (C, H, W) 张量，值范围[0,1]
    返回: (C, H, W) 张量
    """
    transforms_list = []

    # 亮度调整 (范围[0.8, 1.2])
    def brightness(x):
        factor = torch.empty(1).uniform_(0.8, 1.2)
        return x * factor

    # 对比度调整 (范围[0.8, 1.2])
    def contrast(x):
        factor = torch.empty(1).uniform_(0.8, 1.2)
        mean = x.mean()
        return (x - mean) * factor + mean

    # 饱和度调整 (范围[0.8, 1.2])
    def saturation(x):
        factor = torch.empty(1).uniform_(0.8, 1.2)
        grayscale = x.mean(dim=0, keepdim=True)
        return grayscale * (1 - factor) + x * factor

    # 随机顺序应用变换
    transforms_list = [brightness, contrast, saturation]
    random.shuffle(transforms_list)

    jittered = img_tensor.clone()
    for transform in transforms_list:
        jittered = transform(jittered)

    return torch.clamp(jittered, 0, 1)


# 加载示例图像
def load_image(path):
    img = Image.open(path).convert('RGB')
    transform = transforms.Compose([
        # transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    return transform(img)


# 创建2x2图像网格
def plot_images(images, titles):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].permute(1, 2, 0).numpy())
        ax.set_title(titles[i])
        ax.axis('off')
    plt.tight_layout()
    plt.show()


# 主程序
if __name__ == "__main__":
    # 替换为你的图像路径
    original_img = load_image(
        r"D:\trainval\samples\CAM_BACK\n015-2018-07-24-11-13-19+0800__CAM_BACK__1532402133137525.jpg")  # 请准备一张测试图片

    # 生成4个不同的抖动版本
    images = []
    titles = []
    for i in range(4):
        jittered = apply_rgb_jitter(original_img)
        images.append(jittered)
        titles.append(f"Jittered #{i + 1}")

    # 插入原始图像作为第一个对比
    images.insert(0, original_img)
    titles.insert(0, "Original")

    # 显示结果 (原始+3个抖动版本)
    plot_images(images[:4], titles[:4])
