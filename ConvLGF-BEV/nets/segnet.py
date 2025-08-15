import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import random
from torchvision import transforms
sys.path.append("..")

import utils.geom
import utils.vox
import utils.misc
import utils.basic

from torchvision.models.resnet import resnet18
from efficientnet_pytorch import EfficientNet

EPS = 1e-4

from functools import partial


# 设置模型中所有 InstanceNorm 层的动量值（momentum），用于控制运行时均值和方差的更新速度
# 在训练过程中，InstanceNorm 层会维护每个 batch 的统计信息（均值、方差）。
# 这个动量参数决定了新 batch 统计信息对历史统计信息的覆盖程度
def set_bn_momentum(model, momentum=0.1):
    for m in model.modules():
        if isinstance(m, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
            m.momentum = momentum


# 实现一种上采样后拼接再卷积的操作。
# 先对输入张量进行双线性插值上采样，然后将其与另一个输入张量在通道维度拼接
# 最后通过一个两层卷积网络提取融合后的特征
class UpsamplingConcat(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()

        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_to_upsample, x):
        x_to_upsample = self.upsample(x_to_upsample)
        x_to_upsample = torch.cat([x, x_to_upsample], dim=1)
        return self.conv(x_to_upsample)


# 实现一种上采样后加法融合的操作。先对输入张量进行上采样和卷积，然后与另一个输入张量相加
class UpsamplingAdd(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.upsample_layer = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=False),
            nn.InstanceNorm2d(out_channels),
        )

    def forward(self, x, x_skip):
        x = self.upsample_layer(x)
        return x + x_skip


# 以上两个模块帮助模型从编码器中提取的低分辨率特征逐步恢复到原始图像尺寸


# 使用了一个轻量级 ResNet18 的前几层作为主干网络
# 并结合 UpsamplingAdd 模块实现多尺度上采样与跳跃连接融合
class Decoder(nn.Module):
    def __init__(self, in_channels, n_classes, predict_future_flow):
        super().__init__()

        backbone = resnet18(pretrained=False, zero_init_residual=True)
        self.first_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.predict_future_flow = predict_future_flow

        # Use Upsampling Module
        shared_out_channels = in_channels
        self.up3_skip = UpsamplingAdd(256, 128, scale_factor=2)
        self.up2_skip = UpsamplingAdd(128, 64, scale_factor=2)
        self.up1_skip = UpsamplingAdd(64, shared_out_channels, scale_factor=2)

        # Output BEV Feature Map
        self.feat_head = nn.Sequential(
            nn.Conv2d(shared_out_channels, shared_out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(shared_out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_out_channels, shared_out_channels, kernel_size=1, padding=0),
        )
        # Semantic Segmentation Head
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(shared_out_channels, shared_out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(shared_out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_out_channels, n_classes, kernel_size=1, padding=0),
        )
        # 实例偏移量
        self.instance_offset_head = nn.Sequential(
            nn.Conv2d(shared_out_channels, shared_out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(shared_out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_out_channels, 2, kernel_size=1, padding=0),
        )
        # 实例中心热力图
        self.instance_center_head = nn.Sequential(
            nn.Conv2d(shared_out_channels, shared_out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(shared_out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_out_channels, 1, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )
        # 实例未来运动方向
        if self.predict_future_flow:
            self.instance_future_head = nn.Sequential(
                nn.Conv2d(shared_out_channels, shared_out_channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(shared_out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(shared_out_channels, 2, kernel_size=1, padding=0),
            )

    def forward(self, x, bev_flip_indices=None):
        b, c, h, w = x.shape

        # (H, W)
        # 保留原始输入作为后续跳跃连接的来源之一
        skip_x = {'1': x}
        x = self.first_conv(x)
        x = self.bn1(x)
        x = self.relu(x)

        # (H/4, W/4)
        x = self.layer1(x)
        skip_x['2'] = x
        x = self.layer2(x)
        skip_x['3'] = x

        # (H/8, W/8)
        x = self.layer3(x)

        #  First upsample to (H/4, W/4)
        x = self.up3_skip(x, skip_x['3'])

        # Second upsample to (H/2, W/2)
        x = self.up2_skip(x, skip_x['2'])

        # Third upsample to (H, W)
        x = self.up1_skip(x, skip_x['1'])

        if bev_flip_indices is not None:
            bev_flip1_index, bev_flip2_index = bev_flip_indices
            x[bev_flip2_index] = torch.flip(x[bev_flip2_index], [-2])  # note [-2] instead of [-3], since Y is gone now
            x[bev_flip1_index] = torch.flip(x[bev_flip1_index], [-1])

        feat_output = self.feat_head(x)
        segmentation_output = self.segmentation_head(x)
        instance_center_output = self.instance_center_head(x)
        instance_offset_output = self.instance_offset_head(x)
        instance_future_output = self.instance_future_head(x) if self.predict_future_flow else None

        return {
            'raw_feat': x,
            'feat': feat_output.view(b, *feat_output.shape[1:]),
            'segmentation': segmentation_output.view(b, *segmentation_output.shape[1:]),
            'instance_center': instance_center_output.view(b, *instance_center_output.shape[1:]),
            'instance_offset': instance_offset_output.view(b, *instance_offset_output.shape[1:]),
            'instance_flow': instance_future_output.view(b, *instance_future_output.shape[1:])
            if instance_future_output is not None else None,
        }


import torchvision
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights


class Encoder_convnext(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C

        # Load pretrained ConvNeXt Tiny
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)

        self.backbone = nn.Sequential(
            model.features[0],  # Stem layer
            model.features[1],  # Block 0
            model.features[2],  # Block 1
            model.features[3],  # Block 2
        )
        self.stage4 = model.features[4]

        # Stage3 output is 192 channels; Stage4 output is 384 channels
        self.upsampling_layer = UpsamplingConcat(in_channels=192 + 384, out_channels=512)
        self.depth_layer = nn.Conv2d(512, self.C, kernel_size=1, padding=0)

    def forward(self, x):
        x1 = self.backbone(x)  # B x 192 x H/8 x W/8
        x2 = self.stage4(x1)  # B x 384 x H/8 x W/8
        x = self.upsampling_layer(x2, x1)  # B x 512 x H/8 x W/8
        x = self.depth_layer(x)  # B x C x H/8 x W/8
        return x


class Encoder_res101(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        resnet = torchvision.models.resnet101(pretrained=True)
        # 使用的是 ResNet 的前几层（去掉最后 4 个模块）
        self.backbone = nn.Sequential(*list(resnet.children())[:-4])
        # 更深的残差块，进一步提取高层语义信息
        self.layer3 = resnet.layer3
        # 输入通道：1536（来自 layer3 输出 + backbone 输出拼接）
        # 输出通道：512
        # 作用：将不同层级的特征进行拼接并卷积，提升表达能
        self.upsampling_layer = UpsamplingConcat(1536, 512)
        # 深度投影层，降维到latent_dim（C）
        self.depth_layer = nn.Conv2d(512, self.C, kernel_size=1, padding=0)

    def forward(self, x):
        x1 = self.backbone(x)  # B, 256, H/8, W/8
        x2 = self.layer3(x1)  # B, 1024, H/8, W/8
        x = self.upsampling_layer(x2, x1)  # B, 512, H/8, W/8
        x = self.depth_layer(x)  # B, C, H/8, W/8

        return x


class Encoder_res50(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        resnet = torchvision.models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-4])
        self.layer3 = resnet.layer3

        self.depth_layer = nn.Conv2d(512, self.C, kernel_size=1, padding=0)
        self.upsampling_layer = UpsamplingConcat(1536, 512)

    def forward(self, x):
        x1 = self.backbone(x)
        x2 = self.layer3(x1)
        x = self.upsampling_layer(x2, x1)
        x = self.depth_layer(x)

        return x


# 一个基于 EfficientNet 的图像特征编码器
class Encoder_eff(nn.Module):
    def __init__(self, C, version='b4'):
        super().__init__()
        self.C = C
        self.downsample = 8
        self.version = version

        if self.version == 'b0':
            self.backbone = EfficientNet.from_pretrained('efficientnet-b0')
        elif self.version == 'b4':
            self.backbone = EfficientNet.from_pretrained('efficientnet-b4')
        self.delete_unused_layers()

        if self.downsample == 16:
            if self.version == 'b0':
                upsampling_in_channels = 320 + 112
            elif self.version == 'b4':
                upsampling_in_channels = 448 + 160
            upsampling_out_channels = 512
        elif self.downsample == 8:
            if self.version == 'b0':
                upsampling_in_channels = 112 + 40
            elif self.version == 'b4':
                upsampling_in_channels = 160 + 56
            upsampling_out_channels = 128
        else:
            raise ValueError(f'Downsample factor {self.downsample} not handled.')

        self.upsampling_layer = UpsamplingConcat(upsampling_in_channels, upsampling_out_channels)
        self.depth_layer = nn.Conv2d(upsampling_out_channels, self.C, kernel_size=1, padding=0)

    def delete_unused_layers(self):
        indices_to_delete = []
        for idx in range(len(self.backbone._blocks)):
            if self.downsample == 8:
                if self.version == 'b0' and idx > 10:
                    indices_to_delete.append(idx)
                if self.version == 'b4' and idx > 21:
                    indices_to_delete.append(idx)

        for idx in reversed(indices_to_delete):
            del self.backbone._blocks[idx]

        del self.backbone._conv_head
        del self.backbone._bn1
        del self.backbone._avg_pooling
        del self.backbone._dropout
        del self.backbone._fc

    def get_features(self, x):
        # Adapted from https://github.com/lukemelas/EfficientNet-PyTorch/blob/master/efficientnet_pytorch/model.py#L231
        endpoints = dict()

        # Stem
        x = self.backbone._swish(self.backbone._bn0(self.backbone._conv_stem(x)))
        prev_x = x

        # Blocks
        for idx, block in enumerate(self.backbone._blocks):
            drop_connect_rate = self.backbone._global_params.drop_connect_rate
            if drop_connect_rate:
                drop_connect_rate *= float(idx) / len(self.backbone._blocks)
            x = block(x, drop_connect_rate=drop_connect_rate)
            if prev_x.size(2) > x.size(2):
                endpoints['reduction_{}'.format(len(endpoints) + 1)] = prev_x
            prev_x = x

            if self.downsample == 8:
                if self.version == 'b0' and idx == 10:
                    break
                if self.version == 'b4' and idx == 21:
                    break

        # Head
        endpoints['reduction_{}'.format(len(endpoints) + 1)] = x

        if self.downsample == 16:
            input_1, input_2 = endpoints['reduction_5'], endpoints['reduction_4']
        elif self.downsample == 8:
            input_1, input_2 = endpoints['reduction_4'], endpoints['reduction_3']
        # print('input_1', input_1.shape)
        # print('input_2', input_2.shape)
        x = self.upsampling_layer(input_1, input_2)
        # print('x', x.shape)
        return x

    def forward(self, x):
        x = self.get_features(x)  # get feature vector
        x = self.depth_layer(x)  # feature and depth head
        return x

# ====================================================================

class MemoryEfficientCrossAttentionFusion(nn.Module):
    """
    内存高效的交叉注意力模块。
    通过下采样 Key 和 Value 来降低计算和内存复杂度。
    """

    def __init__(self, cam_channels, lidar_channels, embed_dim, n_heads=8, downsample_factor=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.downsample_factor = downsample_factor

        # 1. 投影层
        self.cam_proj = nn.Conv2d(cam_channels, embed_dim, kernel_size=1, padding=0, bias=False)
        self.lidar_proj = nn.Conv2d(lidar_channels, embed_dim, kernel_size=1, padding=0, bias=False)

        # 2. 下采样层 (用于Key和Value)
        # 使用平均池化来降低分辨率，这是一种简单有效且无参数的方法
        self.downsampler = nn.AvgPool2d(kernel_size=downsample_factor, stride=downsample_factor)

        # 将 lidar_proj 和 downsampler 合并成一个步长卷积
        self.key_val_proj_downsampler = nn.Conv2d(
            lidar_channels,
            embed_dim,
            kernel_size=downsample_factor,
            stride=downsample_factor,
            padding=0,
            bias=False
        )

        # 3. 多头交叉注意力层
        self.attention = nn.MultiheadAttention(embed_dim, n_heads, batch_first=False)

        # 4. FFN 和归一化层 (保持不变)
        self.output_ffn = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim * 2, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(embed_dim * 2),
            nn.GELU(),
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, padding=0, bias=False),
        )
        self.norm1 = nn.BatchNorm2d(embed_dim)
        self.norm2 = nn.BatchNorm2d(embed_dim)

    def forward(self, cam_feat, lidar_feat):
        B, _, H, W = cam_feat.shape

        # 1. 投影到 embed_dim
        # Query 保持高分辨率
        query = self.cam_proj(cam_feat)  # (B, embed_dim, H, W) -> (B, D, 200, 200)

        # # Key 和 Value 先投影，然后下采样
        # key_val = self.lidar_proj(lidar_feat)  # (B, embed_dim, H, W)
        # key_val = self.downsampler(key_val)  # (B, embed_dim, H/d, W/d) -> (B, D, 25, 25)
        key_val = self.key_val_proj_downsampler(lidar_feat)

        residual_query = query

        # 2. 准备输入到 MultiheadAttention
        # Query: 高分辨率, SeqLen = H*W
        query = query.flatten(2).permute(2, 0, 1)  # (40000, B, D)

        # Key, Value: 低分辨率, SeqLen = (H/d)*(W/d)
        key = key_val.flatten(2).permute(2, 0, 1)  # (625, B, D)
        value = key_val.flatten(2).permute(2, 0, 1)  # (625, B, D)

        # 3. 执行交叉注意力
        # 输出的 attended_feat 的序列长度将与 Query 相同
        # Attn Matrix Shape: (B*n_heads, 40000, 625) -> 非常小！
        attended_feat, _ = self.attention(query, key, value)

        # 4. 转换回图像格式并进行后续处理 (保持不变)
        attended_feat = attended_feat.permute(1, 2, 0).reshape(B, self.embed_dim, H, W)
        fused_feat = self.norm1(attended_feat + residual_query)
        fused_feat = self.norm2(fused_feat + self.output_ffn(fused_feat))

        return fused_feat

# ====================================================================
# Squeeze-and-Excitation Layer 辅助模块
# ====================================================================
class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# ====================================================================
# 新提出的方法：非对称引导融合 (Asymmetric Guided Fusion - AGF)
# ====================================================================
class AsymmetricGuidedFusion(nn.Module):
    def __init__(self, cam_channels, lidar_channels, output_channels, reduction=16):
        super(AsymmetricGuidedFusion, self).__init__()

        mid_channels = output_channels // 2
        self.cam_encoder = nn.Sequential(
            nn.Conv2d(cam_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.lidar_encoder = nn.Sequential(
            nn.Conv2d(lidar_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.spatial_gate = nn.Sequential(  # Attention Gate By LiDAR
            nn.Conv2d(mid_channels, 1, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid()
        )
        fusion_channels = mid_channels * 2
        self.channel_gate = SELayer(fusion_channels, reduction)  # Use SE Attention
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(fusion_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=1, padding=0, bias=False)
        )

    def forward(self, cam_feat, lidar_feat):
        cam_encoded = self.cam_encoder(cam_feat)
        lidar_encoded = self.lidar_encoder(lidar_feat)
        gate = self.spatial_gate(lidar_encoded)  # Shape: (B, 1, H, W)
        fused_features = torch.cat([cam_encoded, lidar_encoded], dim=1)
        fused_features = self.channel_gate(fused_features)  # Apply channel attention and then apply spatial attention
        fused_features = fused_features * gate
        output = self.fusion_conv(fused_features)
        return output

class Segnet(nn.Module):
    def __init__(self, Z, Y, X, vox_util=None,
                 use_radar=False,
                 use_lidar=False,
                 use_metaradar=False,
                 do_rgbcompress=True,
                 rand_flip=False,
                 latent_dim=128,  # 特征维度C
                 encoder_type="res101",
                 fusion_type="attention",
                 do_rgb_jitter=True):
        super(Segnet, self).__init__()
        assert (encoder_type in ["convnext", "res101", "res50", "effb0", "effb4"])

        self.Z, self.Y, self.X = Z, Y, X  # 200,8,200
        self.use_radar = use_radar
        self.use_lidar = use_lidar
        self.use_metaradar = use_metaradar
        self.do_rgbcompress = do_rgbcompress
        self.rand_flip = rand_flip
        self.latent_dim = latent_dim
        self.encoder_type = encoder_type
        self.fusion_type = fusion_type
        self.do_rgb_jitter = do_rgb_jitter

        # 标准 ImageNet 归一化参数，用于标准化输入图像
        self.mean = torch.as_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1).float().cuda()
        self.std = torch.as_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1).float().cuda()

        # Encoder
        self.feat2d_dim = feat2d_dim = latent_dim
        if encoder_type == "res101":
            self.encoder = Encoder_res101(feat2d_dim)
        elif encoder_type == "convnext":
            self.encoder = Encoder_convnext(feat2d_dim)
        elif encoder_type == "res50":
            self.encoder = Encoder_res50(feat2d_dim)
        elif encoder_type == "effb0":
            self.encoder = Encoder_eff(feat2d_dim, version='b0')
        else:
            # effb4
            self.encoder = Encoder_eff(feat2d_dim, version='b4')

        # BEV compressor，融合多模态特征
        if self.use_radar:
            if self.use_metaradar:
                if self.fusion_type == "cat":
                    self.bev_compressor = nn.Sequential(
                        nn.Conv2d(feat2d_dim * Y + 16 * Y, feat2d_dim, kernel_size=3, padding=1, stride=1, bias=False),
                        nn.InstanceNorm2d(latent_dim),
                        nn.GELU(),
                    )
                if self.fusion_type == "attention":
                    cam_bev_channels = self.feat2d_dim * Y
                    radar_bev_channels = 16 * Y
                    # self.bev_fusion = CrossAttentionFusion(
                    #     cam_channels=cam_bev_channels,
                    #     lidar_channels=radar_bev_channels,
                    #     embed_dim=latent_dim
                    # )
                    self.bev_fusion = MemoryEfficientCrossAttentionFusion(
                        cam_channels=cam_bev_channels,
                        lidar_channels=radar_bev_channels,
                        embed_dim=latent_dim,
                        downsample_factor=8  # 下采样8倍，200x200 -> 25x25，可以根据需要调整
                    )
            else:
                self.bev_compressor = nn.Sequential(
                    nn.Conv2d(feat2d_dim * Y + 1, feat2d_dim, kernel_size=3, padding=1, stride=1, bias=False),
                    nn.InstanceNorm2d(latent_dim),
                    nn.GELU(),
                )
        elif self.use_lidar:
            if self.fusion_type == "cat":
                self.bev_compressor = nn.Sequential(
                    nn.Conv2d(feat2d_dim * Y + Y, feat2d_dim, kernel_size=3, padding=1, stride=1, bias=False),
                    nn.InstanceNorm2d(latent_dim),
                    nn.GELU(),
                )
            if self.fusion_type == "attention":
                cam_bev_channels = self.feat2d_dim * Y
                lidar_bev_channels = Y  # LiDAR 特征通道数
                self.bev_fusion = MemoryEfficientCrossAttentionFusion(
                    cam_channels=cam_bev_channels,
                    lidar_channels=lidar_bev_channels,  # 支持 LiDAR 的交叉注意力
                    embed_dim=latent_dim,
                    downsample_factor=8
                )
            if self.fusion_type == "agf":
                cam_bev_channels = self.feat2d_dim * Y
                lidar_bev_channels = Y
                self.bev_fusion_module = AsymmetricGuidedFusion(
                    cam_channels=cam_bev_channels,
                    lidar_channels=lidar_bev_channels,
                    output_channels=latent_dim
                )
        else:
            if self.do_rgbcompress:
                self.bev_compressor = nn.Sequential(
                    nn.Conv2d(feat2d_dim * Y, feat2d_dim, kernel_size=3, padding=1, stride=1, bias=False),
                    nn.InstanceNorm2d(latent_dim),
                    nn.GELU(),
                )
            else:
                # use simple sum
                pass

        # Decoder
        self.decoder = Decoder(
            in_channels=latent_dim,
            n_classes=1,
            predict_future_flow=False
        )

        # Weights用于动态调整不同任务的损失权重
        self.ce_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.center_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.offset_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)

        # 坐标变换工具，用于将图像特征反投影到3D空间
        if vox_util is not None:
            self.xyz_memA = utils.basic.gridcloud3d(1, Z, Y, X, norm=False)  # 生成体素网格1, Z*Y*X, 3
            self.xyz_camA = vox_util.Mem2Ref(self.xyz_memA, Z, Y, X, assert_cube=False)  # 生成相机实际坐标系1, Z*Y*X, 3
        else:
            self.xyz_camA = None

    def _apply_rgb_jitter(self, rgb_imgs):
        """
        在 [0, 1] 范围内的RGB图像上应用色彩抖动。
        rgb_imgs: (B*S, C, H, W) 张量
        """
        # 1. 定义抖动函数列表
        transforms = []
        # 亮度调整: img * factor
        brightness_factor = 0.2

        def apply_brightness(img):
            factor = torch.empty(img.size(0), 1, 1, 1, device=img.device).uniform_(1 - brightness_factor,
                                                                                   1 + brightness_factor)
            return img * factor

        transforms.append(apply_brightness)

        # 对比度调整: (img - mean) * factor + mean
        contrast_factor = 0.2

        def apply_contrast(img):
            factor = torch.empty(img.size(0), 1, 1, 1, device=img.device).uniform_(1 - contrast_factor,
                                                                                   1 + contrast_factor)
            mean = torch.mean(img, dim=[1, 2, 3], keepdim=True)
            return (img - mean) * factor + mean

        transforms.append(apply_contrast)

        # 饱和度调整: gs * (1 - factor) + img * factor
        saturation_factor = 0.2

        def apply_saturation(img):
            factor = torch.empty(img.size(0), 1, 1, 1, device=img.device).uniform_(1 - saturation_factor,
                                                                                   1 + saturation_factor)
            gs = img.mean(dim=1, keepdim=True)
            return gs * (1 - factor) + img * factor

        transforms.append(apply_saturation)

        # 2. 随机打乱应用顺序
        random.shuffle(transforms)

        # 3. 依次应用抖动
        jittered_img = rgb_imgs
        for t in transforms:
            jittered_img = t(jittered_img)

        # 4. 裁剪到有效范围 [0, 1]
        return torch.clamp(jittered_img, 0.0, 1.0)

    def forward(self, rgb_camXs, pix_T_cams, cam0_T_camXs, vox_util, rad_occ_mem0=None):
        '''
        B = batch size, S = number of cameras, C = 3, H = img height, W = img width
        rgb_camXs: (B,S,C,H,W) 多个相机的RGB图像
        pix_T_cams: (B,S,4,4) 相机内参矩阵
        cam0_T_camXs: (B,S,4,4) 相机位姿变换
        vox_util: vox util object 用于坐标转换
        rad_occ_mem0: 雷达占据图
            - None when use_radar = False, use_lidar = False
            - (B, 1, Z, Y, X) when use_radar = True, use_metaradar = False
            - (B, 16, Z, Y, X) when use_radar = True, use_metaradar = True
            - (B, 1, Z, Y, X) when use_lidar = True
        '''
        B, S, C, H, W = rgb_camXs.shape
        assert (C == 3)
        # reshape tensors
        # 将 [B, S, ...] 张量合并成 [B*S, ...] 便于批量处理
        __p = lambda x: utils.basic.pack_seqdim(x, B)
        __u = lambda x: utils.basic.unpack_seqdim(x, B)
        rgb_camXs_ = __p(rgb_camXs)
        pix_T_cams_ = __p(pix_T_cams)
        cam0_T_camXs_ = __p(cam0_T_camXs)
        camXs_T_cam0_ = utils.geom.safe_inverse(cam0_T_camXs_)

        # 检查是否在训练模式下，并且开关已打开
        if self.training and self.do_rgb_jitter:
            # 传入的 rgb_camXs_ 范围是 [-0.5, 0.5]，先转回 [0, 1]
            rgb_camXs_01 = rgb_camXs_ + 0.5
            # 应用抖动
            rgb_camXs_01_jittered = self._apply_rgb_jitter(rgb_camXs_01)
            # 转回 [-0.5, 0.5] 范围以适应后续的归一化
            rgb_camXs_ = rgb_camXs_01_jittered - 0.5

        # rgb图像归一化
        device = rgb_camXs_.device
        rgb_camXs_ = (rgb_camXs_ + 0.5 - self.mean.to(device)) / self.std.to(device)
        if self.rand_flip:
            B0, _, _, _ = rgb_camXs_.shape
            self.rgb_flip_index = np.random.choice([0, 1], B0).astype(bool)
            rgb_camXs_[self.rgb_flip_index] = torch.flip(rgb_camXs_[self.rgb_flip_index], [-1])

        # 提取每个相机的RGB图像特征然后应用随机旋转
        feat_camXs_ = self.encoder(rgb_camXs_)  # B*S, C, H/8, W/8
        if self.rand_flip:
            feat_camXs_[self.rgb_flip_index] = torch.flip(feat_camXs_[self.rgb_flip_index], [-1])
        _, C, Hf, Wf = feat_camXs_.shape

        sy = Hf / float(H)  # 用于调整内参矩阵的缩放因子
        sx = Wf / float(W)
        Z, Y, X = self.Z, self.Y, self.X

        # 将图像特征反投影到 3D 空间（Mem 表示 memory 空间）
        # 对原始内参矩阵进行了缩放，以适配特征图的分辨率
        featpix_T_cams_ = utils.geom.scale_intrinsics(pix_T_cams_, sx, sy)
        # self.xyz_camA: 是在初始化时通过 utils.basic.gridcloud3d 创建的一个网格点云，形状为 (1, Z*Y*X, 3)。
        # 在推理过程中，它会被复制成 (B*S, Z*Y*X, 3)，对应每个视角的 BEV 实际采样点
        if self.xyz_camA is not None:
            xyz_camA = self.xyz_camA.to(feat_camXs_.device).repeat(B * S, 1, 1)
        else:
            xyz_camA = None
        feat_mems_ = vox_util.unproject_image_to_mem(  # B*S, C, Z, Y, X
            feat_camXs_,
            utils.basic.matmul2(featpix_T_cams_, camXs_T_cam0_),  # 相机内外参组合后的变换矩阵，用于将像素坐标映射到 BEV 坐标
            camXs_T_cam0_, Z, Y, X,
            xyz_camA=xyz_camA)
        feat_mems = __u(feat_mems_)  # B, S, C, Z, Y, X

        # 对所有视角做 masked mean pooling 得到最终 BEV 特征
        mask_mems = (torch.abs(feat_mems) > 0).float()
        feat_mem = utils.basic.reduce_masked_mean(feat_mems, mask_mems, dim=1)  # B, C, Z, Y, X

        # 数据增强
        if self.rand_flip:
            self.bev_flip1_index = np.random.choice([0, 1], B).astype(bool)
            self.bev_flip2_index = np.random.choice([0, 1], B).astype(bool)
            feat_mem[self.bev_flip1_index] = torch.flip(feat_mem[self.bev_flip1_index], [-1])
            feat_mem[self.bev_flip2_index] = torch.flip(feat_mem[self.bev_flip2_index], [-3])

            if rad_occ_mem0 is not None:
                rad_occ_mem0[self.bev_flip1_index] = torch.flip(rad_occ_mem0[self.bev_flip1_index], [-1])
                rad_occ_mem0[self.bev_flip2_index] = torch.flip(rad_occ_mem0[self.bev_flip2_index], [-3])

        # 多模态特征融合
        if self.use_radar:
            assert (rad_occ_mem0 is not None)
            if not self.use_metaradar:
                feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Y, Z, X)
                rad_bev = torch.sum(rad_occ_mem0, 3).clamp(0, 1)  # squish the vertical dim
                feat_bev_ = torch.cat([feat_bev_, rad_bev], dim=1)
                feat_bev = self.bev_compressor(feat_bev_)
            else:
                if self.fusion_type == "cat":
                    feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Y, Z, X)
                    rad_bev_ = rad_occ_mem0.permute(0, 1, 3, 2, 4).reshape(B, 16 * Y, Z, X)
                    feat_bev_ = torch.cat([feat_bev_, rad_bev_], dim=1)
                    feat_bev = self.bev_compressor(feat_bev_)
                if self.fusion_type == "attention":
                    feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Y, Z, X)
                    rad_bev_ = rad_occ_mem0.permute(0, 1, 3, 2, 4).reshape(B, 16 * Y, Z, X)
                    feat_bev = self.bev_fusion(feat_bev_, rad_bev_)
        elif self.use_lidar:
            if self.fusion_type == "cat":
                assert (rad_occ_mem0 is not None)
                feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Y, Z, X)
                rad_bev_ = rad_occ_mem0.permute(0, 1, 3, 2, 4).reshape(B, Y, Z, X)
                feat_bev_ = torch.cat([feat_bev_, rad_bev_], dim=1)
                feat_bev = self.bev_compressor(feat_bev_)
            if self.fusion_type == "attention":
                feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Y, Z, X)
                lidar_bev_ = rad_occ_mem0.permute(0, 1, 3, 2, 4).reshape(B, Y, Z, X)
                feat_bev = self.bev_fusion(feat_bev_, lidar_bev_)
            if self.fusion_type == "agf":
                feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Y, Z, X)
                lidar_bev_ = rad_occ_mem0.permute(0, 1, 3, 2, 4).reshape(B, Y, Z, X)
                # 调用新的融合模块
                feat_bev = self.bev_fusion_module(feat_bev_, lidar_bev_)
        else:  # rgb only
            if self.do_rgbcompress:
                feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Y, Z, X)
                feat_bev = self.bev_compressor(feat_bev_)
            else:
                feat_bev = torch.sum(feat_mem, dim=3)

        # bev decoder
        out_dict = self.decoder(feat_bev, (self.bev_flip1_index, self.bev_flip2_index) if self.rand_flip else None)

        raw_e = out_dict['raw_feat']
        feat_e = out_dict['feat']
        seg_e = out_dict['segmentation']
        center_e = out_dict['instance_center']
        offset_e = out_dict['instance_offset']

        return raw_e, feat_e, seg_e, center_e, offset_e
