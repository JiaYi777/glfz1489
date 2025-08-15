import os
import time
import argparse
import numpy as np
import saverloader
from fire import Fire
from nets.segnet import Segnet
import utils.misc
import utils.improc
import utils.vox
import random
import nuscenesdataset
import torch
import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tensorboardX import SummaryWriter
import torch.nn.functional as F
from torchvision import transforms

random.seed(125)
np.random.seed(125)

# the scene centroid is defined wrt a reference camera,
# which is usually random
scene_centroid_x = 0.0
scene_centroid_y = 1.0  # down 1 meter
scene_centroid_z = 0.0

# 将上述中心点转换为 NumPy 数组并 reshape 成 (1, 3) 的形式
# 然后将其转换为 PyTorch 张量供模型使用
scene_centroid_py = np.array([scene_centroid_x,
                              scene_centroid_y,
                              scene_centroid_z]).reshape([1, 3])
scene_centroid = torch.from_numpy(scene_centroid_py).float()

# 定义体素网格的空间边界范围（现实世界的三维度量范围）
XMIN, XMAX = -50, 50
ZMIN, ZMAX = -50, 50
YMIN, YMAX = -5, 5
bounds = (XMIN, XMAX, YMIN, YMAX, ZMIN, ZMAX)

# 定义分辨率
Z, Y, X = 200, 8, 200


# 控制哪些部分需要进行参数更新（训练）
def requires_grad(parameters, flag=True):
    for p in parameters:
        p.requires_grad = flag


# 创建一个 AdamW 优化器 和对应的 OneCycleLR 学习率调度器
def fetch_optimizer(lr, wdecay, epsilon, num_steps, params):
    """ Create the optimizer and learning rate scheduler """
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wdecay, eps=epsilon)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, num_steps + 100,
                                                    pct_start=0.05, cycle_momentum=False, anneal_strategy='linear')

    return optimizer, scheduler


# 二分类交叉熵损失函数，适用于像素级分类任务（如 BEV 分割预测）
# pos_weight正样本权重，用于处理类别不平衡问题
# 常用于 BEV 语义分割头输出的置信度图 的监督训练
class SimpleLoss(torch.nn.Module):
    def __init__(self, pos_weight):
        super(SimpleLoss, self).__init__()
        self.loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([pos_weight]), reduction='none')

    def forward(self, ypred, ytgt, valid):
        loss = self.loss_fn(ypred, ytgt)
        loss = utils.basic.reduce_masked_mean(loss, valid)  # 对有效区域求平均损失
        return loss


# 平衡的均方误差损失函数，对正负样本分别计算 MSE 并取平均，避免因样本数量差异导致的偏差
# gt: 真实标签（ground truth）
# 常用于 BEV 中心点偏移量（offset） 或中心点热力图（center map） 的监督训练
def balanced_mse_loss(pred, gt, valid=None):
    # 构造正样本掩码 pos_mask（gt > 0.5）和负样本掩码 neg_mask（gt < 0.5）
    pos_mask = gt.gt(0.5).float()
    neg_mask = gt.lt(0.5).float()
    if valid is None:
        valid = torch.ones_like(pos_mask)
    mse_loss = F.mse_loss(pred, gt, reduction='none')
    pos_loss = utils.basic.reduce_masked_mean(mse_loss, pos_mask * valid)
    neg_loss = utils.basic.reduce_masked_mean(mse_loss, neg_mask * valid)
    loss = (pos_loss + neg_loss) * 0.5
    return loss


# 一个封装好的训练函数，用于：
# 接收一个 batch 的输入数据 d
# 前向传播得到模型输出
# 计算多个任务的损失（分类、中心点、偏移量）
# 返回总损失和评估指标（如 IoU）
# sw:用于TensorBoard可视化
def run_model(model, loss_fn, d, device='cuda:0', sw=None):
    metrics = {}
    total_loss = torch.tensor(0.0, requires_grad=True).to(device)

    # 解包输入数据
    imgs, rots, trans, intrins, pts0, extra0, pts, extra, lrtlist_velo, vislist, tidlist, scorelist, seg_bev_g, valid_bev_g, center_bev_g, offset_bev_g, radar_data, egopose = d

    B0, T, S, C, H, W = imgs.shape
    assert (T == 1)

    # eliminate the time dimension（因为仅使用单帧数据seqlen=1）
    imgs = imgs[:, 0]
    rots = rots[:, 0]
    trans = trans[:, 0]
    intrins = intrins[:, 0]
    pts0 = pts0[:, 0]
    extra0 = extra0[:, 0]
    pts = pts[:, 0]
    extra = extra[:, 0]
    lrtlist_velo = lrtlist_velo[:, 0]
    vislist = vislist[:, 0]
    tidlist = tidlist[:, 0]
    scorelist = scorelist[:, 0]
    seg_bev_g = seg_bev_g[:, 0]
    valid_bev_g = valid_bev_g[:, 0]
    center_bev_g = center_bev_g[:, 0]
    offset_bev_g = offset_bev_g[:, 0]
    radar_data = radar_data[:, 0]
    egopose = egopose[:, 0]

    origin_T_velo0t = egopose.to(device)  # B,T,4,4
    lrtlist_velo = lrtlist_velo.to(device)
    scorelist = scorelist.to(device)

    rgb_camXs = imgs.float().to(device)
    rgb_camXs = rgb_camXs - 0.5  # go to -0.5, 0.5


    seg_bev_g = seg_bev_g.to(device)
    valid_bev_g = valid_bev_g.to(device)
    center_bev_g = center_bev_g.to(device)
    offset_bev_g = offset_bev_g.to(device)

    # 将点云转换为 (B, D, N) 格式（PyTorch Conv3D 需要这种格式）
    xyz_velo0 = pts.to(device).permute(0, 2, 1)
    rad_data = radar_data.to(device).permute(0, 2, 1)  # B, R, 19
    xyz_rad = rad_data[:, :, :3]
    meta_rad = rad_data[:, :, 3:]

    B, S, C, H, W = rgb_camXs.shape
    B, V, D = xyz_velo0.shape

    # 临时压缩或恢复批次维度，便于批量操作（例如合并相机参数）
    __p = lambda x: utils.basic.pack_seqdim(x, B)
    __u = lambda x: utils.basic.unpack_seqdim(x, B)

    mag = torch.norm(xyz_velo0, dim=2)
    xyz_velo0 = xyz_velo0[:, mag[0] > 1]
    xyz_velo0_bak = xyz_velo0.clone()

    # 提取相机内参 pix_T_cams
    intrins_ = __p(intrins)
    pix_T_cams_ = utils.geom.merge_intrinsics(*utils.geom.split_intrinsics(intrins_)).to(device)
    pix_T_cams = __u(pix_T_cams_)

    # 构建相机到激光雷达坐标的变换矩阵 cams_T_velo
    velo_T_cams = utils.geom.merge_rtlist(rots, trans).to(device)
    cams_T_velo = __u(utils.geom.safe_inverse(__p(velo_T_cams)))

    cam0_T_camXs = utils.geom.get_camM_T_camXs(velo_T_cams, ind=0)
    camXs_T_cam0 = __u(utils.geom.safe_inverse(__p(cam0_T_camXs)))
    cam0_T_camXs_ = __p(cam0_T_camXs)
    camXs_T_cam0_ = __p(camXs_T_cam0)

    # 使用变换矩阵将 LiDAR 和 Radar 点云投影到主相机坐标系下（cam0）
    xyz_cam0 = utils.geom.apply_4x4(cams_T_velo[:, 0], xyz_velo0)
    rad_xyz_cam0 = utils.geom.apply_4x4(cams_T_velo[:, 0], xyz_rad)

    lrtlist_cam0 = utils.geom.apply_4x4_to_lrtlist(cams_T_velo[:, 0], lrtlist_velo)

    vox_util = utils.vox.Vox_util(
        Z, Y, X,
        scene_centroid=scene_centroid.to(device),
        bounds=bounds,
        assert_cube=False)

    V = xyz_velo0.shape[1]

    # 使用 voxelize_xyz 将点云映射到体素网格中
    # 如果使用雷达+特征，则调用 voxelize_xyz_and_feats
    occ_mem0 = vox_util.voxelize_xyz(xyz_cam0, Z, Y, X, assert_cube=False)
    rad_occ_mem0 = vox_util.voxelize_xyz(rad_xyz_cam0, Z, Y, X, assert_cube=False)
    metarad_occ_mem0 = vox_util.voxelize_xyz_and_feats(rad_xyz_cam0, meta_rad, Z, Y, X, assert_cube=False)

    # 根据配置决定是否使用雷达、LiDAR 或元雷达数据作为输入
    if not (model.module.use_radar or model.module.use_lidar):
        in_occ_mem0 = None
    elif model.module.use_lidar:
        assert (model.module.use_radar == False)  # either lidar or radar, not both
        assert (model.module.use_metaradar == False)  # either lidar or radar, not both
        in_occ_mem0 = occ_mem0
    elif model.module.use_radar and model.module.use_metaradar:
        in_occ_mem0 = metarad_occ_mem0
    elif model.module.use_radar:
        in_occ_mem0 = rad_occ_mem0
    elif model.module.use_metaradar:
        assert (False)  # cannot use_metaradar without use_radar

    cam0_T_camXs = cam0_T_camXs

    lrtlist_cam0_g = lrtlist_cam0

    # 调用 Segnet 模型进行前向推理
    # 输出包括：
    # seg_bev_e: BEV 语义分割预测
    # center_bev_e: 中心点热力图预测
    # offset_bev_e: 中心偏移量预测
    _, feat_bev_e, seg_bev_e, center_bev_e, offset_bev_e = model(
        rgb_camXs=rgb_camXs,
        pix_T_cams=pix_T_cams,
        cam0_T_camXs=cam0_T_camXs,
        vox_util=vox_util,
        rad_occ_mem0=in_occ_mem0)

    # 使用 SimpleLoss 进行二分类交叉熵损失计算
    # 使用 balanced_mse_loss，对前景和背景分别计算 MSE
    # L1 Loss + mask 加权平均，计算偏移量损失
    ce_loss = loss_fn(seg_bev_e, seg_bev_g, valid_bev_g)
    center_loss = balanced_mse_loss(center_bev_e, center_bev_g)
    offset_loss = torch.abs(offset_bev_e - offset_bev_g).sum(dim=1, keepdim=True)
    offset_loss = utils.basic.reduce_masked_mean(offset_loss, seg_bev_g * valid_bev_g)

    # 这是论文《Multi-task learning using uncertainty to weigh losses for scene geometry and semantics》中提出的方法
    # 通过可学习权重自动平衡多任务损失
    ce_factor = 1 / torch.exp(model.module.ce_weight)
    ce_loss = 10.0 * ce_loss * ce_factor
    ce_uncertainty_loss = 0.5 * model.module.ce_weight

    center_factor = 1 / (2 * torch.exp(model.module.center_weight))
    center_loss = center_factor * center_loss
    center_uncertainty_loss = 0.5 * model.module.center_weight

    offset_factor = 1 / (2 * torch.exp(model.module.offset_weight))
    offset_loss = offset_factor * offset_loss
    offset_uncertainty_loss = 0.5 * model.module.offset_weight

    total_loss += ce_loss
    total_loss += center_loss
    total_loss += offset_loss
    total_loss += ce_uncertainty_loss
    total_loss += center_uncertainty_loss
    total_loss += offset_uncertainty_loss

    # 使用 sigmoid + round 得到二值化分割结果
    # 计算预测与真实之间的 IoU并记录其他信息
    seg_bev_e_round = torch.sigmoid(seg_bev_e).round()
    intersection = (seg_bev_e_round * seg_bev_g * valid_bev_g).sum(dim=[1, 2, 3])
    union = ((seg_bev_e_round + seg_bev_g) * valid_bev_g).clamp(0, 1).sum(dim=[1, 2, 3])
    iou = (intersection / (1e-4 + union)).mean()

    metrics['ce_loss'] = ce_loss.item()
    metrics['center_loss'] = center_loss.item()
    metrics['offset_loss'] = offset_loss.item()
    metrics['ce_weight'] = model.module.ce_weight.item()
    metrics['center_weight'] = model.module.center_weight.item()
    metrics['offset_weight'] = model.module.offset_weight.item()
    metrics['iou'] = iou.item()

    # TensorBoard 可视化
    if sw is not None and sw.save_this:
        if model.module.use_radar or model.module.use_lidar:
            sw.summ_occ('0_inputs/rad_occ_mem0', rad_occ_mem0)
        sw.summ_occ('0_inputs/occ_mem0', occ_mem0)
        sw.summ_rgb('0_inputs/rgb_camXs', torch.cat(rgb_camXs[0:1].unbind(1), dim=-1))

        sw.summ_oned('2_outputs/feat_bev_e', torch.mean(feat_bev_e, dim=1, keepdim=True))
        # sw.summ_oned('2_outputs/feat_bev_e', torch.max(feat_bev_e, dim=1, keepdim=True)[0])

        sw.summ_oned('2_outputs/seg_bev_g', seg_bev_g * (0.5 + valid_bev_g * 0.5), norm=False)
        sw.summ_oned('2_outputs/valid_bev_g', valid_bev_g, norm=False)
        sw.summ_oned('2_outputs/seg_bev_e', torch.sigmoid(seg_bev_e).round(), norm=False, frame_id=iou.item())
        sw.summ_oned('2_outputs/seg_bev_e_soft', torch.sigmoid(seg_bev_e), norm=False)

        sw.summ_oned('2_outputs/center_bev_g', center_bev_g, norm=False)
        sw.summ_oned('2_outputs/center_bev_e', center_bev_e, norm=False)

        sw.summ_flow('2_outputs/offset_bev_e', offset_bev_e, clip=10)
        sw.summ_flow('2_outputs/offset_bev_g', offset_bev_g, clip=10)

    # total_loss: 最终的加权总损失
    # metrics: 包含各子项损失和 IoU 的字典
    return total_loss, metrics

# 一个完整的 BEV 感知模型（如 SimpleBEV）的训练入口，主要功能包括：
# 配置训练超参数
# 构建训练和验证数据集
# 初始化模型、损失函数、优化器
# 加载预训练权重（可选）
# 训练模型并定期验证
# 保存 checkpoint 和 TensorBoard 日志
# 输出训练信息到控制台
def main(
        exp_name='convnext_lgf_jitter',
        max_iters=15000,
        log_freq=50,
        shuffle=True,
        dset='trainval',
        do_val=True,
        val_freq=2500,
        save_freq=2500,
        batch_size=2,
        grad_acc=5,
        lr=5e-4,
        use_scheduler=True,
        weight_decay=1e-2,
        nworkers=8,
        data_dir='D:/',
        log_dir='logs_nuscenes',
        ckpt_dir='checkpoints',
        keep_latest=3,
        init_dir='',
        ignore_load=None,
        load_step=False,
        load_optimizer=False,
        res_scale=1,
        rand_flip=True,
        rand_crop_and_resize=True,
        ncams=6,
        nsweeps=5,
        encoder_type='convnext',
        fusion_type="lgf",
        do_rgb_jitter=True,
        use_radar=False,
        use_radar_filters=False,
        use_lidar=True,
        use_metaradar=False,
        do_rgbcompress=True,
        do_shuffle_cams=True,
        device_ids=[0],
):
    B = batch_size
    assert (B % len(device_ids) == 0)  # batch size must be divisible by number of gpus
    if grad_acc > 1:
        print('effective batch size:', B * grad_acc)
    device = 'cuda:%d' % device_ids[0]

    # 构造模型名称和日志路径
    # 自动生成唯一实验名，格式如：2x5_3e-4s_ori_14_23_10
    model_name = "%d" % B
    if grad_acc > 1:
        model_name += "x%d" % grad_acc
    lrn = "%.1e" % lr  # e.g., 5.0e-04
    lrn = lrn[0] + lrn[3:5] + lrn[-1]  # e.g., 5e-4
    model_name += "_%s" % lrn
    if use_scheduler:
        model_name += "s"
    model_name += "_%s" % exp_name
    import datetime
    model_date = datetime.datetime.now().strftime('%H_%M_%S')
    model_name = model_name + '_' + model_date
    print('model_name', model_name)

    # set up ckpt and logging 
    ckpt_dir = os.path.join(ckpt_dir, model_name)
    writer_t = SummaryWriter(os.path.join(log_dir, model_name + '/t'), max_queue=10, flush_secs=60)
    if do_val:
        writer_v = SummaryWriter(os.path.join(log_dir, model_name + '/v'), max_queue=10, flush_secs=60)

    # 初始化数据加载器
    final_dim = (int(224 * res_scale), int(400 * res_scale))
    print('resolution:', final_dim)

    if rand_crop_and_resize:
        resize_lim = [0.8, 1.2]
        crop_offset = int(final_dim[0] * (1 - resize_lim[0]))
    else:
        resize_lim = [1.0, 1.0]
        crop_offset = 0

    data_aug_conf = {
        'crop_offset': crop_offset,
        'resize_lim': resize_lim,
        'final_dim': final_dim,
        'H': 900, 'W': 1600,
        'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
        'ncams': ncams,
    }
    train_dataloader, val_dataloader = nuscenesdataset.compile_data(
        dset,
        data_dir,
        data_aug_conf=data_aug_conf,
        centroid=scene_centroid_py,
        bounds=bounds,
        res_3d=(Z, Y, X),
        bsz=B,
        nworkers=nworkers,
        shuffle=shuffle,
        use_radar_filters=use_radar_filters,
        seqlen=1,  # we do not load a temporal sequence here, but that can work with this dataloader
        nsweeps=nsweeps,
        do_shuffle_cams=do_shuffle_cams,
        get_tids=True,
    )
    # 调用 nuscenesdataset.compile_data() ，返回训练和验证的 dataloader
    train_iterloader = iter(train_dataloader)
    val_iterloader = iter(val_dataloader)

    vox_util = utils.vox.Vox_util(
        Z, Y, X,
        scene_centroid=scene_centroid.to(device),
        bounds=bounds,
        assert_cube=False)

    # 构建模型和损失函数
    seg_loss_fn = SimpleLoss(2.13).to(device)  # value from lift-splat
    model = Segnet(Z, Y, X, vox_util, use_radar=use_radar, use_lidar=use_lidar, use_metaradar=use_metaradar,
                   do_rgbcompress=do_rgbcompress, encoder_type=encoder_type, rand_flip=rand_flip,
                   fusion_type=fusion_type, do_rgb_jitter=do_rgb_jitter)
    model = model.to(device)
    model = torch.nn.DataParallel(model, device_ids=device_ids)
    parameters = list(model.parameters())

    # 初始化优化器调度器
    if use_scheduler:
        optimizer, scheduler = fetch_optimizer(lr, weight_decay, 1e-8, max_iters, model.parameters())
    else:
        optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('total_params', total_params)

    # load checkpoint
    global_step = 0
    if init_dir:
        if load_step and load_optimizer:
            global_step = saverloader.load(init_dir, model.module, optimizer, ignore_load=ignore_load)
        elif load_step:
            global_step = saverloader.load(init_dir, model.module, ignore_load=ignore_load)
        else:
            _ = saverloader.load(init_dir, model.module, ignore_load=ignore_load)
            global_step = 0
    requires_grad(parameters, True)
    model.train()

    # 定义日志池（SimplePool）
    # 用于平滑 loss/iou 等指标输出
    # 避免单次 batch 波动过大影响观察
    n_pool = 10
    loss_pool_t = utils.misc.SimplePool(n_pool, version='np')
    time_pool_t = utils.misc.SimplePool(n_pool, version='np')
    iou_pool_t = utils.misc.SimplePool(n_pool, version='np')
    ce_pool_t = utils.misc.SimplePool(n_pool, version='np')
    center_pool_t = utils.misc.SimplePool(n_pool, version='np')
    offset_pool_t = utils.misc.SimplePool(n_pool, version='np')
    ce_weight_pool_t = utils.misc.SimplePool(n_pool, version='np')
    center_weight_pool_t = utils.misc.SimplePool(n_pool, version='np')
    offset_weight_pool_t = utils.misc.SimplePool(n_pool, version='np')
    if do_val:
        loss_pool_v = utils.misc.SimplePool(n_pool, version='np')
        iou_pool_v = utils.misc.SimplePool(n_pool, version='np')
        ce_pool_v = utils.misc.SimplePool(n_pool, version='np')
        center_pool_v = utils.misc.SimplePool(n_pool, version='np')
        offset_pool_v = utils.misc.SimplePool(n_pool, version='np')
    train_start_time = time.time()
    # 训练主循环
    while global_step < max_iters:
        global_step += 1

        iter_start_time = time.time()
        iter_read_time = 0.0

        for internal_step in range(grad_acc):
            # read sample
            read_start_time = time.time()

            if internal_step == grad_acc - 1:
                sw_t = utils.improc.Summ_writer(
                    writer=writer_t,
                    global_step=global_step,
                    log_freq=log_freq,
                    fps=2,
                    scalar_freq=int(log_freq / 2),
                    just_gif=True)
            else:
                sw_t = None

            try:
                # 读取数据
                sample = next(train_iterloader)
            except StopIteration:
                train_iterloader = iter(train_dataloader)
                sample = next(train_iterloader)

            read_time = time.time() - read_start_time
            iter_read_time += read_time

            # 前向传播和损失计算
            total_loss, metrics = run_model(model, seg_loss_fn, sample, device, sw_t)
            # 反向传播
            total_loss.backward()

        # if global_step % grad_acc == 0，进行梯度更新
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()
        if use_scheduler:
            scheduler.step()
        optimizer.zero_grad()

        # 记录日志
        loss_pool_t.update([total_loss.item()])
        sw_t.summ_scalar('pooled/total_loss', loss_pool_t.mean())
        sw_t.summ_scalar('stats/total_loss', total_loss.item())

        iou_pool_t.update([metrics['iou']])
        sw_t.summ_scalar('pooled/iou', iou_pool_t.mean())
        sw_t.summ_scalar('stats/iou', metrics['iou'])

        ce_pool_t.update([metrics['ce_loss']])
        sw_t.summ_scalar('pooled/ce_loss', ce_pool_t.mean())
        sw_t.summ_scalar('stats/ce_loss', metrics['ce_loss'])

        ce_weight_pool_t.update([metrics['ce_weight']])
        sw_t.summ_scalar('pooled/ce_weight', ce_weight_pool_t.mean())
        sw_t.summ_scalar('stats/ce_weight', metrics['ce_weight'])

        center_pool_t.update([metrics['center_loss']])
        sw_t.summ_scalar('pooled/center_loss', center_pool_t.mean())
        sw_t.summ_scalar('stats/center_loss', metrics['center_loss'])

        center_weight_pool_t.update([metrics['center_weight']])
        sw_t.summ_scalar('pooled/center_weight', center_weight_pool_t.mean())
        sw_t.summ_scalar('stats/center_weight', metrics['center_weight'])

        offset_pool_t.update([metrics['offset_loss']])
        sw_t.summ_scalar('pooled/offset_loss', offset_pool_t.mean())
        sw_t.summ_scalar('stats/offset_loss', metrics['offset_loss'])

        offset_weight_pool_t.update([metrics['offset_weight']])
        sw_t.summ_scalar('pooled/offset_weight', offset_weight_pool_t.mean())
        sw_t.summ_scalar('stats/offset_weight', metrics['offset_weight'])

        # run val
        # if do_val and (global_step) % val_freq == 0:
        #     torch.cuda.empty_cache()
        #     model.eval()
        #     sw_v = utils.improc.Summ_writer(
        #         writer=writer_v,
        #         global_step=global_step,
        #         log_freq=log_freq,
        #         fps=5,
        #         scalar_freq=int(log_freq / 2),
        #         just_gif=True)
        #     try:
        #         sample = next(val_iterloader)
        #     except StopIteration:
        #         val_iterloader = iter(val_dataloader)
        #         sample = next(val_iterloader)
        #
        #     with torch.no_grad():
        #         total_loss, metrics = run_model(model, seg_loss_fn, sample, device, sw_v)
        #
        #     # update val running pools
        #     loss_pool_v.update([total_loss.item()])
        #     sw_v.summ_scalar('pooled/total_loss', loss_pool_v.mean())
        #     sw_v.summ_scalar('stats/total_loss', total_loss.item())
        #
        #     iou_pool_v.update([metrics['iou']])
        #     sw_v.summ_scalar('pooled/iou', iou_pool_v.mean())
        #
        #     ce_pool_v.update([metrics['ce_loss']])
        #     sw_v.summ_scalar('pooled/ce_loss', ce_pool_v.mean())
        #
        #     center_pool_v.update([metrics['center_loss']])
        #     sw_v.summ_scalar('pooled/center_loss', center_pool_v.mean())
        #
        #     offset_pool_v.update([metrics['offset_loss']])
        #     sw_v.summ_scalar('pooled/offset_loss', offset_pool_v.mean())
        #
        #     model.train()
        if do_val and (global_step) % val_freq == 0:
            torch.cuda.empty_cache()
            model.eval()

            # 1. 定义要验证的样本数量
            num_val_samples = 440

            # 2. 初始化用于累加指标的变量
            total_loss_val = 0.0
            iou_val = 0.0
            ce_loss_val = 0.0
            center_loss_val = 0.0
            offset_loss_val = 0.0

            sw_v = utils.improc.Summ_writer(
                writer=writer_v,
                global_step=global_step,
                log_freq=log_freq,
                fps=5,
                scalar_freq=int(log_freq / 2),
                just_gif=True)

            with torch.no_grad():
                # 3. 循环验证多个样本
                for i in range(num_val_samples):
                    try:
                        sample = next(val_iterloader)
                    except StopIteration:
                        val_iterloader = iter(val_dataloader)
                        sample = next(val_iterloader)

                    # 为了避免记录10次可视化结果，只在最后一次迭代时传递sw_v
                    val_sw = sw_v if i == num_val_samples - 1 else None

                    loss, metrics = run_model(model, seg_loss_fn, sample, device, val_sw)

                    # 4. 累加各项指标
                    total_loss_val += loss.item()
                    iou_val += metrics['iou']
                    ce_loss_val += metrics['ce_loss']
                    center_loss_val += metrics['center_loss']
                    offset_loss_val += metrics['offset_loss']

            # 5. 计算平均值
            avg_total_loss = total_loss_val / num_val_samples
            avg_iou = iou_val / num_val_samples
            avg_ce_loss = ce_loss_val / num_val_samples
            avg_center_loss = center_loss_val / num_val_samples
            avg_offset_loss = offset_loss_val / num_val_samples

            # 6. 使用平均值更新 running pool 和 Tensorboard
            loss_pool_v.update([avg_total_loss])
            sw_v.summ_scalar('pooled/total_loss', loss_pool_v.mean())
            sw_v.summ_scalar('stats/total_loss', avg_total_loss)

            iou_pool_v.update([avg_iou])
            sw_v.summ_scalar('pooled/iou', iou_pool_v.mean())
            sw_v.summ_scalar('stats/iou', avg_iou)  # 同时记录当前step的平均iou

            ce_pool_v.update([avg_ce_loss])
            sw_v.summ_scalar('pooled/ce_loss', ce_pool_v.mean())
            sw_v.summ_scalar('stats/ce_loss', avg_ce_loss)

            center_pool_v.update([avg_center_loss])
            sw_v.summ_scalar('pooled/center_loss', center_pool_v.mean())
            sw_v.summ_scalar('stats/center_loss', avg_center_loss)

            offset_pool_v.update([avg_offset_loss])
            sw_v.summ_scalar('pooled/offset_loss', offset_pool_v.mean())
            sw_v.summ_scalar('stats/offset_loss', avg_offset_loss)

            model.train()

        # save model checkpoint
        if np.mod(global_step, save_freq) == 0:
            saverloader.save(ckpt_dir, optimizer, model.module, global_step, keep_latest=keep_latest)

        # log lr and time
        current_lr = optimizer.param_groups[0]['lr']
        sw_t.summ_scalar('_/current_lr', current_lr)

        iter_time = time.time() - iter_start_time
        time_pool_t.update([iter_time])
        sw_t.summ_scalar('pooled/time_per_batch', time_pool_t.mean())
        sw_t.summ_scalar('pooled/time_per_el', time_pool_t.mean() / float(B))

        if do_val:
            print('%s; step %06d/%d; rtime %.2f; itime %.2f; loss %.5f; iou_t %.1f; iou_v %.1f' % (
                model_name, global_step, max_iters, iter_read_time, iter_time,
                total_loss.item(), 100 * iou_pool_t.mean(), 100 * iou_pool_v.mean()))
        else:
            print('%s; step %06d/%d; rtime %.2f; itime %.2f; loss %.5f; iou_t %.1f' % (
                model_name, global_step, max_iters, iter_read_time, iter_time,
                total_loss.item(), 100 * iou_pool_t.mean()))
    total_train_time = time.time() - train_start_time
    print(f'Training completed in {total_train_time:.2f} seconds')  # 输出训练耗时

    writer_t.close()
    if do_val:
        writer_v.close()


if __name__ == '__main__':
    Fire(main)
