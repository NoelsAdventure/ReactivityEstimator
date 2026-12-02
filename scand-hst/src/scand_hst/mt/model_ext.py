"""Pose-capable evaluation wrapper around the official pretrained TransMotion (pretrain/model.py).

`forward_ext` re-implements `TransMotion.forward(applymask=False)` with ONE change: the random spatial token drop is
replaced by a fixed `joint_mask` (bool[39], True = keep that unified joint's 3D and 2D pose tokens), which is the model's
own mechanism for missing joints (dropped tokens, no supervision). It also returns the latent features (target person,
after the social transformer). With joint_mask all True and zero pose input it must equal `model(x, pm, applymask=False)`
(tested in tests/test_mt_model_ext.py).

Input x: [B, in_F, N*81, 4]; per person tokens: 0 traj, 1 bb3d, 2 bb2d, 3..41 3D pose (39), 42..80 2D pose (39).
"""
import numpy as np
import torch

J_UNI, TOK = 39, 81


def forward_ext(model, tgt, padding_mask, joint_mask=None, return_feat=False):
    B, in_F, NJ, K = tgt.shape
    all_F, J, out_F = model.obs_and_pred, model.token_num, model.obs_and_pred - in_F
    N = NJ // J
    all_F_pose = model.obs_and_pred_pose
    out_F_pose = all_F_pose - in_F
    sampling_stride = int(model.max_fps / 5)
    dev = model.device
    if joint_mask is None:
        joint_mask = torch.ones(J_UNI, dtype=torch.bool)
    joint_mask = torch.as_tensor(joint_mask, dtype=torch.bool).cpu()
    avail = int(joint_mask.sum())

    pad_idx = np.repeat([in_F - 1], out_F)
    tgt = tgt[:, np.append(np.arange(0, in_F), pad_idx)].reshape(B, all_F, N, J, K)

    tgt_traj = torch.nan_to_num(tgt[:, :, :, 0, :2].to(dev))
    tgt_vis = tgt[:, :, :, 1:]
    tgt_3dbb = torch.nan_to_num(tgt_vis[:, :in_F, :, 0, :4].to(dev))
    tgt_2dbb = torch.nan_to_num(tgt_vis[:, :in_F, :, 1, :4].to(dev))
    tgt_3dpose = torch.nan_to_num(tgt_vis[:, :, :, 2:2 + J_UNI, :3].to(dev))
    tgt_2dpose = torch.nan_to_num(tgt_vis[:, :, :, 2 + J_UNI:, :2].to(dev))

    tgt_traj = model.fc_in_traj(tgt_traj)
    tgt_traj = model.double_id_encoder(tgt_traj.repeat_interleave(sampling_stride, dim=1), in_F * sampling_stride, out_F * sampling_stride, num_people=N).reshape(B, all_F, sampling_stride, N, model.nhid)[:, :, 0]

    tgt_3dbb = model.fc_in_3dbb(tgt_3dbb)
    tgt_3dbb = model.bb3d_encoder(tgt_3dbb.repeat_interleave(sampling_stride, dim=1), in_F * sampling_stride, out_F * sampling_stride).reshape(B, in_F, sampling_stride, N, model.nhid)[:, :, 0]
    tgt_2dbb = model.fc_in_2dbb(tgt_2dbb)
    tgt_2dbb = model.bb2d_encoder(tgt_2dbb.repeat_interleave(sampling_stride, dim=1), in_F * sampling_stride, out_F * sampling_stride).reshape(B, in_F, sampling_stride, N, model.nhid)[:, :, 0]

    tgt_3dpose = tgt_3dpose[:, :all_F_pose].transpose(2, 3).reshape(B, -1, N, 3)
    tgt_3dpose = model.fc_in_3dpose(tgt_3dpose)
    tgt_3dpose = model.pose3d_encoder(tgt_3dpose.repeat_interleave(sampling_stride, dim=1), in_F * J_UNI * sampling_stride, out_F_pose * J_UNI * sampling_stride).reshape(B, all_F_pose * J_UNI, sampling_stride, N, model.nhid)[:, :, 0]
    tgt_2dpose = tgt_2dpose[:, :in_F].transpose(2, 3).reshape(B, -1, N, 2)
    tgt_2dpose = model.fc_in_2dpose(tgt_2dpose)
    tgt_2dpose = model.pose2d_encoder(tgt_2dpose.repeat_interleave(sampling_stride, dim=1), in_F * J_UNI * sampling_stride, out_F_pose * J_UNI * sampling_stride).reshape(B, in_F * J_UNI, sampling_stride, N, model.nhid)[:, :, 0]

    m3 = joint_mask.unsqueeze(0).unsqueeze(0).repeat(B, all_F_pose, 1).reshape(B, -1).to(dev)
    m2 = joint_mask.unsqueeze(0).unsqueeze(0).repeat(B, in_F, 1).reshape(B, -1).to(dev)
    tgt_3dpose = tgt_3dpose[m3].view(B, all_F_pose * avail, N, model.nhid)
    tgt_2dpose = tgt_2dpose[m2].view(B, in_F * avail, N, model.nhid)

    tgt_traj = torch.transpose(tgt_traj, 0, 1).reshape(all_F, -1, model.nhid)
    tgt_3dbb = torch.transpose(tgt_3dbb, 0, 1).reshape(in_F, -1, model.nhid)
    tgt_2dbb = torch.transpose(tgt_2dbb, 0, 1).reshape(in_F, -1, model.nhid)
    tgt_3dpose = torch.transpose(tgt_3dpose, 0, 1).reshape(all_F_pose * avail, -1, model.nhid)
    tgt_2dpose = torch.transpose(tgt_2dpose, 0, 1).reshape(in_F * avail, -1, model.nhid)
    seq = torch.cat((tgt_traj, tgt_3dbb, tgt_2dbb, tgt_3dpose, tgt_2dpose), 0)

    pm = padding_mask.to(dev)
    out_local = model.local_former(seq, mask=None, src_key_padding_mask=pm.reshape(-1).unsqueeze(1).repeat_interleave(seq.size(0), dim=1))
    out_local = out_local * model.output_scale + seq
    sel = torch.cat((out_local[:all_F], out_local[(all_F + in_F * 2):(all_F + in_F * 2 + all_F_pose * avail)]), dim=0)
    sel = sel.reshape(all_F + all_F_pose * avail, B, N, model.nhid).permute(2, 0, 1, 3).reshape(-1, B, model.nhid)
    out_global = model.global_former(sel, mask=None, src_key_padding_mask=pm.repeat_interleave(all_F + all_F_pose * avail, dim=1))
    out_global = out_global * model.output_scale + sel
    out_primary = out_global.reshape(N, all_F + all_F_pose * avail, B, model.nhid)[0]
    traj = torch.stack([h(out_primary[:all_F]).transpose(0, 1) for h in model.predict_head_traj])  # [20,B,30,2]
    if not return_feat:
        return traj
    feats = {"last_obs": out_primary[in_F - 1], "obs_mean": out_primary[:in_F].mean(0)}  # [B,128] each, target person
    if avail:
        feats["pose_mean"] = out_primary[all_F:].mean(0)
    return traj, feats
