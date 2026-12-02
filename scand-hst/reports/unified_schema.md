# Unified person observation schema (Stage 1, camera + LiDAR)

One table per recording: `datasets/scand_stars_aligned/v1_unified/rec<N>/observations.parquet`, one row per camera box or LiDAR Kalman state, with the shared `person_uid`. Companion files in the same folder:
`lidar_kf_obs.parquet` (detection -> Kalman track), `lidar_kf_states.parquet` (per track per scan, observed/predicted), `links_<method>.parquet` (track-level links with support, fraction, residuals, status), `lidar_kf_meta.json`.
Existing outputs (`v1_bulk`, `v1_match`, STARS/SNS label mappings) are untouched.

Frames: odom = fixed per recording; robot = base frame at the row time (x forward, y left). Camera yaw psi = angle of the forward vector from camera +x (image right) toward camera +z (away); robot angle = psi - pi/2. Missing values are NaN or the stated sentinel; masks are explicit columns.

| column | meaning |
|---|---|
| `obs_id` | string; cam:<rec>:<camera_people row> or lid:<rec>:<lidar_kf_states row> |
| `rec` | recording number |
| `source` | camera | lidar |
| `source_row` | row in camera_people.parquet (camera; also the row in camera_pose.npz) or lidar_kf_states.parquet (lidar) |
| `orig_track` | original id: ByteTrack id (camera) or Kalman track id (lidar) |
| `orig_track_kind` | bytetrack | kalman_voxelnext |
| `person_uid` | shared identity = connected component of linked tracks; unmatched tracks keep their own uid |
| `link_status` | linked | ambiguous | unmatched (ambiguous and unmatched observations are kept) |
| `link_confidence` | match_frac x mean association probability of the accepted link (0 if not linked) |
| `t_ns` | bag record time, ns (header stamps differ by +7.7 ms camera, +3.5 ms lidar, +2.7 ms odom, rec 67) |
| `frame_or_scan` | camera frame index (every 3rd image) or lidar scan index |
| `box_u0` | camera box left, px (1280x720) |
| `box_v0` | top, px |
| `box_u1` | right, px |
| `box_v1` | bottom, px |
| `det_conf` | YOLO12m confidence |
| `truncated_bottom` | box touches the image bottom (ground point unusable) |
| `truncated_side` | box touches a side edge |
| `x_robot` | m, robot frame at t (x forward, y left). Lidar: Kalman state (metric reference). Camera: ground-plane DIAGNOSTIC only, never averaged with lidar |
| `y_robot` | m, robot frame at t |
| `position_valid` | camera ground point usable (not cut off, range < 25 m); always true for lidar states |
| `pos_origin` | lidar_kalman_state | camera_ground_plane_diagnostic |
| `position_kind` | observed | predicted (Kalman coast, lidar states only) |
| `skel_row` | index into camera_pose.npz (kp2d, kp3d, vis) or -1 if no BlazePose result |
| `pose_detected` | BlazePose found a person in the box |
| `head_valid` | ears visible AND YuNet face (existing definition) |
| `body_valid` | shoulders and hips visible |
| `head_yaw_camera` | rad, camera horizontal plane (psi from image-right toward away-from-camera), existing extraction, raw |
| `body_yaw_camera` | rad, same convention, raw |
| `head_yaw_robot` | rad, robot frame = camera - pi/2, raw |
| `body_yaw_robot` | rad, robot frame, raw |
| `head_yaw_odom` | rad, odom frame = robot + robot heading |
| `body_yaw_odom` | rad, odom frame |
| `head_yaw_robot_filt_pastonly` | causal unit-vector EMA of head yaw; fills <= 0.3 s after the last observation |
| `head_filt_source` | observed | predicted | none |
| `body_yaw_robot_filt_pastonly` | same for body yaw |
| `body_filt_source` | observed | predicted | none |
| `traj_heading_odom` | rad, direction of motion of the linked lidar track (speed >= 0.3 m/s), a SEPARATE quantity; never copied into head or body yaw |
| `traj_speed_mps` | m/s, lidar Kalman speed |
| `bone_flag` | a limb length deviates > 35% from the camera-track median (BlazePose world landmarks) |
| `pose_second_diff_m` | mean ||X(t+1) - 2X(t) + X(t-1)|| over joints, m (JRDB-Pose3D E_smooth analogue, diagnostic) |
| `head_yaw_jump` | head yaw changed > 100 deg between consecutive rows <= 0.35 s apart |
| `body_yaw_jump` | same for body yaw |
| `x_odom` | m, odom frame (lidar only) |
| `y_odom` | m, odom frame (lidar only) |
| `sigma_pos_m` | Kalman position std, m (lidar only) |
