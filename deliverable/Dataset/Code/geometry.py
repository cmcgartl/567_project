import numpy as np
HABITAT_FROM_CV = np.diag([1., -1., -1., 1.])

def camera_poses(anchor, baseline):
    anch = anchor["sourceCameraToWorldHabitat"]
    source = np.array(anch)
    path = anchor["trajectory"]

    poses = [] 


    for t in np.linspace(0, 1, 10):
        anchor_yaw = anchor["anchor"]["yawDegrees"]
        anchor_path = path["yawSweepDegrees"]
        #calculate the yaw here for anchor
        yaw = np.deg2rad(anchor_yaw + t * anchor_path)

        #calculate the anchor pitch
        anchor_pitch = anchor["anchor"]["pitchDegrees"]
        pitch = np.deg2rad(anchor_pitch)

        #collect cos/sin of yaw/pitch values
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)

        #calculate the yaw/pitch rotation
        yaw_rotation = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        pitch_rotation = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])


        pose = np.eye(4)
        pose[:3, :3] = yaw_rotation @ pitch_rotation
        pose[:3, 3] = source[:3, 3] + t * baseline * np.array(path["translationDirectionWorld"])
        poses.append(pose)
    poses[0] = source
    return np.array(poses)


#generate the point cloud used as the reference
def reference_cloud(rgb, depth, intrinsic, camera_to_world):
    
    rows, columns = np.nonzero(depth > 0)

    #set z as the depth
    z = depth[rows, columns].astype(np.float64)

    column_diff = (columns - intrinsic[0, 2])
    row_diff = (rows - intrinsic[1, 2])
    points = np.column_stack((column_diff * z / intrinsic[0, 0], row_diff * z / intrinsic[1, 1], z))

    #calculate the points in world coords based on the camera points
    points = points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]

    return dict(points_world=points.astype(np.float32), colors_rgb=rgb[rows, columns],
                pixel_uv=np.column_stack((columns, rows)).astype(np.uint16),
                source_frame=np.zeros(len(rows), dtype=np.uint8))

#determine visibility of surfaces
def visibility(reference_depth, depth, intrinsic, reference_pose, target_pose):

    # sample anchor pixel every 8 rows/cols
    rows, columns = np.mgrid[0:depth.shape[0]:8, 0:depth.shape[1]:8]

    # for the sampled pixels, convert them into reference points
    z = reference_depth[rows, columns].ravel()
    points = np.column_stack(((columns.ravel() - intrinsic[0, 2]) * z / intrinsic[0, 0],
                              (rows.ravel() - intrinsic[1, 2]) * z / intrinsic[1, 1], z))

    #Move the points into world coordnates, then into the target camera's coordinates.
    world = points @ reference_pose[:3, :3].T + reference_pose[:3, 3]
    target = (world - target_pose[:3, 3]) @ target_pose[:3, :3]

    # Project into the target view, and remove any that are invalid/not seen from. camera.
    projected = target @ intrinsic.T
    pixels = projected[:, :2] / np.maximum(target[:, 2:3], 1e-10)
    height, width = depth.shape
    inside = ((z > 0) & (target[:, 2] > 0) & np.isfinite(pixels).all(axis=1)
              & (pixels[:, 0] >= -1e-6) & (pixels[:, 0] <= width - 1 + 1e-6)
              & (pixels[:, 1] >= -1e-6) & (pixels[:, 1] <= height - 1 + 1e-6))

 
    u, v = np.rint(np.where(inside[:, None], pixels, 0)).astype(int).T
    sampled_depth = depth[v, u]

    #force the target depth agrees with the z within 3cm
    visible = inside & (sampled_depth > 0) & (np.abs(sampled_depth - target[:, 2]) <= .03 + .01 * target[:, 2])
    return visible.reshape(rows.shape)
