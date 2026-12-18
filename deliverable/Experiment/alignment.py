import numpy as np
import open3d as o3d
registration = o3d.pipelines.registration

#builds the point cloud based on the points
def point_cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))


def paired_fit(source, target):
    number_points = len(source)

    #store indices in datatype int32 to match expected of open3D
    indices = np.arange(number_points, dtype=np.int32)

    #collect the pairs
    stacked_cols = np.column_stack((indices, indices))
    pairs = o3d.utility.Vector2iVector(stacked_cols)

    #use opend3D estimator to align matching points
    estimator = registration.TransformationEstimationPointToPoint(with_scaling=True)

    pt_cloud_src = point_cloud(source)
    pt_cloud_tgt = point_cloud(target)
    transform = estimator.compute_transformation(pt_cloud_src, pt_cloud_tgt, pairs)
    return np.asarray(transform)


def align_points(source, target):
    source_length = len(source)
    rng = np.random.default_rng(0)
    smaller = min(len(source), 100000)
    sample = rng.choice(source_length, smaller, replace=False)
    number_points = len(sample)

    #store indices in datatype int32 to match expected of open3D
    indices = np.arange(number_points, dtype=np.int32)

     #collect the pairs
    stacked_cols = np.column_stack((indices, indices))
    pairs = o3d.utility.Vector2iVector(stacked_cols)


    diagonal = np.linalg.norm(target.max(axis=0) - target.min(axis=0))
    o3d.utility.random.seed(0)
    result = registration.registration_ransac_based_on_correspondence(
        source=point_cloud(source[sample]),
        target=point_cloud(target[sample]),
        corres=pairs,
        max_correspondence_distance=0.02 * diagonal,
        estimation_method=registration.TransformationEstimationPointToPoint(with_scaling=True),
        ransac_n=3,
        checkers=[],
        criteria=registration.RANSACConvergenceCriteria(100000, 0.999),
    )

    transform = np.asarray(result.transformation)

    #set transform to paired fit
    if result.fitness <= 0:
        transform = paired_fit(source, target)

    for i in range(5):

        aligned = source @ transform[:3, :3].T + transform[:3, 3]
        residuals = np.linalg.norm(aligned - target, axis=1)
        cutoff = np.percentile(residuals, 80)
        keep = residuals <= cutoff
        keep_source = source[keep]
        keep_target = target[keep]
        transform = paired_fit(keep_source, keep_target)

    return transform
