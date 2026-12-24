"""Evaluation-only projection of the banana's native spherical colliders."""

import numpy as np


def _pose(pose):
    position, quaternion = pose
    p = np.asarray(position, dtype=float)
    q = np.asarray(quaternion, dtype=float)
    if (
        p.shape != (3,)
        or q.shape != (4,)
        or not np.all(np.isfinite(p))
        or not np.all(np.isfinite(q))
    ):
        raise ValueError("Pose must contain a finite position and wxyz quaternion")
    n = np.linalg.norm(q)
    if n < 1e-12 or abs(n - 1.0) > 1e-4:
        raise ValueError("Pose quaternion must be normalized")
    w, x, y, z = q / n
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return p, rotation


def _project(spheres, banana_pose, plate_pose):
    bp, br = _pose(banana_pose)
    pp, pr = _pose(plate_pose)
    diagnostics = []
    for sphere in spheres:
        local = np.asarray(sphere["body_local_center_m"], dtype=float)
        center = pr.T @ (bp + br @ local - pp)
        radius = sphere["radius_m"]
        diagnostics.append(
            {
                **sphere,
                "plate_center_m": center.tolist(),
                "radial_extent_m": float(np.linalg.norm(center[:2]) + radius),
                "bottom_m": float(center[2] - radius),
                "top_m": float(center[2] + radius),
            }
        )
    if not diagnostics:
        raise ValueError("No collision spheres")
    return {
        "max_radial_m": max(s["radial_extent_m"] for s in diagnostics),
        "bottom_m": min(s["bottom_m"] for s in diagnostics),
        "top_m": max(s["top_m"] for s in diagnostics),
        "collider_count": len(diagnostics),
        "colliders": diagnostics,
    }


class BananaCollisionGeometry:
    def __init__(
        self, stage, body_world_position, quaternion_wxyz, path="/World/Props/Banana"
    ):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        if abs(float(UsdGeom.GetStageMetersPerUnit(stage)) - 1.0) > 1e-9:
            raise ValueError("Geometry requires a meter-unit stage")
        body = stage.GetPrimAtPath(path)
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("Missing banana rigid body: " + path)
        # Validate the supplied pose without mixing it with USD transforms.
        # Local geometry comes from one coherent USD transform cache; the live
        # PhysX pose is used only by evaluate().
        _pose((body_world_position, quaternion_wxyz))
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        body_world = cache.GetLocalToWorldTransform(body)
        body_axes = np.array(
            [list(body_world.TransformDir(Gf.Vec3d(*axis))) for axis in np.eye(3)]
        )
        body_gram = body_axes @ body_axes.T
        if not np.all(np.isfinite(body_gram)) or not np.allclose(
            body_gram, np.eye(3), rtol=1e-6, atol=1e-9
        ):
            raise ValueError("Banana body transform must have unit orthogonal scale")
        body_inverse = body_world.GetInverse()
        self.spheres = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
            if enabled.ValueMightBeTimeVarying():
                raise ValueError(
                    "Time-varying collision enablement: " + str(prim.GetPath())
                )
            if not enabled.Get():
                continue
            if not prim.IsA(UsdGeom.Sphere):
                raise ValueError("Unsupported collision shape: " + str(prim.GetPath()))
            radius_attr = UsdGeom.Sphere(prim).GetRadiusAttr()
            if radius_attr.ValueMightBeTimeVarying():
                raise ValueError("Time-varying sphere radius: " + str(prim.GetPath()))
            radius = float(radius_attr.Get())
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Invalid sphere radius: " + str(prim.GetPath()))
            current = prim
            while current and current != body:
                xf = UsdGeom.Xformable(current)
                if xf and xf.TransformMightBeTimeVarying():
                    raise ValueError(
                        "Time-varying relative transform: " + str(current.GetPath())
                    )
                current = current.GetParent()
            matrix = cache.GetLocalToWorldTransform(prim)
            center = np.array(
                body_inverse.Transform(matrix.Transform(Gf.Vec3d(0, 0, 0))), dtype=float
            )
            axes = np.array(
                [
                    list(
                        body_inverse.TransformDir(matrix.TransformDir(Gf.Vec3d(*axis)))
                    )
                    for axis in np.eye(3)
                ]
            )
            gram = axes @ axes.T
            scale2 = float(np.trace(gram) / 3)
            if (
                not np.all(np.isfinite(gram))
                or not np.all(np.isfinite(center))
                or scale2 <= 0
                or not np.allclose(gram, np.eye(3) * scale2, rtol=1e-6, atol=1e-12)
            ):
                raise ValueError(
                    "Nonuniform or nonorthogonal sphere transform: "
                    + str(prim.GetPath())
                )
            self.spheres.append(
                {
                    "path": str(prim.GetPath()),
                    "body_local_center_m": center.tolist(),
                    "radius_m": float(radius * np.sqrt(scale2)),
                }
            )
        if not self.spheres:
            raise ValueError("No enabled collision spheres under " + path)

    def evaluate(self, banana_pose, plate_pose):
        """Accept two (position, quaternion_wxyz) tuples in world coordinates."""
        return _project(self.spheres, banana_pose, plate_pose)
