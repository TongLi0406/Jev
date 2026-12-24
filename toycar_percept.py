"""Sensor-only state estimation for the toycar (front camera + IMU, no privileged truth).

The real toycar only has a front camera (on a 360-degree pan servo without angle
feedback) and an IMU.  This module replaces the privileged simulator values
(lateral offset, heading error, obstacle distance, speed) with estimates:

  * lane geometry   : bird's-eye view (ground-plane inverse perspective) of the
                      rendered front frame -> dark asphalt run per row -> quadratic
                      fit of the lane centerline -> lateral offset, heading error,
                      curvature and a lookahead target point.
  * obstacle        : red/orange colour segmentation in the image -> 3D box
                      bbox template matching -> ego-frame (forward, lateral).
  * speed           : forward accelerometer integration + 1D correlation of the
                      dashed centre-line profile between consecutive frames.
  * pan             : dead-reckoned from the commanded pan rate (no feedback),
                      with a mis-calibration factor; a gyro/vision consistency
                      gate falls back to inertial lane prediction while the
                      camera view is inconsistent.

The output dict uses the same keys as the privileged state/info so the existing
state-text and option-driver code can consume it directly.
"""
import math

import numpy as np

CAR_HALF_L = 0.125
OBSTACLE_HALF = 0.05
SERVO_RATE = 3.2  # rad/s at |pan_cmd| = 1 (nominal constant, no feedback)


class GroundCamera:
    """Pinhole camera fixed to the car, looking forward and slightly down."""

    def __init__(self, width=640, height=360, fovy=48.0,
                 cam_pos=(0.100, 0.0, 0.173), pitch_down=0.0996, yaw_offset=0.0):
        self.w, self.h = int(width), int(height)
        self.f = (self.h / 2.0) / math.tan(math.radians(fovy) / 2.0)
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        self.cam_pos = np.asarray(cam_pos, dtype=float)  # car frame: fwd, left, up
        p = float(pitch_down)
        self.yaw_offset = float(yaw_offset)
        # camera axes in car frame (x fwd, y left, z up) at pan = 0
        self.right0 = np.array([0.0, -1.0, 0.0])
        self.up0 = np.array([math.sin(p), 0.0, math.cos(p)])
        self.fwd0 = np.array([math.cos(p), 0.0, -math.sin(p)])
        self._make_bev()

    def _basis(self, pan):
        a = pan + self.yaw_offset
        c, s = math.cos(a), math.sin(a)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return rz @ self.right0, rz @ self.up0, rz @ self.fwd0

    def project(self, fwd, lat_right, z=0.0, pan=0.0):
        """Car-frame points -> image pixels (u, v, in_front)."""
        fwd = np.asarray(fwd, dtype=float)
        lat_right = np.asarray(lat_right, dtype=float)
        z = np.asarray(z, dtype=float)
        right, up, fwd_c = self._basis(pan)
        dx = fwd - self.cam_pos[0]
        dy = -lat_right - self.cam_pos[1]
        dz = z - self.cam_pos[2]
        xc = dx * right[0] + dy * right[1] + dz * right[2]
        yc = dx * up[0] + dy * up[1] + dz * up[2]
        zc = dx * fwd_c[0] + dy * fwd_c[1] + dz * fwd_c[2]
        ok = zc > 1e-3
        zc_safe = np.where(ok, zc, 1.0)
        u = self.cx + self.f * xc / zc_safe
        v = self.cy - self.f * yc / zc_safe
        return u, v, ok

    def _make_bev(self, fwd_lo=0.26, fwd_hi=1.52, lat_lo=-0.90, lat_hi=0.90,
                  res_f=0.012, res_l=0.004):
        self.bev_fs = np.arange(fwd_lo, fwd_hi + 1e-9, res_f)
        self.bev_ls = np.arange(lat_lo, lat_hi + 1e-9, res_l)
        self.bev_res_f = res_f
        self.bev_res_l = res_l
        self._F, self._L = np.meshgrid(self.bev_fs, self.bev_ls, indexing="ij")

    def sample_bev(self, img, pan=0.0):
        u, v, ok = self.project(self._F, self._L, 0.0, pan)
        h, w = img.shape[:2]
        valid = ok & (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
        uc = np.clip(np.where(ok, u, 0.0), 0, w - 1.001)
        vc = np.clip(np.where(ok, v, 0.0), 0, h - 1.001)
        u0 = uc.astype(np.int32)
        v0 = vc.astype(np.int32)
        fu = (uc - u0)[..., None]
        fv = (vc - v0)[..., None]
        im = img.astype(np.float32)
        out = ((im[v0, u0] * (1.0 - fu) + im[v0, u0 + 1] * fu) * (1.0 - fv)
               + (im[v0 + 1, u0] * (1.0 - fu) + im[v0 + 1, u0 + 1] * fu) * fv)
        out[~valid] = 0.0
        return out, valid

    def sample_points(self, img, fwd, lat_right, pan=0.0, z=0.0):
        u, v, ok = self.project(fwd, lat_right, z, pan)
        h, w = img.shape[:2]
        valid = ok & (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
        uc = np.clip(np.where(ok, u, 0.0), 0, w - 1.001)
        vc = np.clip(np.where(ok, v, 0.0), 0, h - 1.001)
        u0 = uc.astype(np.int32)
        v0 = vc.astype(np.int32)
        fu = (uc - u0)[..., None]
        fv = (vc - v0)[..., None]
        im = img.astype(np.float32)
        out = ((im[v0, u0] * (1.0 - fu) + im[v0, u0 + 1] * fu) * (1.0 - fv)
               + (im[v0 + 1, u0] * (1.0 - fu) + im[v0 + 1, u0 + 1] * fu) * fv)
        out[~valid] = 0.0
        return out, valid


def _robust_poly(x, y, deg):
    """Iteratively trimmed least-squares fit; returns (coeffs [p0..pdeg], rms, n_kept)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.ones(len(x), dtype=bool)
    p = np.zeros(deg + 1)
    p[0] = float(np.median(y)) if len(y) else 0.0
    rms = 1.0
    for _ in range(5):
        xk, yk = x[keep], y[keep]
        if len(xk) < deg + 4:
            break
        a = np.stack([xk ** k for k in range(deg + 1)], axis=1)
        p, *_ = np.linalg.lstsq(a, yk, rcond=None)
        pred = sum(p[k] * x ** k for k in range(deg + 1))
        resid = y - pred
        sig = 1.4826 * float(np.median(np.abs(resid[keep])))
        thr = max(0.008, 3.5 * sig)
        new_keep = np.abs(resid) < thr
        if new_keep.sum() < deg + 4 or np.array_equal(new_keep, keep):
            keep = new_keep if new_keep.sum() >= deg + 4 else keep
            break
        keep = new_keep
    pred = sum(p[k] * x ** k for k in range(deg + 1))
    resid = y - pred
    rms = float(np.sqrt(np.mean((resid[keep]) ** 2))) if keep.any() else 1.0
    return p, rms, int(keep.sum())


def _components(mask):
    """Row-run connected components of a boolean BEV mask (fast, numpy-only)."""
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    prev = []
    runs_all = []
    nf, nl = mask.shape
    for i in range(nf):
        row = mask[i]
        if not row.any():
            prev = []
            continue
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        cur = []
        for s, e in zip(starts, ends):
            idx = len(parent)
            parent.append(idx)
            runs_all.append((i, int(s), int(e)))
            for ps, pe, pidx in prev:
                if s < pe + 1 and e > ps - 1:
                    union(idx, pidx)
            cur.append((int(s), int(e), idx))
        prev = cur
    groups = {}
    for idx, (i, s, e) in enumerate(runs_all):
        r = find(idx)
        g = groups.get(r)
        if g is None:
            g = groups[r] = {"n": 0, "rmin": i, "rmax": i, "cmin": s, "cmax": e,
                             "sr": 0.0, "sc": 0.0}
        g["n"] += e - s
        g["rmax"] = max(g["rmax"], i)
        g["cmin"] = min(g["cmin"], s)
        g["cmax"] = max(g["cmax"], e)
        g["sr"] += (e - s) * i
        g["sc"] += 0.5 * (s + e - 1) * (e - s)
    return list(groups.values())


class Perceptor:
    """Camera + IMU estimator. Call update() once per rendered frame (0.1 s)."""

    def __init__(self, cam, pan_gain=0.97, seed=0, speed_blend=0.30):
        self.cam = cam
        self.pan_gain = float(pan_gain)
        self.speed_blend = float(speed_blend)
        self.time = 0.0
        self.pan = 0.0
        self.v = 0.0
        self.lat = 0.0
        self.heading_err = 0.0
        self.kappa = 0.0
        self.p = np.array([0.0, 0.0, 0.0])  # lane centerline c(f) = p0 + p1 f + p2 f^2
        self.fit = None
        self.has_lane = False
        self.reject_count = 0
        self.reject_total = 0
        self.prev_prof = None
        self.road_ref = np.array([55.0, 58.0, 68.0], dtype=np.float32)
        self.blind_time = 0.0
        self.hold_active = False
        self.hold_lat = 0.0
        self.hold_head = 0.0
        self._hold_base_lat = 0.0
        self._hold_base_head = 0.0
        self.v_hold = None
        self.obs_track = None  # (fwd_center, lat_center, age, score)
        # profile grid along the lane centerline for speed estimation
        self.prof_f = np.arange(0.42, 1.30, 0.004)
        # search grid for obstacle bbox matching (coarse + fine around best)
        self.obs_f_grid = np.arange(0.22, 3.25, 0.03)
        self.obs_l_grid = np.arange(-0.85, 0.851, 0.03)
        self.last = self._make_est(lane_valid=False, obs_valid=False, obstacle_gap_m=None,
                                   obstacle_lat_m=None)

    # ---------------- colour reference + lane ----------------
    def _road_ref(self, bev, valid):
        """Road surface RGB reference sampled right in front of the car (always asphalt)."""
        m = ((self.cam._F >= 0.26) & (self.cam._F <= 0.46)
             & (np.abs(self.cam._L) <= 0.12) & valid)
        if int(m.sum()) >= 15:
            return np.median(bev[m], axis=0).astype(np.float32)
        m = ((self.cam._F >= 0.26) & (self.cam._F <= 0.70)
             & (np.abs(self.cam._L) <= 0.20) & valid)
        if int(m.sum()) >= 15:
            return np.median(bev[m], axis=0).astype(np.float32)
        return np.array([55.0, 58.0, 68.0], dtype=np.float32)

    def _dash_centroids(self, yellow, valid, fs, ls, road=None, pred_c=None):
        """Centroids of yellow centre-line dashes enclosed by asphalt (robust to ground
        colour / exposure changes: connected components, width/size, road embedding)."""
        out = []
        nf, nl = yellow.shape
        res = ls[1] - ls[0]
        for g in _components(yellow):
            n = g["n"]
            a, b = g["rmin"], g["rmax"]
            c_lo, c_hi = g["cmin"], g["cmax"]
            width = (c_hi - c_lo + 1) * res
            height = (b - a + 1) * self.cam.bev_res_f
            if n < 12 or n > 420 or width > 0.13 or height > 0.22:
                continue
            if a <= 1 or b >= nf - 2 or c_lo <= 0 or c_hi >= nl - 1:
                continue
            if valid[a:b + 1, c_lo - 1].mean() < 0.4 or valid[a:b + 1, c_hi + 1].mean() < 0.4:
                continue
            row_c = int(round(g["sr"] / max(n, 1)))
            col_c = g["sc"] / max(n, 1)
            f_c = float(fs[row_c])
            lat_c = float(ls[0] + col_c * res)
            if pred_c is not None:
                row_c = min(nf - 1, max(0, row_c))
                if abs(lat_c - float(pred_c[row_c])) > 0.30:
                    continue
            if road is not None:
                l0, l1 = max(0, c_lo - 14), c_lo - 2
                r0, r1 = c_hi + 2, min(nl, c_hi + 15)
                fl = float(road[a:b + 1, l0:l1].mean()) if l1 > l0 else 0.0
                fr = float(road[a:b + 1, r0:r1].mean()) if r1 > r0 else 0.0
                if fl < 0.30 or fr < 0.30:
                    continue
            out.append((f_c, lat_c))
        return out

    def _fit_lane(self, bev, valid, pred_lat, pred_head, ref=None):
        r, g, b = bev[..., 0], bev[..., 1], bev[..., 2]
        if ref is None:
            ref = self._road_ref(bev, valid)
        ref_lum = max(0.299 * float(ref[0]) + 0.587 * float(ref[1]) + 0.114 * float(ref[2]), 8.0)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        sp = r + g + b + 1e-3
        sref = float(ref.sum()) + 1e-3
        chroma = 0.5 * (np.abs(r / sp - float(ref[0]) / sref)
                        + np.abs(g / sp - float(ref[1]) / sref)
                        + np.abs(b / sp - float(ref[2]) / sref))
        # exposure-/colour-cast-adaptive masks relative to the asphalt reference
        road = (lum > 0.28 * ref_lum) & (lum < 1.75 * ref_lum) & (chroma < 0.105) & valid
        yellow = ((lum > 1.12 * ref_lum)
                  & (((r - b) - (float(ref[0]) - float(ref[2]))) > 0.40 * ref_lum) & valid)
        obstacle = ((r > 0.85 * ref_lum) & ((r - g) > max(35.0, 0.40 * ref_lum))
                    & ((r - b) > max(45.0, 0.50 * ref_lum)) & valid)
        road_like = (road | yellow) & valid
        obst_row = obstacle.any(axis=1)
        nf, nl = road_like.shape
        res = self.cam.bev_res_l
        fs = self.cam.bev_fs
        ls = self.cam.bev_ls
        # predicted lane center per row from the previous state (car is at lat
        # relative to lane, so lane center in car frame is at -lat)
        pred_c = -pred_lat + math.tan(pred_head) * fs
        c_f, c_lat = [], []
        b_fL, b_yL = [], []
        b_fR, b_yR = [], []
        for i in range(nf):
            row = road_like[i]
            if not row.any():
                continue
            if obst_row[i]:
                continue  # obstacle occludes the lane edges on this row
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            starts = np.where(d == 1)[0]
            ends = np.where(d == -1)[0]
            best = None
            for s, e in zip(starts, ends):
                width = (e - s) * res
                if width < 0.18:
                    continue
                # a real lane run is mostly asphalt; yellow-ish ground runs are not
                if road[i, s:e].mean() < 0.35:
                    continue
                center = 0.5 * (ls[s] + ls[e - 1])
                score = abs(center - pred_c[i])
                if best is None or score < best[0]:
                    best = (score, s, e)
            if best is None or best[0] > 0.55:
                continue
            _, s, e = best
            width = (e - s) * res
            # a boundary is only trustworthy if the BEV cell just outside it was
            # actually inside the camera view (otherwise the lane edge is FOV-clipped)
            left_open = s > 0 and bool(valid[i, s - 1]) and not bool(road_like[i, s - 1])
            right_open = e < nl and bool(valid[i, e]) and not bool(road_like[i, e])
            if left_open and right_open and 0.50 <= width <= 0.92:
                lc = ls[s] - 0.5 * res
                rc = ls[e - 1] + 0.5 * res
                c_f.append(fs[i]); c_lat.append(0.5 * (lc + rc))
                b_fL.append(fs[i]); b_yL.append(-lc)
                b_fR.append(fs[i]); b_yR.append(-rc)
            elif left_open and not right_open and width >= 0.20:
                b_fL.append(fs[i]); b_yL.append(-(ls[s] - 0.5 * res))
            elif right_open and not left_open and width >= 0.20:
                b_fR.append(fs[i]); b_yR.append(-(ls[e - 1] + 0.5 * res))
        dash_pts = self._dash_centroids(yellow, valid, fs, ls, road=road, pred_c=pred_c)
        for f_c, lat_c in dash_pts:
            c_f.append(f_c); c_lat.append(lat_c)
        if len(c_f) + len(b_fL) + len(b_fR) < 10:
            return None
        c_f = np.asarray(c_f, dtype=float)
        c_lat = np.asarray(c_lat, dtype=float)
        # 1) straight lane hypothesis: robust line on near centre observations
        if len(c_f) >= 6:
            near = c_f <= 1.0
            if near.sum() >= 6:
                p_lin, rms_lin, n_lin = _robust_poly(c_f[near], c_lat[near], 1)
                if n_lin >= 6 and rms_lin < 0.006 and abs(p_lin[1]) < 0.5:
                    return {"mode": "line", "p": np.array([p_lin[0], p_lin[1], 0.0]),
                            "rms": rms_lin, "kappa": 0.0}
        # 2) quadratic centreline fit (initial guess for the arc model / fallback)
        p_quad, rms_quad, n_quad = (None, 1.0, 0)
        if len(c_f) >= 8:
            p_quad, rms_quad, n_quad = _robust_poly(c_f, c_lat, 2)
        # 3) concentric-arc model on the near range (far rows may already be on an
        # exit straight, which would contaminate a single-circle fit)
        near_cap = 0.95
        xL = np.asarray(b_fL, dtype=float)
        yL = np.asarray(b_yL, dtype=float)
        xR = np.asarray(b_fR, dtype=float)
        yR = np.asarray(b_yR, dtype=float)
        if len(xL):
            m = xL <= near_cap
            xL, yL = xL[m], yL[m]
        if len(xR):
            m = xR <= near_cap
            xR, yR = xR[m], yR[m]
        dash_near = [(a, b) for (a, b) in dash_pts if a <= near_cap]
        fit = self._fit_arc(
            xL, yL, xR, yR, dash_near,
            p_quad if (p_quad is not None and n_quad >= 6) else None,
            road=road,
        )
        if fit is not None:
            return fit
        if p_quad is not None and n_quad >= 6:
            return {"mode": "quad", "p": p_quad, "rms": rms_quad,
                    "kappa": 0.0 if abs(p_quad[2]) < 0.04 else float(-2.0 * p_quad[2])}
        return None

    def _fit_arc(self, x_l, y_l, x_r, y_r, dash_pts, p_quad, road=None):
        """Fit concentric circles: lane boundaries at R +- 0.28, dash centres on R."""
        half_w = 0.28
        dx_pts = np.asarray(dash_pts, dtype=float) if len(dash_pts) else np.zeros((0, 2))
        px = np.concatenate([x_l, x_r, dx_pts[:, 0] if len(dx_pts) else np.zeros(0)])
        py = np.concatenate([y_l, y_r, -dx_pts[:, 1] if len(dx_pts) else np.zeros(0)])
        if len(px) < 12:
            return None
        if p_quad is not None:
            kappa0 = float(-2.0 * p_quad[2])
            f0 = 0.7
            c0 = p_quad[0] + p_quad[1] * f0 + p_quad[2] * f0 * f0
            y0 = -c0
            sy = -(p_quad[1] + 2.0 * p_quad[2] * f0)
            sigmas = [1.0, -1.0]
        else:
            kappa0 = 1.0
            f0, y0, sy = 0.7, 0.0, 0.0
            sigmas = [1.0, -1.0]
        # Kasa algebraic circle init on the better-populated boundary (for p_quad=None)
        kas = None
        for xs, ys, side in ((x_r, y_r, +1.0), (x_l, y_l, -1.0)):
            if len(xs) >= 8:
                aa = np.stack([xs, ys, np.ones_like(xs)], axis=1)
                sol, *_ = np.linalg.lstsq(aa, -(xs * xs + ys * ys), rcond=None)
                kcx, kcy = -0.5 * sol[0], -0.5 * sol[1]
                kr2 = kcx * kcx + kcy * kcy - sol[2]
                if kr2 > 0.01:
                    kas = (float(kcx), float(kcy), math.sqrt(kr2), side)
                    break
        cands = []
        for sigma in sigmas:
            if p_quad is not None:
                R0 = min(6.0, max(0.35, 1.0 / max(abs(kappa0), 0.10)))
                denom = math.hypot(1.0, sy)
                cx = f0 + sigma * R0 * (-sy / denom)
                cy = y0 + sigma * R0 * (1.0 / denom)
            elif kas is not None:
                kcx, kcy, kr, side = kas
                cx, cy = kcx, kcy
                R0 = min(6.0, max(0.35, kr - sigma * side * half_w))
            else:
                cx, cy, R0 = 0.4, sigma * 1.0, 1.0
            off = np.concatenate([
                np.full(len(x_l), -sigma * half_w),
                np.full(len(x_r), +sigma * half_w),
                np.zeros(len(dx_pts)),
            ])
            n_b = len(x_l) + len(x_r)
            n_d = len(dx_pts)
            keep = np.ones(len(px), dtype=bool)
            kb = np.ones(n_b, dtype=bool)
            Rc = R0
            rms = 1e9
            for _ in range(30):
                dx = px - cx
                dy = py - cy
                d = np.hypot(dx, dy) + 1e-9
                err = d - (Rc + off)
                eb = err[:n_b]
                sig = 1.4826 * float(np.median(np.abs(eb[keep[:n_b]]))) if keep[:n_b].any() else 1.0
                thr = max(0.008, 3.0 * sig)
                kb = np.abs(eb) < thr
                # dash centres are trusted landmarks: never trimmed away
                keep = np.concatenate([kb, np.ones(n_d, dtype=bool)])
                if kb.sum() < 8:
                    break
                jac = np.stack([-dx / d, -dy / d, -np.ones_like(d)], axis=1)[keep]
                ee = err[keep]
                jt = jac.T
                delta = np.linalg.solve(jt @ jac + 1e-6 * np.eye(3), -(jt @ ee))
                cx += float(delta[0]); cy += float(delta[1]); Rc += float(delta[2])
                Rc = max(0.15, Rc)
                rms = float(np.sqrt(np.mean(ee * ee)))
                if float(np.linalg.norm(delta)) < 1e-6:
                    break
            if kb.sum() >= 8 and rms < 0.022 and 0.30 <= Rc <= 10.0:
                support = 0.0
                if road is not None:
                    fs = self.cam.bev_fs
                    ls = self.cam.bev_ls
                    nf, nl = road.shape
                    vals = []
                    for fv in np.arange(0.40, 0.91, 0.05):
                        latc = _circle_lat((cx, cy, Rc, sigma), float(fv))
                        j = int(round((latc - float(ls[0])) / (ls[1] - ls[0])))
                        i = int(round((float(fv) - float(fs[0])) / (fs[1] - fs[0])))
                        if 0 <= j < nl and 0 <= i < nf:
                            j0, j1 = max(0, j - 4), min(nl, j + 5)
                            vals.append(float(road[i, j0:j1].mean()))
                    support = float(np.mean(vals)) if vals else 0.0
                cands.append({"rms": rms, "support": support,
                              "fit": {"mode": "circle",
                                      "circle": (float(cx), float(cy), float(Rc), float(sigma)),
                                      "p": np.array([0.0, 0.0, 0.0]) if p_quad is None else p_quad,
                                      "rms": rms, "kappa": float(sigma / Rc)}})
        if not cands:
            return None
        if road is not None:
            bestc = max(cands, key=lambda c: (round(c["support"], 2), -c["rms"]))
        else:
            bestc = min(cands, key=lambda c: c["rms"])
        return bestc["fit"]

    # ---------------- obstacle ----------------
    def _detect_obstacle(self, img, pan, ref=None):
        im = img.astype(np.int32)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        if ref is None:
            ref = np.array([55.0, 58.0, 68.0])
        ref_lum = max(0.299 * float(ref[0]) + 0.587 * float(ref[1]) + 0.114 * float(ref[2]), 8.0)
        mask = ((r > 0.85 * ref_lum) & ((r - g) > max(32.0, 0.40 * ref_lum))
                & ((r - b) > max(42.0, 0.50 * ref_lum)))
        n = int(mask.sum())
        if n < 14:
            return None
        ys, xs = np.nonzero(mask)
        # drop isolated specks: keep pixels whose row/col has at least 2 neighbours
        obs = (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))
        if (obs[1] - obs[0]) < 3 or (obs[3] - obs[2]) < 3:
            return None

        def score_grid(f_ctr, l_ctr, theta=0.0):
            f = np.asarray(f_ctr, dtype=float)[:, None]
            la = np.asarray(l_ctr, dtype=float)[None, :]
            shp = (len(f_ctr), len(l_ctr))
            hw = OBSTACLE_HALF
            ct, st = math.cos(theta), math.sin(theta)
            umin = np.full(shp, 1e9)
            umax = np.full(shp, -1e9)
            vmin = np.full(shp, 1e9)
            vmax = np.full(shp, -1e9)
            for dx in (-hw, hw):
                for dy in (-hw, hw):
                    # box yaw relative to the car (lane-aligned box seen at an angle)
                    rx = dx * ct - dy * st
                    ry = dx * st + dy * ct
                    for z in (0.0, 2 * hw):
                        # project corner of the candidate box (broadcast to 2D)
                        ff = f + rx + 0.0 * la
                        ll = la - ry + 0.0 * f
                        u, v, ok = self.cam.project(ff, ll, z, pan)
                        u = np.where(ok, u, -1e6)
                        v = np.where(ok, v, 1e6)
                        umin = np.minimum(umin, np.where(ok, u, 1e9))
                        umax = np.maximum(umax, np.where(ok, u, -1e9))
                        vmin = np.minimum(vmin, np.where(ok, v, 1e9))
                        vmax = np.maximum(vmax, np.where(ok, v, -1e9))
            w, h = self.cam.w, self.cam.h
            u0 = np.clip(umin, 0, w - 1)
            u1 = np.clip(umax, 0, w - 1)
            v0 = np.clip(vmin, 0, h - 1)
            v1 = np.clip(vmax, 0, h - 1)
            iw = np.maximum(0.0, np.minimum(u1, obs[1]) - np.maximum(u0, obs[0]))
            ih = np.maximum(0.0, np.minimum(v1, obs[3]) - np.maximum(v0, obs[2]))
            inter = iw * ih
            area_p = np.maximum(0.0, (u1 - u0) * (v1 - v0))
            area_o = max(0.0, (obs[1] - obs[0]) * (obs[3] - obs[2]))
            union = np.maximum(area_p + area_o - inter, 1e-6)
            return inter / union

        best_iou = -1.0
        f0, l0, th0 = 1.0, 0.0, 0.0
        for th in np.arange(-0.30, 0.301, 0.10):
            iou = score_grid(self.obs_f_grid, self.obs_l_grid, float(th))
            k = int(np.argmax(iou))
            bi, bj = np.unravel_index(k, iou.shape)
            v = float(iou[bi, bj])
            if v > best_iou:
                best_iou = v
                f0 = float(self.obs_f_grid[bi])
                l0 = float(self.obs_l_grid[bj])
                th0 = float(th)
        f_fine = np.arange(f0 - 0.03, f0 + 0.031, 0.005)
        l_fine = np.arange(l0 - 0.02, l0 + 0.021, 0.004)
        th_fine = np.arange(th0 - 0.09, th0 + 0.091, 0.03)
        for th in th_fine:
            iou2 = score_grid(f_fine, l_fine, float(th))
            k2 = int(np.argmax(iou2))
            bi2, bj2 = np.unravel_index(k2, iou2.shape)
            v = float(iou2[bi2, bj2])
            if v >= best_iou:
                best_iou = v
                f0 = float(f_fine[bi2])
                l0 = float(l_fine[bj2])
        if best_iou < 0.45:
            return None
        return f0, l0, best_iou

    # ---------------- speed ----------------
    def _profile(self, img, pan, fit, ref=None):
        f = self.prof_f
        if fit is None:
            return np.zeros(len(f))
        if fit["mode"] == "circle":
            c = np.array([_circle_lat(fit["circle"], float(x)) for x in f])
        else:
            p = fit["p"]
            c = p[0] + p[1] * f + p[2] * f * f
        if ref is None:
            ref = np.array([55.0, 58.0, 68.0])
        ref_lum = max(0.299 * float(ref[0]) + 0.587 * float(ref[1]) + 0.114 * float(ref[2]), 8.0)
        rb_road = float(ref[0]) - float(ref[2])
        best = np.zeros(len(f))
        # max yellowness (relative to asphalt) in a small lateral window around centre
        for dl in (-0.025, 0.0, 0.025):
            rgb, valid = self.cam.sample_points(img, f, c + dl, pan, 0.0)
            r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            excess = (r - b) - rb_road
            score = np.where((lum > 1.08 * ref_lum) & (excess > 0.25 * ref_lum) & valid,
                             np.maximum(0.0, excess), 0.0)
            best = np.maximum(best, score)
        return best

    def _visual_speed(self, img, pan, dt, v_pred, lane_valid, pan_cmd=0.0, ref=None):
        if not lane_valid or self.fit is None or dt <= 0 or abs(float(pan_cmd)) > 1e-6:
            self.prev_prof = None
            return None
        cur = self._profile(img, pan, self.fit, ref)
        if self.prev_prof is None:
            self.prev_prof = cur
            return None
        old = self.prev_prof
        self.prev_prof = cur
        if old.std() < 8.0 or cur.std() < 8.0:
            return None
        step = self.prof_f[1] - self.prof_f[0]
        k_pred = int(round(v_pred * dt / step))
        best_k, best_corr = None, -1.0
        for k in range(k_pred - 10, k_pred + 11):
            if k >= 0:
                a = old[k:]
                b = cur[:len(cur) - k]
            else:
                a = old[:len(old) + k]
                b = cur[-k:]
            if len(a) < 60:
                continue
            an = a - a.mean()
            bn = b - b.mean()
            den = math.sqrt(float((an * an).sum()) * float((bn * bn).sum()))
            if den < 1e-6:
                continue
            corr = float((an * bn).sum()) / den
            if corr > best_corr:
                best_corr = corr
                best_k = k
        if best_k is None or best_corr < 0.55:
            return None
        # parabolic sub-sample refinement
        ks = float(best_k)
        if 0 < best_k < len(cur) - 1:
            def corr_at(kk):
                if kk >= 0:
                    a = old[kk:]
                    b = cur[:len(cur) - kk]
                else:
                    a = old[:len(old) + kk]
                    b = cur[-kk:]
                if len(a) < 60:
                    return -1.0
                an = a - a.mean()
                bn = b - b.mean()
                den = math.sqrt(float((an * an).sum()) * float((bn * bn).sum()))
                return -1.0 if den < 1e-6 else float((an * bn).sum()) / den
            # sample +-1 around best via shifted continuous arrays
            def corr_frac(shift):
                idx_new = np.arange(len(cur), dtype=float)
                old_at = np.interp(idx_new + shift, np.arange(len(old), dtype=float), old)
                an = old_at - old_at.mean()
                bn = cur - cur.mean()
                den = math.sqrt(float((an * an).sum()) * float((bn * bn).sum()))
                return -1.0 if den < 1e-6 else float((an * bn).sum()) / den
            c0 = corr_frac(float(best_k))
            cm = corr_frac(float(best_k) - 1.0)
            cp = corr_frac(float(best_k) + 1.0)
            denom = cm - 2.0 * c0 + cp
            if abs(denom) > 1e-9:
                ks = float(best_k) + 0.5 * (cm - cp) / denom
        if best_corr < 0.65:
            return None
        shift = ks * step
        v_vis = shift / dt
        if abs(v_vis - v_pred) > 0.45:
            return None
        return v_vis

    # ---------------- main update ----------------
    def update(self, img, dt, imu, pan_cmd=0.0):
        dt = float(dt)
        self.time += dt
        self.pan += float(pan_cmd) * SERVO_RATE * self.pan_gain * dt
        accel = float(imu.get("accel_fwd", 0.0))
        gz = float(imu.get("gyro_z", 0.0))

        v_pred = self.v + accel * dt if dt > 0 else self.v
        v_pred = float(np.clip(v_pred, -0.05, 0.45))

        bev, valid = self.cam.sample_bev(img, self.pan)
        self.road_ref = self._road_ref(bev, valid)
        fit = self._fit_lane(bev, valid, self.lat, self.heading_err, ref=self.road_ref)
        lane_valid = False
        if dt > 0:
            pred_head = self.heading_err + (gz - v_pred * self.kappa) * dt
            pred_lat = self.lat - v_pred * math.sin(pred_head) * dt
        else:
            pred_head = self.heading_err
            pred_lat = self.lat
        if fit is not None:
            transition = False
            approach_tr = False
            if fit["mode"] == "circle":
                cx, cy, Rc, sig = fit["circle"]
                fit_c0 = _circle_lat(fit["circle"], 0.0)
                s0 = math.sqrt(max(1e-9, Rc * Rc - cx * cx))
                sgn = -1.0 if abs(cy - s0) <= abs(cy + s0) else 1.0
                fit_slope = (-cx) / (sgn * s0)
                fit_head = float(math.atan(fit_slope))
                fit_lat = float(-fit_c0)
                # car clearly outside the fitted arc -> the visible bend starts ahead
                # on a straight lead-in: keep the inertial near-lane state, use the
                # arc only for the look-ahead target
                if math.hypot(cx, cy) - Rc > 0.03:
                    transition = True
                    approach_tr = True
            else:
                p = fit["p"]
                fit_lat = float(-p[0])
                fit_head = float(math.atan(p[1]))
            if fit["mode"] == "line" and self.kappa > 0.25 and abs(gz) > 0.06:
                # still rotating on a curve while the visible near range is already
                # the straight exit: keep inertial pose, use the fit for look-ahead
                transition = True
            reinit = (self.reject_count >= 12 and fit["mode"] == "line"
                      and fit["rms"] < 0.005 and abs(gz) < 0.05 and abs(float(pan_cmd)) < 1e-6)
            panning = abs(float(pan_cmd)) > 1e-6
            gate_ok = (not self.has_lane) or transition or reinit or (
                abs(fit_head - pred_head) < 0.07 and abs(fit_lat - pred_lat) < 0.18)
            if panning:
                # while the camera is being driven away by the open-loop pan servo the
                # view geometry is unknown; do not accept a lane fit as an absolute pose
                gate_ok = False
            if gate_ok:
                if transition:
                    self.lat = pred_lat
                    self.heading_err = pred_head
                    if approach_tr:
                        self.kappa = 0.0
                    self.fit = fit
                else:
                    self.lat = fit_lat
                    self.heading_err = fit_head
                    if fit["mode"] == "circle":
                        kappa_new = float(fit["kappa"])
                    else:
                        kappa_new = 0.0 if abs(fit["kappa"]) < 0.25 else float(fit["kappa"])
                    self.kappa = 0.5 * self.kappa + 0.5 * kappa_new
                    self.fit = fit
                self.has_lane = True
                lane_valid = True
                self.reject_count = 0
            else:
                self.reject_count += 1
                self.reject_total += 1
        if lane_valid:
            self.blind_time = 0.0
            self.hold_active = False
        else:
            if dt > 0:
                self.blind_time += dt
            # For a short vision outage, propagate the absolute lane pose with gyro + speed.
            # For a long outage (e.g. panning the camera away for many seconds), do not chase
            # the drifting absolute pose: switch to a virtual lane snapshot at the car pose
            # when the outage began and only regulate deviations from that snapshot
            # (holds heading/lane on a straight, resists pan reaction torque).
            panning_now = abs(float(pan_cmd)) > 1e-6
            hold_after = 0.0 if panning_now else 1.2
            if not self.hold_active and self.blind_time > hold_after:
                self.hold_active = True
                self.hold_lat = 0.0
                self.hold_head = 0.0
                self._hold_base_lat = self.lat
                self._hold_base_head = self.heading_err
                self.v_hold = self.v
            if self.hold_active:
                if dt > 0:
                    self.hold_head += (gz - v_pred * self.kappa) * dt
                    self.hold_lat -= v_pred * math.sin(self.hold_head) * dt
                self.heading_err = self._hold_base_head
                self.lat = self._hold_base_lat
                self.fit = {"mode": "quad",
                            "p": np.array([-self.hold_lat, math.tan(self.hold_head),
                                           -0.5 * self.kappa]),
                            "kappa": self.kappa, "rms": 0.0}
            else:
                if dt > 0:
                    # short outage: inertial propagation with last lane curvature
                    self.heading_err = self.heading_err + (gz - v_pred * self.kappa) * dt
                    self.lat = self.lat - v_pred * math.sin(self.heading_err) * dt
                self.fit = {"mode": "quad",
                            "p": np.array([-self.lat, math.tan(self.heading_err),
                                           -0.5 * self.kappa]),
                            "kappa": self.kappa, "rms": 0.0}
            self.prev_prof = None

        # speed
        v_vis = self._visual_speed(img, self.pan, dt, v_pred, lane_valid, pan_cmd,
                                   ref=self.road_ref)
        if v_vis is not None:
            err = v_vis - v_pred
            alpha = self.speed_blend if abs(err) < 0.08 else 0.60
            self.v = v_pred + alpha * err
        else:
            self.v = v_pred
        if self.hold_active and self.v_hold is not None and dt > 0:
            # long vision outage: leak speed toward the last well-observed value with a
            # 6 s time constant, rejecting slow accelerometer bias drift while still
            # passing real braking/acceleration transients
            k = 1.0 - math.exp(-dt / 6.0)
            self.v = self.v + (self.v_hold - self.v) * k
        self.v = float(np.clip(self.v, -0.05, 0.45))
        # low-speed deadband: IMU/visual-speed noise ~0.02-0.03 m/s would otherwise make a
        # stopped car look like it is creeping (and break the stop / obstacle logic)
        if abs(self.v) < 0.035 and dt > 0:
            self.v = 0.0

        # obstacle
        det = self._detect_obstacle(img, self.pan, ref=self.road_ref)
        obs_valid = False
        obs_gap = None
        obs_lat = None
        if det is not None:
            fwd, lat, sc = det
            self.obs_track = [fwd, lat, 0.0, sc]
            obs_valid = True
        elif self.obs_track is not None:
            self.obs_track[0] -= self.v * dt
            self.obs_track[2] += dt
            if self.obs_track[2] > 1.2 or self.obs_track[0] < 0.05:
                self.obs_track = None
        if self.obs_track is not None:
            fwd, lat, age, sc = self.obs_track
            obs_gap = max(0.0, fwd - CAR_HALF_L - OBSTACLE_HALF)
            obs_lat = lat
            if not obs_valid:
                obs_valid = None  # dead-reckoned
        L = min(0.55, max(0.32, 0.32 + 0.35 * max(self.v, 0.0)))
        c_l = lane_c_look(self.fit, L) if self.fit is not None else 0.0
        self.last = self._make_est(
            lane_valid=lane_valid, obs_valid=obs_valid,
            obstacle_gap_m=obs_gap, obstacle_lat_m=obs_lat,
            c_look=float(c_l),
        )
        return self.last

    def _make_est(self, lane_valid, obs_valid, obstacle_gap_m, obstacle_lat_m, c_look=0.0):
        lat = float(self.lat)
        if abs(lat) < 0.004:
            lat = 0.0
        herr = float(self.heading_err)
        if abs(math.degrees(herr)) < 0.4:
            herr = 0.0
        gap = obstacle_gap_m
        if gap is not None and gap < 0.008:
            gap = 0.0
        olat = obstacle_lat_m
        if olat is not None and abs(olat) < 0.004:
            olat = 0.0
        return {
            "t": round(self.time, 3),
            "v": round(self.v, 3),
            "lat": round(lat, 3),
            "heading_err": round(herr, 4),
            "obstacle_gap_m": None if gap is None else round(float(gap), 3),
            "obstacle_fwd_m": None if gap is None else round(float(gap + CAR_HALF_L + OBSTACLE_HALF), 3),
            "obstacle_lat_m": None if olat is None else round(float(olat), 3),
            "lane_valid": bool(lane_valid),
            "obs_valid": obs_valid,
            "pan_rad": round(self.pan, 3),
            "cL": round(float(c_look), 4),
            "kappa": round(self.kappa, 3),
            "lane_mode": self.fit["mode"] if self.fit is not None else None,
        }


def _circle_lat(circle, x):
    """Lateral-right coordinate of the lane centre circle at forward distance x."""
    cx, cy, Rc, _ = circle
    disc = Rc * Rc - (x - cx) ** 2
    s = math.sqrt(max(0.0, disc))
    s0 = math.sqrt(max(0.0, Rc * Rc - cx * cx))
    sign = -1.0 if abs(cy - s0) <= abs(cy + s0) else 1.0
    y = cy + sign * s
    return -y


def lane_c_look(fit, x):
    """Lane-centre lateral-right offset at forward distance x from a lane fit."""
    if fit is None:
        return 0.0
    if fit["mode"] == "circle":
        return _circle_lat(fit["circle"], x)
    p = fit["p"]
    return float(p[0] + p[1] * x + p[2] * x * x)
