"""Offline range test of the *production* StereoPipeline, not a second depth estimator.

Synthetic mode uses continuous, separately ray-rendered cameras; it never shifts
one output image to make the other and never uses an estimated disparity as GT.
Field mode requires independently measured, rectified-left optical-Z ROI labels.
Run from macos-pc: python -m tools.benchmark_range --help
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from pc.calib.calibrate import CalibrationResult, rotate_image
from pc.depth.pointcloud import cloud_from_result
from pc.pipeline import StereoPipeline
from shared.config import load_config
from shared.recording import PairReplay

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = (2., 3.4, 4., 5.2, 6., 7.1, 8., 8.6, 9.2, 10.)
SEEDS = (14159, 32384, 62643)  # held out from algorithm development
CONDITIONS = {  # (left gain, left black level, right gain, right black level, per-eye noise sigma DN)
    'nominal': (1., 0., 1.02, 0., 1.5),
    'gain_noise': (1.04, 1., .79, 9., 6.),
}
RICH, COARSE, WEAK, PERIODIC, SPHERE, POST, MEASURED = range(1, 8)
VISIBLE, OCCLUDED, OUTSIDE, UNKNOWN = range(1, 5)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


@dataclass
class Truth:
    z: np.ndarray           # left camera optical-axis Z at pixel centre, metres
    material: np.ndarray    # zero is never a label
    support: np.ndarray     # known stereo visibility only in simulation
    edge: np.ndarray        # true depth jump, not an intensity edge


class Scene:
    """Painted wall, curved Lambertian target and an occluding narrow post.

    Angles/wavelengths are in world metres. Object radii and post width are
    fixed metric sizes, so their pixel footprints shrink with range. Each seed
    independently varies texture, material-band order and target location.
    """
    def __init__(self, calib, z, seed):
        self.w, self.h = calib.image_size
        self.f, self.fy = calib.focal_px, float(calib.P1[1, 1])
        self.cx, self.cy, self.b = calib.cx, calib.cy, calib.baseline_m
        self.z = z
        self.x, self.y = np.meshgrid(np.arange(self.w, dtype='f4'), np.arange(self.h, dtype='f4'))
        rng = np.random.default_rng(seed)
        self.bands = rng.permutation([RICH, COARSE, WEAK, PERIODIC]).astype('u1')
        # Actual sphere front is closer than the reference wall, not at z.
        self.radius = .23
        sz = z - .36
        self.sphere = ((rng.uniform(.32, .67)*self.w-self.cx)*sz/self.f,
                       (rng.uniform(.28, .73)*self.h-self.cy)*sz/self.fy, sz)
        pz = z - .90
        self.post = ((rng.uniform(.29, .72)*self.w-self.cx)*pz/self.f,
                     (rng.uniform(.32, .66)*self.h-self.cy)*pz/self.fy, pz)
        self.waves = {}
        for mat in (RICH, COARSE, WEAK, SPHERE, POST):
            wavelengths = np.array([.020, .035, .063, .104, .171, .31, .54])
            if mat == COARSE:
                wavelengths *= 3.1
            theta = rng.uniform(0, 2*np.pi, len(wavelengths))
            omega = 2*np.pi/(wavelengths * rng.uniform(.86, 1.18, len(theta)))
            self.waves[mat] = list(zip(omega*np.cos(theta), omega*np.sin(theta),
                                       rng.uniform(0, 2*np.pi, len(theta)), [13, 16, 20, 24, 23, 15, 13]))
        self.stripe = (rng.uniform(.061, .080), rng.uniform(0, np.pi), rng.uniform(-.12, .12))

    def intersect(self, u, v, eye_x):
        """Intersect (possibly fractional) sensor coordinates with actual surfaces."""
        rx, ry = (u-self.cx)/self.f, (v-self.cy)/self.fy
        z = np.full(rx.shape, self.z, np.float32)
        row = np.clip(np.floor((v+.5)*4/self.h).astype(np.int32), 0, 3)
        mat = self.bands[row].copy()
        sx, sy, sz = self.sphere
        ox = sx-eye_x
        a = 1 + rx*rx + ry*ry
        # a*r² - |(C-eye) × ray|² avoids cancellation far from the camera.
        disc = a*self.radius**2 - ((sy-sz*ry)**2 + (sz*rx-ox)**2 + (ox*ry-sy*rx)**2)
        hit = disc >= 0
        z[hit] = ((ox*rx+sy*ry+sz)[hit]-np.sqrt(disc[hit])) / a[hit]
        mat[hit] = SPHERE
        px, py, pz = self.post
        post = (abs(eye_x+rx*pz-px) <= .022) & (abs(ry*pz-py) <= .37) & (pz < z)
        mat[post], z[post] = POST, pz
        return z, mat, rx, ry

    def radiance(self, u, v, eye_x):
        z, mat, rx, ry = self.intersect(u, v, eye_x)
        x, y = eye_x+rx*z, ry*z
        rgb = np.empty((*z.shape, 3), np.float32)  # BGR, before independent camera photometry
        for m in (RICH, COARSE, WEAK, PERIODIC, SPHERE, POST):
            select = mat == m
            X, Y = x[select], y[select]
            if m == PERIODIC:
                wavelength, phase, tilt = self.stripe
                t = (2*np.pi/wavelength)*(X+tilt*Y)+phase
                L = 130 + 40*np.sin(t) + 17*np.cos(2*t)
            else:
                tone = np.zeros_like(X)
                for kx, ky, phase, amp in self.waves[m]:
                    tone += amp*np.sin(np.float32(kx)*X + np.float32(ky)*Y + np.float32(phase))
                L = 128 + (.045 if m == WEAK else 1.)*tone
                if m == SPHERE:
                    sx, sy, sz = self.sphere
                    # View-independent diffuse shading on the actual curved surface.
                    L += 27*((X-sx)*(-.32)+(Y-sy)*(-.42)+(z[select]-sz)*(-.85))/self.radius - 15
            tint = {RICH:(6,1,-5), COARSE:(-12,2,10), WEAK:(1,0,1), PERIODIC:(2,1,-2),
                    SPHERE:(-26,-9,30), POST:(22,5,-19)}[m]
            rgb[select] = L[:, None] + np.asarray(tint, dtype='f4')
        return rgb

    def render(self):
        z, mat, _, _ = self.intersect(self.x, self.y, 0.)
        xr = self.x-(self.f*self.b)/z
        # Continuous right ray through the exact projected left point: no
        # left-warped/resampled disparity or rounded visibility buffer as GT.
        zr, mr, _, _ = self.intersect(xr, self.y, self.b)
        outside = (xr < 0) | (xr > self.w-1)
        support = np.where(outside, OUTSIDE, np.where((mr == mat) & (abs(zr-z) < .001),
                                                      VISIBLE, OCCLUDED)).astype('u1')
        surface = np.where(mat <= PERIODIC, 1, mat).astype('u1')
        k = np.ones((7,7), np.uint8)
        edge = cv2.dilate(surface, k) != cv2.erode(surface, k)
        pair = []
        for eye in (0., self.b):
            acc = np.zeros((*z.shape, 3), np.float32)
            for dy in (-.25, .25):
                for dx in (-.25, .25):
                    acc += self.radiance(self.x+dx, self.y+dy, eye)
            pair.append(acc * .25)
        return Truth(z, mat, support, edge), pair


def q90_pair(rectified_radiance, rotation, condition, seed):
    lg, lb, rg, rb, sigma = CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    decoded = []
    for view, gain, black in zip(rectified_radiance, (lg, rg), (lb, rb)):
        # One independent sensor-noise field per eye. JPEG blocks are in raw
        # landscape orientation, *before* StereoPipeline rotates its inputs.
        noise = rng.standard_normal(view.shape[:2], dtype=np.float32)*sigma
        sample = np.clip(np.rint(view*gain + black + noise[..., None]), 0, 255).astype('u1')
        raw = rotate_image(sample, -rotation)
        ok, buf = cv2.imencode('.jpg', raw, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError('JPEG q90 encoding failed')
        decoded.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
    return decoded


def synthetic_calib(c):
    """Read-only metric calibration. Rectified inputs need identity lens maps in RAM."""
    return replace(c, K1=c.P1[:,:3].copy(), K2=c.P2[:,:3].copy(), R1=np.eye(3), R2=np.eye(3),
                   D1=np.zeros(5), D2=np.zeros(5))


def rig_check(c):
    # Rotation 0/180 keep the raw landscape 640x480; 90/270 swap to portrait.
    expected = (640,480) if c.rotation_deg in (0,180) else (480,640)
    if not (c.rotation_deg in (0,90,180,270) and c.image_size == expected and
            np.allclose(c.P1[:,:3], c.P2[:,:3]) and abs(c.P2[1,3]) < 1e-6 and
            np.isclose(-c.P2[0,3], c.focal_px*c.baseline_m)):
        raise ValueError('Expected a horizontal rectified model with raw 640x480, rotation 0/90/180/270, '
                         'equal rectified intrinsics, P2[0,3] = -P1.fx * |T|.')


def make_pipeline(cfg, c):
    if ((cfg.camera.width, cfg.camera.height) != (640,480) or cfg.stream.encoding != 'jpeg' or
            cfg.stream.jpeg_quality != 90 or cfg.sgbm.roi_xywh or cfg.sgbm.scale != 1 or
            cfg.sgbm.min_disparity != 0):
        raise ValueError('This comparison requires the native full 640x480 q90 profile (no ROI/scale).')
    p = StereoPipeline(cfg, c)
    if p.sgbm_cfg.num_disparities != 80 or p.sgbm.right_matcher is None:
        raise ValueError('Full bidirectional SGBM-80 required; install matching opencv-contrib.')
    return p


def theory(z, fb):
    d = fb / z
    return {'z_m':z, 'ideal_disparity_px':d, 'local_m_per_px':z*z/fb,
            'linear_m_at_1_16_px':z*z/(16*fb), 'linear_m_at_0_25_px':.25*z*z/fb,
            'exact_delta_z_m_at_d_plus_0_25_px':fb/(d+.25)-z,
            'exact_delta_z_m_at_d_minus_0_25_px':fb/(d-.25)-z if d > .25 else None}


def ratio(n, d):
    return n/d if d else None


def score(truth, pred, mask):
    """Count every labelled pixel; error quantiles are conditional on a valid prediction."""
    n = int(mask.sum())
    ok = mask & np.isfinite(pred)
    z = truth[ok]
    dif = pred[ok] - z
    ae = abs(dif)
    nv = int(dif.size)
    metrics = dict(valid_px=nv, coverage=ratio(nv,n), median_abs_m=None, p95_abs_m=None,
                   mean_bias_m=None, median_bias_m=None)
    if nv:
        med, p95 = np.percentile(ae, [50,95])
        metrics.update(median_abs_m=float(med), p95_abs_m=float(p95),
                       mean_bias_m=float(np.mean(dif, dtype='f8')), median_bias_m=float(np.median(dif)))
    for tag, tol in [('5pct', .05*z), ('10pct', .10*z), ('0_25m', .25), ('0_5m', .50)]:
        good = int(np.sum(ae <= tol))
        metrics['good_'+tag+'_px'] = good
        metrics['good_'+tag+'_of_all_gt'] = ratio(good,n)
    return metrics


def paired_score(truth, base, cand, mask):
    bv, cv = np.isfinite(base), np.isfinite(cand)
    common = mask & bv & cv
    d0 = abs(base[common]-truth[common]); d1 = abs(cand[common]-truth[common])
    return dict(common_px=int(common.sum()), gained_px=int((mask & cv & ~bv).sum()),
                lost_px=int((mask & bv & ~cv).sum()),
                baseline_common_median_abs_m=float(np.median(d0)) if d0.size else None,
                baseline_common_p95_abs_m=float(np.percentile(d0,95)) if d0.size else None,
                candidate_common_median_abs_m=float(np.median(d1)) if d1.size else None,
                candidate_common_p95_abs_m=float(np.percentile(d1,95)) if d1.size else None)


def regions(t):
    labelled = t.material > 0
    yield 'all_left_truth', labelled
    if np.any(t.material == MEASURED):
        return  # the field labels do not establish visibility, edge or object class
    for name, mask in [('visible', t.support == VISIBLE), ('right_occluded', t.support == OCCLUDED),
                       ('outside_right', t.support == OUTSIDE), ('depth_edge_3px', t.edge),
                       ('wall_all', t.material <= PERIODIC), ('wall_rich', t.material == RICH),
                       ('wall_coarse', t.material == COARSE), ('wall_weak', t.material == WEAK),
                       ('wall_repeating', t.material == PERIODIC), ('curved_target', t.material == SPHERE),
                       ('thin_occluder', t.material == POST)]:
        yield name, labelled & mask


def cloud_stats(result, c, cfg, t):
    """Actual post-voxel production output + exact pre-voxel pixel diagnostics."""
    stride, cap = cfg.stride, cfg.max_depth_m
    pts, _ = cloud_from_result(result, c, stride=stride, max_depth_m=cap, voxel_size_m=cfg.voxel_size_m)
    sl = np.s_[::stride, ::stride]
    z, gt, material = result.depth[sl], t.z[sl], t.material[sl]
    retained = result.fused.valid[sl] & np.isfinite(z) & (z > 0) & (z <= cap)
    # Actual centroids do not retain source pixel IDs. Nearest left-ray label is
    # an approximation at silhouettes; never use these counts as depth coverage.
    x, y, cz = pts.T
    u = np.rint(c.focal_px*x/cz + c.cx).astype(int)
    v = np.rint(c.focal_px*y/cz + c.cy).astype(int)
    inside = (u>=0)&(v>=0)&(u<t.z.shape[1])&(v<t.z.shape[0])
    cm = np.zeros(len(cz), 'u1'); cg = np.full(len(cz), np.nan, 'f4')
    cm[inside] = t.material[v[inside],u[inside]]; cg[inside] = t.z[v[inside],u[inside]]
    groups = {'all_left_truth':(material>0,cm>0)}
    if np.any(t.material != MEASURED) and not np.any(t.material == MEASURED):
        groups.update(wall_all=((material>0)&(material<=PERIODIC),(cm>0)&(cm<=PERIODIC)),
                      curved_target=(material==SPHERE,cm==SPHERE), thin_occluder=(material==POST,cm==POST))
    out = {'actual_cloud_points_entire_frame':len(pts)}
    for key,(m1,m2) in groups.items():
        sample = m1 & retained
        out[key] = dict(stride_truth_px=int(m1.sum()), retained_prevoxel_px=int(sample.sum()),
                        retained_prevoxel_good5pct_px=int((sample & (abs(z-gt)<=.05*gt)).sum()),
                        actual_voxels_projecting_to_label=int(m2.sum()),
                        actual_voxels_good5pct=int((m2 & (abs(cz-cg)<=.05*cg)).sum()))
    return out


LABEL_GEOMETRY = 'rectified_left_xyxy_half_open'
LABEL_DEPTH = 'rectified_left_optical_axis_z_m'


def field_plan(recording, labels, c, calib_sha):
    """Bind every supplied ROI to one actual pair and the original calibration."""
    data = json.loads(Path(labels).read_text(encoding='utf-8'))
    if (data.get('schema') != 1 or data.get('coordinates') != LABEL_GEOMETRY or
            data.get('depth_reference') != LABEL_DEPTH or data.get('calib_sha256') != calib_sha):
        raise ValueError('Field labels require schema 1, rectified-left Z/ROI and matching calib_sha256.')
    if (data.get('source_encoding') != 'jpeg-q90' or
            not isinstance(data.get('measurement_method'), str) or not data['measurement_method'].strip()):
        raise ValueError('Labels require declared source_encoding jpeg-q90 and independent measurement_method.')
    replay = PairReplay(recording)
    if data.get('index_sha256') != sha(replay.index_path):
        raise ValueError('Label index_sha256 must identify this exact recording index.')
    records = {r.seq:r for r in replay.records}
    if len(records) != len(replay.records):
        raise ValueError('Recording contains duplicate seq; ROI binding would be ambiguous.')
    rows = data.get('labels')
    if not isinstance(rows,list) or not rows:
        raise ValueError('No measured ROI labels; an unlabelled recording is not field truth.')
    w,h = c.image_size
    by_z, seen = {}, set()
    for row in rows:
        rec = records.get(row['seq'])
        if (rec is None or rec.pair_id != row['pair_id'] or rec.seq in seen or
                type(row['seq']) is not int or type(row['pair_id']) is not int):
            raise ValueError('ROI requires unique matching seq and pair_id (one target ROI per frame).')
        seen.add(rec.seq)
        z, u = float(row['z_m']), float(row['uncertainty_m'])
        roi = row['roi']; condition = row['condition']
        if (not np.isfinite(z) or z <= 0 or not np.isfinite(u) or u <= 0 or
                not isinstance(condition,str) or not condition.strip() or condition == 'pooled' or
                not isinstance(roi,list) or len(roi) != 4 or any(type(k) is not int for k in roi)):
            raise ValueError('Each label needs positive finite Z/uncertainty, condition and integer ROI.')
        x0,y0,x1,y1 = roi
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f'ROI {roi} is outside the rectified-left {w}x{h} image.')
        by_z.setdefault(z,[]).append((rec,row))
    return replay, by_z, {k:v for k,v in data.items() if k != 'labels'}


def measured_samples(replay, entries, c):
    w,h = c.image_size
    for rec,row in entries:
        x0,y0,x1,y1 = row['roi']; box = np.s_[y0:y1,x0:x1]
        z = np.full((h,w), np.nan, dtype=np.float32); z[box] = row['z_m']
        mat = np.zeros((h,w),'u1'); mat[box] = MEASURED
        truth = Truth(z,mat,np.full((h,w),UNKNOWN,'u1'),np.zeros((h,w),bool))
        meta = dict(condition=row['condition'], sample_id=f'seq{rec.seq}_pair{rec.pair_id}',
                    seq=rec.seq, pair_id=rec.pair_id, roi_xyxy=row['roi'], uncertainty_m=row['uncertainty_m'],
                    ts_diff_ns=rec.ts_diff_ns)
        yield meta, truth, replay.load(rec)  # no extra rotation, remap or JPEG transcode


def synthetic_samples(z, seeds, c):
    for seed in seeds:
        gt, clean = Scene(c, z, seed).render()
        for condition in CONDITIONS:
            # Use shared noise realization (scaled) across paired exposures, not across eyes or seeds.
            noise_seed = np.random.SeedSequence([seed, int(round(z*10000)), 92473])
            raw = q90_pair(clean, c.rotation_deg, condition, noise_seed)
            meta = dict(condition=condition, sample_id=f'z{z:g}_seed{seed}_{condition}', seed=seed)
            yield meta, gt, raw


def evaluate_frame(pipes, c, truth, pair, meta):
    if any(img.shape != (480,640,3) or img.dtype != np.uint8 for img in pair):
        raise ValueError('Require native landscape decoded 640x480 BGR8 (not an already rotated field image).')
    meta = {**meta, 'decoded_left_sha256':digest(pair[0]), 'decoded_right_sha256':digest(pair[1]),
            'truth_z_sha256':digest(truth.z), 'truth_material_sha256':digest(truth.material),
            'truth_visibility_sha256':digest(truth.support), 'cloud':{}, 'pipeline':{}}
    preds = {}
    for name, pipe in pipes.items():
        r = pipe.process(*pair)
        if not (r.fused.stats['lr_available'] and r.sgbm.meta['num_disparities'] == 80 and
                r.sgbm.right_disp is not None and r.sgbm.meta['work_size'] == list(c.image_size)):
            raise RuntimeError('The full bidirectional SGBM-80 path did not run.')
        if pipe.cfg.sgbm.postprocess == 'wls' and not r.sgbm.meta.get('used_wls'):
            raise RuntimeError('WLS was requested but not used.')
        pred = np.where(r.fused.valid & np.isfinite(r.fused.disp) & (r.fused.disp>0) &
                        np.isfinite(r.depth) & (r.depth>0), r.depth, np.float32(np.nan))
        preds[name] = pred
        meta['pipeline'][name] = dict(lr_available=True, work_size=r.sgbm.meta['work_size'],
                                      num_disparities=80, detector=r.meta['detector'],
                                      detection_count=len(r.detections), aggregate_object_count=len(r.objects),
                                      stages=sorted(r.timings_ms))
        meta['cloud'][name] = cloud_stats(r, c, pipe.cfg.pointcloud, truth)
        arrays = {'depth':r.depth, 'fused_disp':r.fused.disp, 'fused_valid':r.fused.valid,
                  'fused_source':r.fused.source}
        if name == 'baseline':
            base = arrays
        else:
            # Raw bit equality, including float32 NaN payloads, across the entire native frame.
            meta['ab_bitwise_changed_px'] = {
                field:int(np.count_nonzero(a.view('u4') != base[field].view('u4')))
                if a.dtype == np.float32 else int(np.count_nonzero(a != base[field]))
                for field,a in arrays.items()}
    # Retain only labelled points for exact pooling, never select by a prediction.
    mask = truth.material > 0
    compact = Truth(*(a[mask] for a in (truth.z, truth.material, truth.support, truth.edge)))
    return meta, compact, {name:arr[mask] for name,arr in preds.items()}


def summarize_batch(obs, z, condition):
    combine = lambda arrs: arrs[0] if len(arrs)==1 else np.concatenate(arrs)
    t = Truth(*(combine([getattr(gt,k) for _,gt,_ in obs]) for k in ('z','material','support','edge')))
    preds = {name:combine([p[name] for _,_,p in obs]) for name in obs[0][2]}
    rows = []
    for region,mask in regions(t):
        n = int(mask.sum()); actual = t.z[mask]
        row = dict(anchor_m=z, condition=condition, region=region, frames=len(obs), gt_px=n,
                   true_z_min_m=float(np.min(actual)) if n else None,
                   true_z_max_m=float(np.max(actual)) if n else None)
        for name,pred in preds.items():
            row.update({name+'_'+k:v for k,v in score(t.z, pred, mask).items()})
        if 'candidate' in preds:
            row.update(paired_score(t.z, preds['baseline'], preds['candidate'], mask))
        rows.append(row)
    return rows


def cloud_totals(metas, configs):
    out=[]
    for z in sorted({m['anchor_m'] for m in metas}):
        for name, cfg in configs.items():
            samples = [m['cloud'][name] for m in metas if m['anchor_m']==z]
            for region in samples[0].keys() - {'actual_cloud_points_entire_frame'}:
                counts = {key:sum(f[region][key] for f in samples) for key in samples[0][region]}
                out.append(dict(anchor_m=z, variant=name, max_depth_m=cfg.pointcloud.max_depth_m,
                                stride=cfg.pointcloud.stride, voxel_m=cfg.pointcloud.voxel_size_m,
                                frames=len(samples), region=region,
                                all_actual_cloud_points=sum(f['actual_cloud_points_entire_frame'] for f in samples),
                                **counts))
    return sorted(out,key=lambda r:(r['anchor_m'],r['variant'],r['region']))


def write_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def code_hashes():
    files = {Path(__file__).resolve()}
    for mod in list(sys.modules.values()):
        src = getattr(mod,'__file__',None)
        if not src:
            continue
        p = Path(src).resolve()
        if p.suffix == '.py' and (p.is_relative_to(ROOT/'pc') or p.is_relative_to(ROOT/'shared')):
            files.add(p)
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}


def markdown(report):
    syn = report['source'] == 'synthetic'
    hdr = ('独立合成 / 实际标定，不是实机真值' if syn else '已量 ROI / 录制真值由标签提供者负责')
    lines = [f'# 远距评估：{hdr}', '',
             '数据是校正左相机**光轴 Z**，不是相机到目标的斜距。误差统计仅含有效深度；覆盖与“可用”分母含所有指定真值（包括无效预测）。',
             '可用 = 存在有效估计且 |预测 Z − 真值 Z| ≤ 5% × 真值 Z。另存固定 0.25/0.5 m 与 10% 阈值。正偏差表示估得偏远。',
             '这里没有验证语义检测、识别率、安全距离或实机工作距离；检测个数不是真值。', '']
    if syn:
        lines += ['同一组独立几何：4 种画面材质的标尺墙、半径 0.23 m 球及宽 0.044 m 的遮挡杆；墙在标称 Z，球和杆更近。两眼分别投射 2×2 子像素，左右无共享像素网格/估算视差。',
                  '理想平行针孔 + 传感器方向 JPEG q90，包含曝光差、独立噪声；仅内存取消二次畸变。不包含实机同步误差、标定漂移、残余垂直视差、真实 ISP/镜头模糊、自然物体分布。',
                  '同一深度内像素微汇总，p95 不是各帧 p95 的平均。相邻像素、同一平面的种子/曝光重渲染不是独立物体或独立置信样本。', '']
    def fmt(x):
        return '—' if x is None else f'{x:.3f}'
    rows=report['groups']
    for name in report['configs']:
        lines += [f'## {name} · 不经点云裁剪的深度', '',
                  '|标尺/标签 m|分层（非互斥）|真 Z 范围 m|真值像素|覆盖 %|中位绝误 m|p95 绝误 m|有符号中位偏差 m|可用/全部真值 %|',
                  '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['condition']=='pooled' and r['region'] in ('all_left_truth','wall_all','curved_target','thin_occluder','wall_weak','depth_edge_3px'):
                def val(key): return r[name+'_'+key]
                def percent(key): return fmt(None if val(key) is None else 100*val(key))
                lines.append('|'+ '|'.join(map(str,[r['anchor_m'],r['region'],f"{fmt(r['true_z_min_m'])}–{fmt(r['true_z_max_m'])}",r['gt_px'],percent('coverage'),fmt(val('median_abs_m')),fmt(val('p95_abs_m')),fmt(val('median_bias_m')),percent('good_5pct_of_all_gt')]))+'|')
        lines.append('')
    lines += ['## 理论敏感度（不是实测误差）','', '|Z m|理想 d px|局部 m/px|理想 1/16 px 的一阶 ΔZ m|0.25 px 的一阶 ΔZ m|','|---:|---:|---:|---:|---:|']
    for r in report['theory']:
        lines.append('|'+ '|'.join(fmt(r[k]) for k in ('z_m','ideal_disparity_px','local_m_per_px','linear_m_at_1_16_px','linear_m_at_0_25_px'))+'|')
    lines += ['', 'ΔZ≈Z²/(fB)·|Δd|。SGBM 的 1/16 px 输出量化刻度不是实际可达到的视差误差；非线性精确 ±0.25 px 变化另列于 JSON。', '',
              '## 如何审计', '',
              '- [groups.csv](groups.csv)：精确合并像素（非帧分位平均），含全部材质、弱纹理、重复纹理、薄杆、曲面、边缘、右目遮挡/越界、成像条件；A/B 另含共同有效、增/减点。',
              '- [per_frame.csv](per_frame.csv)：同样指标逐种子、逐帧，避免把少量场景当作大量独立样本。',
              '- [cloud.csv](cloud.csv)：调用生产 cloud_from_result 的最终质心；重投影取最近左像素标签校核 5%（边缘近似）。另列 stride 栅格中按实际估计 Z 裁剪、且达到 5% 的点数；质心数不是像素覆盖。',
              '- [report.json](report.json)：参数、环境、源文件与逐帧解码输入/标签哈希、检测与点云计数。无标实录不参与误差统计。']
    return '\n'.join(lines)+'\n'


def run(args):
    if bool(args.recording) != bool(args.labels):
        raise ValueError('--recording and --labels are both required for field truth; no unlabeled fallback.')
    if not isinstance(args.cv_threads,int) or args.cv_threads<1:
        raise ValueError('--cv-threads must be positive.')
    cv2.setNumThreads(args.cv_threads)
    c = CalibrationResult.load(args.calib); rig_check(c)
    calib_sha = sha(args.calib)
    configs = {'baseline': load_config(args.baseline)}
    paths = {'baseline':args.baseline}
    if args.candidate:
        configs['candidate'] = load_config(args.candidate); paths['candidate'] = args.candidate
    source = 'measured_recording' if args.recording else 'synthetic'
    field_meta = None
    if args.recording:
        replay, entries, field_meta = field_plan(args.recording, args.labels, c, calib_sha)
        depths = sorted(entries)
        pcal = c  # raw recording: the *real* distortion/rectification maps, never synthetic identity
        def samples(z): return measured_samples(replay, entries[z], c)
    else:
        depths = tuple(args.depths)
        if (not depths or len(set(depths)) != len(depths) or any(not (1.5 <= z <= 40) for z in depths) or
                not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds)):
            raise ValueError('Need unique synthetic depths in [1.5,40] m and unique nonnegative seeds.')
        pcal = synthetic_calib(c)
        def samples(z): return synthetic_samples(z,args.seeds,c)
    pipes = {k:make_pipeline(cfg,pcal) for k,cfg in configs.items()}
    initial = code_hashes(); out = args.out
    if any((out/name).exists() for name in ('groups.csv','per_frame.csv','cloud.csv','report.json','summary.md')):
        raise ValueError('Choose a fresh --out directory; a previous report exists there.')
    out.mkdir(parents=True,exist_ok=True)
    metas, groups, per_frame = [],[],[]
    for z in depths:
        batch=[]
        for meta,t,raw in samples(z):
            meta['anchor_m']=z
            item = evaluate_frame(pipes,c,t,raw,meta); batch.append(item); metas.append(item[0])
            for row in summarize_batch([item], z, meta['condition']):
                per_frame.append(dict(sample_id=meta['sample_id'], **row))
        groups += summarize_batch(batch,z,'pooled')
        for cond in sorted({m['condition'] for m,_,_ in batch}):
            sub=[item for item in batch if item[0]['condition']==cond]
            groups += summarize_batch(sub,z,cond)
        print(f'{source} Z={z:g} m: {len(batch)} pairs',flush=True)
    clouds=cloud_totals(metas,configs)
    final=code_hashes()
    if any(final.get(k)!=v for k,v in initial.items()) or sha(args.calib) != calib_sha:
        raise RuntimeError('Source or calibration changed during execution; rerun on stable inputs.')
    report = dict(schema_version=1, source=source, field_metadata=field_meta,
                  field_label_sha256=sha(args.labels) if args.labels else None,
                  recording=str(args.recording.resolve()) if args.recording else None,
                  env=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
                           cv_threads=cv2.getNumThreads()), source_sha256=final,
                  calibration=dict(path=str(args.calib.resolve()),sha256=calib_sha,focal_px=c.focal_px,
                                   baseline_m=c.baseline_m,fb_px_m=c.focal_px*c.baseline_m,
                                   raw_wh=[640,480],rectified_wh=c.image_size,rotation_deg=c.rotation_deg,
                                   remap='in_memory_identity' if not args.recording else 'original_calibration'),
                  configs={k:dict(path=str(paths[k].resolve()),sha256=sha(paths[k]),config=asdict(cfg),
                                  effective_sgbm=asdict(pipes[k].sgbm_cfg)) for k,cfg in configs.items()},
                  protocol=dict(depths=depths, seeds=args.seeds if not args.recording else None,
                                simulation_conditions=CONDITIONS if not args.recording else None,
                                metric='fused valid finite positive optical-axis Z, before any point-cloud cap',
                                usable='|dz| <= 5% * GT Z; numerator valid and good, denominator all labelled pixels',
                                weighting='pixel pooled within anchor/stratum; correlated pixels and repeated frames are not independent trials',
                                nominal_anchor='wall Z in simulation; sphere and post are closer (actual ranges per stratum)',
                                projection='synthetic: per-eye continuous metric surfaces, 2x2 integrated radiance, centre-ray GT; no lens/ISP, dy or timing error',
                                color='independent intensity noise per eye, BGR, q90 encoded after inverse rotation; field data never re-encoded'),
                  theory=[theory(z,c.focal_px*c.baseline_m) for z in depths],
                  frames=metas, groups=groups, clouds=clouds)
    write_csv(out/'groups.csv',groups); write_csv(out/'per_frame.csv',per_frame); write_csv(out/'cloud.csv',clouds)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (out/'summary.md').write_text(markdown(report),encoding='utf-8')
    print(out/'summary.md'); return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--baseline',type=Path,default=ROOT/'configs/pc640.yaml')
    p.add_argument('--candidate',type=Path,help='Optional second full pipeline on exactly the same decoded pairs')
    p.add_argument('--calib',type=Path,default=ROOT/'data/calib/stereo_calib_640.npz')
    p.add_argument('--out',type=Path,default=ROOT.parent/'runs/far-truth-lab/baseline')
    p.add_argument('--depths',nargs='+',type=float,default=DEPTHS,help='Synthetic reference-wall Z in metres')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS,help='Independent held-out material/geometry seeds')
    p.add_argument('--recording',type=Path,help='Optional offline raw-orientation PairReplay directory')
    p.add_argument('--labels',type=Path,help='Paired with --recording: independent measured Z and rectified-left ROI labels')
    p.add_argument('--cv-threads',type=int,default=1,help='OpenCV CPU threads (this is an accuracy test, not FPS)')
    args=p.parse_args(argv)
    try:
        return run(args)
    except (ValueError, KeyError, OSError, RuntimeError, yaml.YAMLError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
