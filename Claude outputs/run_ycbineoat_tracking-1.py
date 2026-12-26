# Model-based 6D pose tracking evaluation of FoundationPose on YCBInEOAT.
#
# Place this file in the FoundationPose repo root and run inside its environment.
#   python run_ycbineoat_tracking.py --data_dir /path/to/YCBInEOAT --models_dir /path/to/models --init gt --out_dir out/fp_gt
#   python run_ycbineoat_tracking.py --data_dir /path/to/YCBInEOAT --models_dir /path/to/models --init register --out_dir out/fp_est
# --models_dir must contain <obj>/textured_simple.obj in the YCB-Video model frame (not BOP ycbv models).
#
# Outputs per video: ob_in_cam/<id>.txt (predicted poses), times_ms.txt (per-frame latency)
# and a summary.json with ADD / ADD-S AUC (0-10 cm) per object and over all frames,
# plus latency statistics.

import argparse
import json
import time

from estimater import *
from datareader import *

VIDEOS = [
  'bleach0', 'bleach_hard_00_03_chaitanya', 'cracker_box_reorient',
  'cracker_box_yalehand0', 'mustard0', 'mustard_easy_00_02', 'sugar_box1',
  'sugar_box_yalehand0', 'tomato_soup_can_yalehand0',
]


def sync():
  if torch.cuda.is_available():
    torch.cuda.synchronize()


def load_mesh(models_dir, ob_name):
  for fn in ['textured_simple.obj', 'textured.obj', 'textured.ply']:
    f = f'{models_dir}/{ob_name}/{fn}'
    if os.path.exists(f):
      return trimesh.load(f, force='mesh'), f
  raise FileNotFoundError(f'no mesh for {ob_name} under {models_dir}')


def run_video(est, reader, mesh, args, out_dir):
  os.makedirs(f'{out_dir}/ob_in_cam', exist_ok=True)
  est.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
  tf_to_center = est.get_tf_to_centered_mesh()

  poses, times = [], []
  for i in range(len(reader.color_files)):
    color = reader.get_color(i)
    depth = reader.get_depth(i)

    sync(); t0 = time.perf_counter()
    if i == 0:
      if args.init == 'gt':
        gt0 = torch.as_tensor(reader.get_gt_pose(0), device='cuda', dtype=torch.float)
        est.pose_last = gt0 @ torch.linalg.inv(tf_to_center)   # pose_last is w.r.t. the centered mesh
        pose = reader.get_gt_pose(0)
      else:
        mask = reader.get_mask(0).astype(bool)
        pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
    else:
      pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=args.track_refine_iter)
    sync(); dt = (time.perf_counter() - t0) * 1e3

    poses.append(np.asarray(pose).reshape(4, 4))
    times.append(dt)
    np.savetxt(f'{out_dir}/ob_in_cam/{reader.id_strs[i]}.txt', poses[-1])

  np.savetxt(f'{out_dir}/times_ms.txt', np.asarray(times))
  return poses, times


def evaluate(poses, reader, model_pts):
  adds, add = [], []
  for i, pred in enumerate(poses):
    gt = reader.get_gt_pose(i)
    if gt is None:
      continue
    add.append(add_err(pred, gt, model_pts))
    adds.append(adds_err(pred, gt, model_pts))
  return add, adds


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--data_dir', type=str, required=True, help='YCBInEOAT root containing the 9 video folders')
  parser.add_argument('--models_dir', type=str, default=None, help='defaults to $YCB_VIDEO_DIR/models')
  parser.add_argument('--videos', type=str, nargs='*', default=VIDEOS)
  parser.add_argument('--init', choices=['gt', 'register'], default='gt')
  parser.add_argument('--est_refine_iter', type=int, default=5)
  parser.add_argument('--track_refine_iter', type=int, default=2)
  parser.add_argument('--warmup', type=int, default=10, help='frames excluded from latency stats')
  parser.add_argument('--out_dir', type=str, default='out/fp_ycbineoat')
  args = parser.parse_args()

  set_logging_format(logging.WARNING)
  set_seed(0)
  if args.models_dir is None:
    assert os.getenv('YCB_VIDEO_DIR'), 'pass --models_dir or set YCB_VIDEO_DIR'
    args.models_dir = f"{os.getenv('YCB_VIDEO_DIR')}/models"

  scorer = ScorePredictor()
  refiner = PoseRefinePredictor()
  glctx = dr.RasterizeCudaContext()
  est = None

  per_obj = {}
  all_add, all_adds, track_times = [], [], []
  per_video = {}
  for video in args.videos:
    reader = YcbineoatReader(video_dir=f'{args.data_dir}/{video}', shorter_side=None, zfar=np.inf)
    mesh, mesh_file = load_mesh(args.models_dir, reader.videoname_to_object[video])
    if est is None:
      est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                           scorer=scorer, refiner=refiner, debug_dir='/tmp/fp_debug', debug=0, glctx=glctx)

    poses, times = run_video(est, reader, mesh, args, f'{args.out_dir}/{video}')
    add, adds = evaluate(poses, reader, mesh.vertices)

    ob = reader.videoname_to_object[video]
    per_obj.setdefault(ob, {'add': [], 'adds': []})
    per_obj[ob]['add'] += add
    per_obj[ob]['adds'] += adds
    all_add += add
    all_adds += adds
    track_times += times[1:][args.warmup:]   # frame 0 is init, excluded
    per_video[video] = {
      'ADD': 100 * compute_auc_sklearn(add), 'ADD-S': 100 * compute_auc_sklearn(adds),
      'n_frames': len(poses), 'init_ms': times[0], 'mesh': mesh_file,
    }
    print(f'{video:32s} ADD {per_video[video]["ADD"]:.2f}  ADD-S {per_video[video]["ADD-S"]:.2f}', flush=True)

  t = np.asarray(track_times)
  summary = {
    'init': args.init,
    'track_refine_iter': args.track_refine_iter,
    'gpu': torch.cuda.get_device_name(0),
    'per_object': {ob: {'ADD': 100 * compute_auc_sklearn(v['add']), 'ADD-S': 100 * compute_auc_sklearn(v['adds'])}
                   for ob, v in per_obj.items()},
    'all_frames': {'ADD': 100 * compute_auc_sklearn(all_add), 'ADD-S': 100 * compute_auc_sklearn(all_adds)},
    'per_video': per_video,
    'tracking_latency_ms': {'mean': float(t.mean()), 'std': float(t.std()), 'median': float(np.median(t)),
                            'p95': float(np.percentile(t, 95)), 'fps': float(1e3 / t.mean())},
  }
  os.makedirs(args.out_dir, exist_ok=True)
  with open(f'{args.out_dir}/summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
  print(json.dumps({k: summary[k] for k in ['per_object', 'all_frames', 'tracking_latency_ms']}, indent=2))
