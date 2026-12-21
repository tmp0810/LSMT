"""Fine-tune a compressed scene and evaluate it on the test views (PSNR / SSIM / LPIPS).

Needs a 3D Gaussian Splatting code base with its CUDA rasteriser built, e.g. the official
https://github.com/graphdeco-inria/gaussian-splatting or the GHAP fork, passed as --gs_repo.

    python -m experiments.gs_compression.finetune_eval --gs_repo /path/to/gaussian-splatting \
        -s data/tandt/truck --ply out/truck_lsmt.ply -m out/truck_lsmt_ft --finetune_steps 15000

Protocol (GHAP, train_and_prune.py): the compressed model continues the base model's training at iteration
15000 for `--finetune_steps` steps, all parameters trainable, no densification, loss 0.8 L1 + 0.2 D-SSIM.
Metrics are written to <model>/result.json at every iteration listed in --eval_at (0 = before fine-tuning).
"""
import json
import os
import sys
import time
from argparse import ArgumentParser
from random import randint


def main():
    pre = ArgumentParser(add_help=False)
    pre.add_argument("--gs_repo", default=os.environ.get("GS_REPO"))
    known, _ = pre.parse_known_args()
    if not known.gs_repo:
        sys.exit("--gs_repo (or GS_REPO) must point to a 3DGS checkout with built submodules")
    sys.path.insert(0, os.path.abspath(known.gs_repo))

    import torch
    import torchvision
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from gaussian_renderer import render
    from lpipsPyTorch.modules.lpips import LPIPS
    from scene import GaussianModel, Scene
    from utils.general_utils import safe_state
    from utils.image_utils import psnr
    from utils.loss_utils import l1_loss, ssim
    try:
        from fused_ssim import fused_ssim
    except ImportError:
        fused_ssim = None
    try:
        from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401
        separate_sh = True
    except ImportError:
        separate_sh = False

    parser = ArgumentParser(parents=[pre])
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--ply", required=True, help="compressed PLY from compress.py")
    parser.add_argument("--start_iteration", type=int, default=15000, help="iteration of the base model")
    parser.add_argument("--finetune_steps", type=int, default=15000, help="fine-tuning steps")
    parser.add_argument("--eval_at", type=int, nargs="*", default=[0, 500, 1000, 3000, 7000, 15000])
    parser.add_argument("--render_views", type=int, nargs="*", default=[], help="test views to save as PNG")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    args.eval = True
    safe_state(args.quiet)
    torch.manual_seed(args.seed)
    import random
    random.seed(args.seed)

    dataset, opt, pipe = lp.extract(args), op.extract(args), pp.extract(args)
    os.makedirs(dataset.model_path, exist_ok=True)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)          # sets the spatial learning-rate scale from the cameras
    gaussians.load_ply(args.ply)
    gaussians.training_setup(opt)
    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    lpips = LPIPS("vgg", "0.1").cuda()

    def draw(cam):
        return torch.clamp(render(cam, gaussians, pipe, bg, 1.0, separate_sh, None, dataset.train_test_exp)["render"], 0, 1)

    @torch.no_grad()
    def evaluate():
        p, s, l = [], [], []
        for cam in scene.getTestCameras():
            img, gt = draw(cam)[None], torch.clamp(cam.original_image.cuda(), 0, 1)[None]
            p.append(psnr(img, gt).mean().item()); s.append(ssim(img, gt).mean().item()); l.append(lpips(img, gt).mean().item())
        return {"PSNR": sum(p) / len(p), "SSIM": sum(s) / len(s), "LPIPS": sum(l) / len(l), "N": gaussians.get_xyz.shape[0]}

    @torch.no_grad()
    def save_views(tag):
        cams = scene.getTestCameras()
        for d in (f"renders_{tag}", "gt"):
            os.makedirs(os.path.join(dataset.model_path, d), exist_ok=True)
        for i in args.render_views:
            torchvision.utils.save_image(draw(cams[i]), os.path.join(dataset.model_path, f"renders_{tag}", f"{i:03d}.png"))
            torchvision.utils.save_image(torch.clamp(cams[i].original_image, 0, 1), os.path.join(dataset.model_path, "gt", f"{i:03d}.png"))

    curve = {}
    if 0 in args.eval_at:
        curve[0] = evaluate()
        print("fine-tune 0:", curve[0], flush=True)
    if args.render_views:
        save_views(0)
    import inspect
    lr_extra = (False,) if len(inspect.signature(gaussians.update_learning_rate).parameters) > 1 else ()  # GHAP fork
    stack, t0 = [], time.time()
    for k in range(1, args.finetune_steps + 1):
        gaussians.update_learning_rate(args.start_iteration + k, *lr_extra)
        if not stack:
            stack = scene.getTrainCameras().copy()
        cam = stack.pop(randint(0, len(stack) - 1))
        image = render(cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=separate_sh)["render"]
        if cam.alpha_mask is not None:
            image = image * cam.alpha_mask.cuda()
        gt = cam.original_image.cuda()
        d_ssim = 1 - (fused_ssim(image[None], gt[None]) if fused_ssim else ssim(image, gt))
        loss = (1 - opt.lambda_dssim) * l1_loss(image, gt) + opt.lambda_dssim * d_ssim
        loss.backward()
        with torch.no_grad():
            gaussians.exposure_optimizer.step()
            gaussians.exposure_optimizer.zero_grad(set_to_none=True)
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
        if k in args.eval_at:
            curve[k] = evaluate()
            print(f"fine-tune {k}:", curve[k], flush=True)
    if args.render_views:
        save_views(args.finetune_steps)
    gaussians.save_ply(os.path.join(dataset.model_path, "point_cloud.ply"))
    with open(os.path.join(dataset.model_path, "result.json"), "w") as f:
        json.dump({"ply": args.ply, "finetune_seconds": time.time() - t0, "curve": curve}, f, indent=1)


if __name__ == "__main__":
    main()
