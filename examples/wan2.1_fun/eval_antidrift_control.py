"""
Evaluation script: compare three long-video generation strategies over N seeds.

  naive     — each chunk is generated independently (no inter-chunk conditioning)
  chain     — standard I2V chaining: tail frame as start_image, no noise, no anchor
  antidrift — our approach: noisy tail as start_image + first-frame clip anchor

Results are saved to:
  eval_results/naive/seed_{s}.mp4
  eval_results/chain/seed_{s}.mp4
  eval_results/antidrift/seed_{s}.mp4
"""
import os
import sys

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from PIL import Image

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.dist import set_multi_gpus_devices, shard_model
from videox_fun.models import (AutoencoderKLWan, AutoTokenizer, CLIPModel,
                               WanT5EncoderModel, WanTransformer3DModel)
from videox_fun.data.dataset_image_video import process_pose_file
from videox_fun.models.cache_utils import get_teacache_coefficients
from videox_fun.pipeline import WanFunControlPipeline
from videox_fun.utils.fp8_optimization import (convert_model_weight_to_float8,
                                               convert_weight_dtype_wrapper,
                                               replace_parameters_by_name)
from videox_fun.utils.utils import (filter_kwargs, get_video_to_video_latent,
                                    save_videos_grid)
from videox_fun.utils.fm_solvers import FlowDPMSolverMultistepScheduler
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

# ---------------------------------------------------------------------------
# Evaluation config
# ---------------------------------------------------------------------------
METHODS     = ["naive", "chain", "antidrift"]  # subsets to run
NUM_SEEDS   = 10
BASE_SEED   = 42   # seeds used: BASE_SEED, BASE_SEED+1, …, BASE_SEED+NUM_SEEDS-1
SAVE_ROOT   = "eval_results/antidrift_control"

# ---------------------------------------------------------------------------
# Model / generation config  (same as predict_long_antidrift_control.py)
# ---------------------------------------------------------------------------
GPU_memory_mode  = "sequential_cpu_offload"
ulysses_degree   = 1
ring_degree      = 1
fsdp_dit         = False
fsdp_text_encoder = True
compile_dit      = False

enable_teacache      = True
teacache_threshold   = 0.10
num_skip_start_steps = 5
teacache_offload     = False

cfg_skip_ratio = 0
enable_riflex  = False
riflex_k       = 6

config_path  = "config/wan2.1/wan_civitai.yaml"
model_name   = "models/Diffusion_Transformer/Wan2.1-Fun-V1.1-1.3B-Control"
transformer_path = None
vae_path         = None

sampler_name = "Flow"
shift        = 3

sample_size        = [832, 480]
chunk_video_length = 49
num_chunks         = 4          # shorter for eval speed
noise_aug_strength = 0.04       # only used in "antidrift"
fps                = 16
weight_dtype       = torch.bfloat16

control_video      = "asset/pose.mp4"
control_camera_txt = None

prompt = (
    "在这个阳光明媚的户外花园里，美女身穿一袭及膝的白色无袖连衣裙，裙摆在她轻盈的舞姿中轻柔地摆动，"
    "宛如一只翩翩起舞的蝴蝶。阳光透过树叶间洒下斑驳的光影，映衬出她柔和的脸庞和清澈的眼眸，显得格外优雅。"
)
negative_prompt = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
guidance_scale      = 6.0
num_inference_steps = 50

# ---------------------------------------------------------------------------
# Build pipeline
# ---------------------------------------------------------------------------
device = set_multi_gpus_devices(ulysses_degree, ring_degree)
config = OmegaConf.load(config_path)

transformer = WanTransformer3DModel.from_pretrained(
    os.path.join(model_name, config["transformer_additional_kwargs"].get(
        "transformer_subpath", "transformer")),
    transformer_additional_kwargs=OmegaConf.to_container(
        config["transformer_additional_kwargs"]),
    low_cpu_mem_usage=True,
    torch_dtype=weight_dtype,
)
if transformer_path is not None:
    sd = (
        __import__("safetensors.torch", fromlist=["load_file"]).load_file(transformer_path)
        if transformer_path.endswith("safetensors")
        else torch.load(transformer_path, map_location="cpu")
    )
    transformer.load_state_dict(sd.get("state_dict", sd), strict=False)

vae = AutoencoderKLWan.from_pretrained(
    os.path.join(model_name, config["vae_kwargs"].get("vae_subpath", "vae")),
    additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
).to(weight_dtype)
if vae_path is not None:
    sd = (
        __import__("safetensors.torch", fromlist=["load_file"]).load_file(vae_path)
        if vae_path.endswith("safetensors")
        else torch.load(vae_path, map_location="cpu")
    )
    vae.load_state_dict(sd.get("state_dict", sd), strict=False)

tokenizer = AutoTokenizer.from_pretrained(
    os.path.join(model_name, config["text_encoder_kwargs"].get(
        "tokenizer_subpath", "tokenizer")),
)
text_encoder = WanT5EncoderModel.from_pretrained(
    os.path.join(model_name, config["text_encoder_kwargs"].get(
        "text_encoder_subpath", "text_encoder")),
    additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
    low_cpu_mem_usage=True,
    torch_dtype=weight_dtype,
).eval()

clip_image_encoder = CLIPModel.from_pretrained(
    os.path.join(model_name, config["image_encoder_kwargs"].get(
        "image_encoder_subpath", "image_encoder")),
).to(weight_dtype).eval()

Chosen_Scheduler = {
    "Flow": FlowMatchEulerDiscreteScheduler,
    "Flow_Unipc": FlowUniPCMultistepScheduler,
    "Flow_DPM++": FlowDPMSolverMultistepScheduler,
}[sampler_name]
if sampler_name in ("Flow_Unipc", "Flow_DPM++"):
    config["scheduler_kwargs"]["shift"] = 1
scheduler = Chosen_Scheduler(
    **filter_kwargs(Chosen_Scheduler, OmegaConf.to_container(config["scheduler_kwargs"]))
)

pipeline = WanFunControlPipeline(
    transformer=transformer,
    vae=vae,
    tokenizer=tokenizer,
    text_encoder=text_encoder,
    scheduler=scheduler,
    clip_image_encoder=clip_image_encoder,
)

if GPU_memory_mode == "sequential_cpu_offload":
    replace_parameters_by_name(transformer, ["modulation"], device=device)
    transformer.freqs = transformer.freqs.to(device=device)
    pipeline.enable_sequential_cpu_offload(device=device)
elif GPU_memory_mode == "model_cpu_offload_and_qfloat8":
    convert_model_weight_to_float8(transformer, exclude_module_name=["modulation"], device=device)
    convert_weight_dtype_wrapper(transformer, weight_dtype)
    pipeline.enable_model_cpu_offload(device=device)
elif GPU_memory_mode == "model_cpu_offload":
    pipeline.enable_model_cpu_offload(device=device)
elif GPU_memory_mode == "model_full_load_and_qfloat8":
    convert_model_weight_to_float8(transformer, exclude_module_name=["modulation"], device=device)
    convert_weight_dtype_wrapper(transformer, weight_dtype)
    pipeline.to(device=device)
else:
    pipeline.to(device=device)

coefficients = get_teacache_coefficients(model_name) if enable_teacache else None

if cfg_skip_ratio is not None:
    pipeline.transformer.enable_cfg_skip(cfg_skip_ratio, num_inference_steps)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _snap(n):
    tc = vae.config.temporal_compression_ratio
    return int((n - 1) // tc * tc) + 1


def _to_pil(frame_chw):
    """[3,H,W] float [0,1] → PIL"""
    arr = (frame_chw.cpu().float().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))


def _reset_teacache():
    if coefficients is not None:
        pipeline.transformer.enable_teacache(
            coefficients, num_inference_steps, teacache_threshold,
            num_skip_start_steps=num_skip_start_steps, offload=teacache_offload,
        )


def _run_chunk(ctrl_chunk, start_image, clip_image, seed_k, use_camera):
    _reset_teacache()
    generator = torch.Generator(device=device).manual_seed(seed_k)
    return pipeline(
        prompt,
        num_frames=chunk_video_length,
        negative_prompt=negative_prompt,
        height=sample_size[0],
        width=sample_size[1],
        generator=generator,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        control_video=None if use_camera else ctrl_chunk,
        control_camera_video=ctrl_chunk if use_camera else None,
        start_image=start_image,
        clip_image=clip_image,
        shift=shift,
    ).videos  # [1,3,F,H,W] float [0,1]


# ---------------------------------------------------------------------------
# Generate one long video for a given method and base_seed
# ---------------------------------------------------------------------------

def generate(method: str, base_seed: int, full_ctrl: torch.Tensor, use_camera: bool):
    """
    method: "naive" | "chain" | "antidrift"
    Returns [1,3,T,H,W] float tensor.
    """
    all_chunks = []
    anchor_pil = None

    for k in range(num_chunks):
        frame_start = k * (chunk_video_length - 1)
        frame_end   = frame_start + chunk_video_length
        ctrl_chunk  = full_ctrl[:, :, frame_start:frame_end]
        seed_k      = base_seed + k

        if k == 0:
            chunk = _run_chunk(ctrl_chunk, None, None, seed_k, use_camera)
            anchor_pil = _to_pil(chunk[0, :, 0])
            all_chunks.append(chunk)

        else:
            prev = all_chunks[-1]
            tail = prev[:, :, -1:]   # [1,3,1,H,W]

            if method == "naive":
                # No inter-chunk conditioning at all
                start_img  = None
                clip_img   = None

            elif method == "chain":
                # Basic tail-frame chaining, no noise, no anchor
                start_img  = tail.clone()
                clip_img   = None

            else:  # antidrift
                # Noisy tail + first-frame clip anchor
                start_img  = (tail + noise_aug_strength * torch.randn_like(tail)).clamp(0, 1)
                clip_img   = anchor_pil

            chunk = _run_chunk(ctrl_chunk, start_img, clip_img, seed_k, use_camera)
            all_chunks.append(chunk[:, :, 1:])  # skip conditioned frame 0

    return torch.cat(all_chunks, dim=2)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------
chunk_video_length = _snap(chunk_video_length)
total_frames = chunk_video_length + (num_chunks - 1) * (chunk_video_length - 1)

with torch.no_grad():
    # Load control video once
    if control_camera_txt is not None:
        full_ctrl  = (
            process_pose_file(control_camera_txt, sample_size[1], sample_size[0])
            [:total_frames].permute([3, 0, 1, 2]).unsqueeze(0)
        )
        use_camera = True
    else:
        full_ctrl, _, _, _ = get_video_to_video_latent(
            control_video, video_length=total_frames,
            sample_size=sample_size, fps=fps, ref_image=None,
        )
        use_camera = False

    if enable_riflex:
        latent_frames = (chunk_video_length - 1) // vae.config.temporal_compression_ratio + 1
        pipeline.transformer.enable_riflex(k=riflex_k, L_test=latent_frames)

    for method in METHODS:
        os.makedirs(os.path.join(SAVE_ROOT, method), exist_ok=True)

    for i in range(NUM_SEEDS):
        seed = BASE_SEED + i
        print(f"\n=== Seed {seed} ({i+1}/{NUM_SEEDS}) ===")

        for method in METHODS:
            print(f"  [{method}] generating …")
            video = generate(method, seed, full_ctrl, use_camera)
            out_path = os.path.join(SAVE_ROOT, method, f"seed_{seed:04d}.mp4")
            save_videos_grid(video, out_path, fps=fps)
            print(f"  [{method}] saved → {out_path}  ({video.shape[2]} frames)")

print(f"\nDone. Results in: {SAVE_ROOT}/")
