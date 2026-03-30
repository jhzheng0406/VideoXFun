"""
Long video generation with Helios-style anti-drifting for Wan2.1-Fun-Control.

Strategy (simplified Helios, control variant):
  - Load the full control video once; slice it per chunk.
  - Chunk 0: standard control-to-video, no start_image (unless user sets one).
  - Chunk k (k>0):
      * start_image — augmented tail (last frame of prev chunk + Gaussian noise).
      * clip_image  — anchor (first generated frame, PIL), kept clean for
                      CLIP-level semantic consistency.
      * control_video — slice of the full control sequence for this chunk.
  - Concatenate: chunk 0 fully, chunks 1+ skipping the first frame
    (which is the conditioned tail frame, already present at the end of chunk k-1).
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
from videox_fun.utils.lora_utils import merge_lora, unmerge_lora
from videox_fun.utils.utils import (filter_kwargs, get_image_latent,
                                    get_video_to_video_latent,
                                    save_videos_grid)
from videox_fun.utils.fm_solvers import FlowDPMSolverMultistepScheduler
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

# ---------------------------------------------------------------------------
# GPU / distributed config
# ---------------------------------------------------------------------------
GPU_memory_mode  = "sequential_cpu_offload"
ulysses_degree   = 1
ring_degree      = 1
fsdp_dit         = False
fsdp_text_encoder = True
compile_dit      = False

# ---------------------------------------------------------------------------
# TeaCache
# ---------------------------------------------------------------------------
enable_teacache      = True
teacache_threshold   = 0.10
num_skip_start_steps = 5
teacache_offload     = False

# ---------------------------------------------------------------------------
# CFG skip / RIFLEx
# ---------------------------------------------------------------------------
cfg_skip_ratio = 0
enable_riflex  = False
riflex_k       = 6

# ---------------------------------------------------------------------------
# Model paths
# ---------------------------------------------------------------------------
config_path  = "config/wan2.1/wan_civitai.yaml"
model_name   = "models/Diffusion_Transformer/Wan2.1-Fun-V1.1-1.3B-Control"

transformer_path = "/mnt/vita/scratch/vita-students/users/jinghao/code/VideoX-Fun/models/Personalized_Model/output_dir_wan2.1_fun_control_antidrift/checkpoint-4600/transformer/diffusion_pytorch_model.safetensors"
# transformer_path = None
vae_path         = None
lora_path        = None

# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------
sampler_name = "Flow"
shift        = 3   # 3 for 480p, 5 for 720p

# ---------------------------------------------------------------------------
# Generation params
# ---------------------------------------------------------------------------
sample_size        = [832, 480]
# Frames per chunk (must satisfy (L-1) % 4 == 0, e.g. 49, 81, …).
chunk_video_length = 49
# Total chunks. Final video = chunk_video_length + (num_chunks-1)*(chunk_video_length-1) frames.
num_chunks         = 10
# Gaussian noise std added to the tail frame before use as start_image.
noise_aug_strength = 0.03
# Whether to pass the first generated frame as clip_image (CLIP-level anchor).
use_clip_anchor    = True

fps            = 16
weight_dtype   = torch.bfloat16

# Control video (pose / depth / etc.)  — must be long enough for all chunks.
control_video      = "asset/pose_loop.mp4"
control_camera_txt = None     # set to a txt path to use camera control instead
# Optional start image for the very first chunk.
start_image        = None

prompt = (
    "在这个阳光明媚的户外花园里，美女身穿一袭及膝的白色无袖连衣裙，裙摆在她轻盈的舞姿中轻柔地摆动，宛如一只翩翩起舞的蝴蝶。阳光透过树叶间洒下斑驳的光影，映衬出她柔和的脸庞和清澈的眼眸，显得格外优雅。仿佛每一个动作都在诉说着青春与活力，她在草地上旋转，裙摆随之飞扬，仿佛整个花园都因她的舞动而欢愉。周围五彩缤纷的花朵在微风中摇曳，玫瑰、菊花、百合，各自释放出阵阵香气，营造出一种轻松而愉快的氛围。"
)
negative_prompt = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)
guidance_scale      = 6.0
seed                = 42
num_inference_steps = 50
lora_weight         = 0.55
save_path           = "samples/wan-videos-fun-long-trained-antidrift-control"

# ---------------------------------------------------------------------------
# Build pipeline  (identical to predict_v2v_control.py)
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
    if transformer_path.endswith("safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(transformer_path)
    else:
        state_dict = torch.load(transformer_path, map_location="cpu")
    state_dict = state_dict.get("state_dict", state_dict)
    m, u = transformer.load_state_dict(state_dict, strict=False)
    print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

vae = AutoencoderKLWan.from_pretrained(
    os.path.join(model_name, config["vae_kwargs"].get("vae_subpath", "vae")),
    additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
).to(weight_dtype)

if vae_path is not None:
    if vae_path.endswith("safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(vae_path)
    else:
        state_dict = torch.load(vae_path, map_location="cpu")
    state_dict = state_dict.get("state_dict", state_dict)
    vae.load_state_dict(state_dict, strict=False)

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

if ulysses_degree > 1 or ring_degree > 1:
    from functools import partial
    transformer.enable_multi_gpus_inference()
    if fsdp_dit:
        shard_fn = partial(shard_model, device_id=device, param_dtype=weight_dtype)
        pipeline.transformer = shard_fn(pipeline.transformer)
    if fsdp_text_encoder:
        shard_fn = partial(shard_model, device_id=device, param_dtype=weight_dtype)
        pipeline.text_encoder = shard_fn(pipeline.text_encoder)

if compile_dit:
    for i in range(len(pipeline.transformer.blocks)):
        pipeline.transformer.blocks[i] = torch.compile(pipeline.transformer.blocks[i])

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
if coefficients is not None:
    print(f"Enable TeaCache with threshold {teacache_threshold}.")
    pipeline.transformer.enable_teacache(
        coefficients, num_inference_steps, teacache_threshold,
        num_skip_start_steps=num_skip_start_steps, offload=teacache_offload,
    )

if cfg_skip_ratio is not None:
    pipeline.transformer.enable_cfg_skip(cfg_skip_ratio, num_inference_steps)

if lora_path is not None:
    pipeline = merge_lora(pipeline, lora_path, lora_weight,
                          device=device, dtype=weight_dtype)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _snap_length(length):
    """Snap to (4k+1) as required by the Wan VAE."""
    tc = vae.config.temporal_compression_ratio
    return int((length - 1) // tc * tc) + 1


def _tensor_to_pil(frame_tensor):
    """Convert a [3, H, W] float32 [0,1] tensor to a PIL Image."""
    arr = (frame_tensor.cpu().float().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))


# ---------------------------------------------------------------------------
# Load full control video / camera data once
# ---------------------------------------------------------------------------
chunk_video_length = _snap_length(chunk_video_length)
total_video_length = chunk_video_length + (num_chunks - 1) * (chunk_video_length - 1)

with torch.no_grad():
    if control_camera_txt is not None:
        full_control_video = process_pose_file(
            control_camera_txt, sample_size[1], sample_size[0]
        )
        # shape: [T, H, W, 3] → [1, 3, T, H, W]
        full_control_video = (
            full_control_video[:total_video_length]
            .permute([3, 0, 1, 2])
            .unsqueeze(0)
        )
        use_camera = True
    else:
        full_control_video, _, _, _ = get_video_to_video_latent(
            control_video,
            video_length=total_video_length,
            sample_size=sample_size,
            fps=fps,
            ref_image=None,
        )
        use_camera = False

    # Optional user-supplied start image for chunk 0
    chunk0_start_image = None
    chunk0_clip_image  = None
    if start_image is not None:
        chunk0_start_image = get_image_latent(start_image, sample_size=sample_size)
        chunk0_clip_image  = Image.open(start_image).convert("RGB")

    latent_frames = (chunk_video_length - 1) // vae.config.temporal_compression_ratio + 1
    if enable_riflex:
        pipeline.transformer.enable_riflex(k=riflex_k, L_test=latent_frames)

    # ---------------------------------------------------------------------------
    # Chunk generation loop
    # ---------------------------------------------------------------------------
    all_chunks = []
    anchor_pil = None  # PIL Image of the first generated frame (clip-level anchor)

    for k in range(num_chunks):
        is_first_chunk = (k == 0)
        print(f"Generating chunk {k+1}/{num_chunks} ...")

        # -- reset TeaCache state between chunks --
        if not is_first_chunk and coefficients is not None:
            pipeline.transformer.enable_teacache(
                coefficients, num_inference_steps, teacache_threshold,
                num_skip_start_steps=num_skip_start_steps, offload=teacache_offload,
            )

        # -- slice control video for this chunk --
        frame_start = k * (chunk_video_length - 1)
        frame_end   = frame_start + chunk_video_length
        ctrl_chunk  = full_control_video[:, :, frame_start:frame_end]

        if use_camera:
            ctrl_video_arg        = None
            ctrl_camera_video_arg = ctrl_chunk
        else:
            ctrl_video_arg        = ctrl_chunk
            ctrl_camera_video_arg = None

        # -- conditioning frames --
        if is_first_chunk:
            chunk_start_image = chunk0_start_image
            chunk_clip_image  = chunk0_clip_image
        else:
            prev_chunk = all_chunks[-1]          # [1, 3, F, H, W] float in [0,1]
            tail_frame = prev_chunk[:, :, -1:]   # [1, 3, 1, H, W]

            # Augment tail frame before using as start_image
            if noise_aug_strength > 0:
                tail_aug = (tail_frame + noise_aug_strength * torch.randn_like(tail_frame)).clamp(0, 1)
            else:
                tail_aug = tail_frame.clone()

            chunk_start_image = tail_aug
            chunk_clip_image  = anchor_pil if use_clip_anchor else None

        generator = torch.Generator(device=device).manual_seed(seed + k)
        chunk = pipeline(
            prompt,
            num_frames=chunk_video_length,
            negative_prompt=negative_prompt,
            height=sample_size[0],
            width=sample_size[1],
            generator=generator,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            control_video=ctrl_video_arg,
            control_camera_video=ctrl_camera_video_arg,
            start_image=chunk_start_image,
            clip_image=chunk_clip_image,
            shift=shift,
        ).videos  # [1, 3, F, H, W] float in [0,1]

        if is_first_chunk:
            # Save first generated frame as CLIP-level anchor for subsequent chunks
            anchor_pil = _tensor_to_pil(chunk[0, :, 0])
            all_chunks.append(chunk)
        else:
            # Skip frame 0: it is the conditioned tail from the previous chunk
            all_chunks.append(chunk[:, :, 1:])

    sample = torch.cat(all_chunks, dim=2)
    print(f"Total generated frames: {sample.shape[2]}")

if lora_path is not None:
    pipeline = unmerge_lora(pipeline, lora_path, lora_weight,
                            device=device, dtype=weight_dtype)


def save_results():
    os.makedirs(save_path, exist_ok=True)
    index = len(os.listdir(save_path)) + 1
    prefix = str(index).zfill(8)
    video_path = os.path.join(save_path, prefix + ".mp4")
    save_videos_grid(sample, video_path, fps=fps)
    print(f"Saved to {video_path}")


if ulysses_degree * ring_degree > 1:
    import torch.distributed as dist
    if dist.get_rank() == 0:
        save_results()
else:
    save_results()
