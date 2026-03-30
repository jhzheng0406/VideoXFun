"""
Usage:
    python make_antidrift_train_script.py

Reads train_control.py, applies three targeted patches for Helios-style
anti-drifting training, writes train_control_antidrift.py.
The original train_control.py is never modified.

What changes:
  [PATCH 1]  Add --antidrift_noise_strength arg (after --control_ref_image).
  [PATCH 2]  collate_fn: add "antidrift" branch for ref/clip frame selection.
             Uses frame-0 of the current clip as the "prev-chunk tail" ref,
             and frame-0 as the CLIP anchor.  10% of samples simulate chunk-0
             (zeros ref = T2V / pure control).
  [PATCH 3]  Training loop: when is_antidrift, add Gaussian noise to the
             encoded ref latent before conditioning (noise aug on tail frame).
             Skip the clip_idx!=0 zeroing-out logic for antidrift samples.
"""

import os, sys, textwrap

SRC = os.path.join(os.path.dirname(__file__), "train_control.py")
DST = os.path.join(os.path.dirname(__file__), "train_control_antidrift.py")

with open(SRC, "r") as f:
    src = f.read()

# ─────────────────────────────────────────────────────────────────
# PATCH 1 — add --antidrift_noise_strength argument
# ─────────────────────────────────────────────────────────────────
OLD1 = '''\
    parser.add_argument(
        "--control_ref_image",
        type=str,
        default="first_frame",
        help=(
            'The format of training data. Support `"first_frame"`'
            ' (default), `"random"`.'
        ),
    )'''

NEW1 = '''\
    parser.add_argument(
        "--control_ref_image",
        type=str,
        default="first_frame",
        help=(
            'The format of training data. Support `"first_frame"`'
            ' (default), `"random"`, `"antidrift"`.'
        ),
    )
    parser.add_argument(
        "--antidrift_noise_strength",
        type=float,
        default=0.04,
        help=(
            "Std of Gaussian noise added to the tail-frame ref latent "
            "in antidrift mode (control_ref_image=antidrift). "
            "Matches the noise_aug_strength used at inference."
        ),
    )'''

assert OLD1 in src, "PATCH 1 anchor not found — train_control.py may have changed."
src = src.replace(OLD1, NEW1, 1)

# ─────────────────────────────────────────────────────────────────
# PATCH 2 — collate_fn: new "antidrift" branch + is_antidrift key
# ─────────────────────────────────────────────────────────────────

# 2a — add is_antidrift to new_examples
OLD2A = '''\
            # Used in Control Ref Mode
            if args.train_mode != "control":
                new_examples["ref_pixel_values"] = []
                new_examples["clip_pixel_values"] = []
                new_examples["clip_idx"] = []'''

NEW2A = '''\
            # Used in Control Ref Mode
            if args.train_mode != "control":
                new_examples["ref_pixel_values"] = []
                new_examples["clip_pixel_values"] = []
                new_examples["clip_idx"] = []
                new_examples["is_antidrift"] = []  # [ANTIDRIFT]'''

assert OLD2A in src, "PATCH 2a anchor not found."
src = src.replace(OLD2A, NEW2A, 1)

# 2b — the ref/clip selection block inside the per-example loop
OLD2B = '''\
                if args.train_mode != "control":
                    if args.control_ref_image == "first_frame":
                        clip_index = 0
                    else:
                        def _create_special_list(length):
                            if length == 1:
                                return [1.0]
                            if length >= 2:
                                first_element = 0.40
                                remaining_sum = 1.0 - first_element
                                other_elements_value = remaining_sum / (length - 1)
                                special_list = [first_element] + [other_elements_value] * (length - 1)
                                return special_list
                        number_list_prob = np.array(_create_special_list(len(new_examples["pixel_values"][-1])))
                        clip_index = np.random.choice(list(range(len(new_examples["pixel_values"][-1]))), p = number_list_prob)
                    new_examples["clip_idx"].append(clip_index)

                    ref_pixel_values = new_examples["pixel_values"][-1][clip_index].unsqueeze(0)
                    new_examples["ref_pixel_values"].append(ref_pixel_values)

                    clip_pixel_values = new_examples["pixel_values"][-1][clip_index].permute(1, 2, 0).contiguous()
                    clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
                    new_examples["clip_pixel_values"].append(clip_pixel_values)'''

NEW2B = '''\
                if args.train_mode != "control":
                    # ── [ANTIDRIFT] ──────────────────────────────────────────────
                    if args.control_ref_image == "antidrift":
                        # Frame-0 of the current clip IS the shared overlap frame
                        # between the previous chunk and the current chunk in a
                        # sliding-window scenario, so it serves as the "tail ref".
                        # 10% of samples simulate chunk-0 (no previous chunk → ref=0).
                        _ad_rng = rng if rng is not None else np.random
                        is_first_chunk_sim = _ad_rng.random() < 0.10
                        if is_first_chunk_sim:
                            ref_pixel_values = torch.zeros_like(
                                new_examples["pixel_values"][-1][0:1]
                            )
                            new_examples["clip_idx"].append(0)       # will be zeroed below
                            new_examples["is_antidrift"].append(False)
                        else:
                            ref_pixel_values = new_examples["pixel_values"][-1][0:1].clone()
                            new_examples["clip_idx"].append(-1)      # sentinel: skip zeroing
                            new_examples["is_antidrift"].append(True)
                        new_examples["ref_pixel_values"].append(ref_pixel_values)
                        # CLIP anchor = frame-0 (same frame; noise aug at encode time)
                        clip_pixel_values = new_examples["pixel_values"][-1][0].permute(1, 2, 0).contiguous()
                        clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
                        new_examples["clip_pixel_values"].append(clip_pixel_values)
                    # ── [/ANTIDRIFT] ─────────────────────────────────────────────
                    elif args.control_ref_image == "first_frame":
                        clip_index = 0
                        new_examples["clip_idx"].append(clip_index)
                        new_examples["is_antidrift"].append(False)

                        ref_pixel_values = new_examples["pixel_values"][-1][clip_index].unsqueeze(0)
                        new_examples["ref_pixel_values"].append(ref_pixel_values)

                        clip_pixel_values = new_examples["pixel_values"][-1][clip_index].permute(1, 2, 0).contiguous()
                        clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
                        new_examples["clip_pixel_values"].append(clip_pixel_values)
                    else:
                        def _create_special_list(length):
                            if length == 1:
                                return [1.0]
                            if length >= 2:
                                first_element = 0.40
                                remaining_sum = 1.0 - first_element
                                other_elements_value = remaining_sum / (length - 1)
                                special_list = [first_element] + [other_elements_value] * (length - 1)
                                return special_list
                        number_list_prob = np.array(_create_special_list(len(new_examples["pixel_values"][-1])))
                        clip_index = np.random.choice(list(range(len(new_examples["pixel_values"][-1]))), p = number_list_prob)
                        new_examples["clip_idx"].append(clip_index)
                        new_examples["is_antidrift"].append(False)

                        ref_pixel_values = new_examples["pixel_values"][-1][clip_index].unsqueeze(0)
                        new_examples["ref_pixel_values"].append(ref_pixel_values)

                        clip_pixel_values = new_examples["pixel_values"][-1][clip_index].permute(1, 2, 0).contiguous()
                        clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
                        new_examples["clip_pixel_values"].append(clip_pixel_values)'''

assert OLD2B in src, "PATCH 2b anchor not found."
src = src.replace(OLD2B, NEW2B, 1)

# 2c — propagate is_antidrift when stacking batch tensors
OLD2C = '''\
            if args.train_mode != "control":
                new_examples["ref_pixel_values"] = torch.stack([example for example in new_examples["ref_pixel_values"]])
                new_examples["clip_pixel_values"] = torch.stack([example for example in new_examples["clip_pixel_values"]])
                new_examples["clip_idx"] = torch.tensor(new_examples["clip_idx"])'''

NEW2C = '''\
            if args.train_mode != "control":
                new_examples["ref_pixel_values"] = torch.stack([example for example in new_examples["ref_pixel_values"]])
                new_examples["clip_pixel_values"] = torch.stack([example for example in new_examples["clip_pixel_values"]])
                new_examples["clip_idx"] = torch.tensor(new_examples["clip_idx"])
                new_examples["is_antidrift"] = torch.tensor(new_examples["is_antidrift"], dtype=torch.bool)  # [ANTIDRIFT]'''

assert OLD2C in src, "PATCH 2c anchor not found."
src = src.replace(OLD2C, NEW2C, 1)

# ─────────────────────────────────────────────────────────────────
# PATCH 3 — training loop: noise aug + skip zeroing for antidrift
# ─────────────────────────────────────────────────────────────────

# 3a — load is_antidrift from batch (alongside ref/clip)
OLD3A = '''\
                if args.train_mode != "control":
                    ref_pixel_values = batch["ref_pixel_values"].cpu()
                    ref_pixel_values = rearrange(ref_pixel_values, "b f c h w -> b c f h w")'''

NEW3A = '''\
                if args.train_mode != "control":
                    ref_pixel_values = batch["ref_pixel_values"].cpu()
                    ref_pixel_values = rearrange(ref_pixel_values, "b f c h w -> b c f h w")
                    is_antidrift_batch = batch.get("is_antidrift", None)  # [ANTIDRIFT]'''

assert OLD3A in src, "PATCH 3a anchor not found."
src = src.replace(OLD3A, NEW3A, 1)

# 3b — in the training loop, replace the zeroing + ref encoding block
OLD3B = '''\
                    if args.train_mode != "control":
                        ref_latents = _batch_encode_vae(ref_pixel_values)
                        if args.add_full_ref_image_in_self_attention:
                            full_ref = ref_latents[:, :, 0].clone()

                        ref_latents_conv_in = torch.zeros_like(latents).to(ref_latents.device, ref_latents.dtype)
                        ref_latents_conv_in[:, :, :1] = ref_latents
                        for bs_index in range(ref_latents.size()[0]):
                            if rng is None:
                                zero_init_ref_latents_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                            else:
                                zero_init_ref_latents_conv_in = rng.choice([0, 1], p = [0.90, 0.10])

                            if clip_idx[bs_index] != 0 or (zero_init_ref_latents_conv_in and latents.size()[1] != 1):
                                ref_latents_conv_in[bs_index, :, :1] = ref_latents_conv_in[bs_index, :, :1] * 0'''

NEW3B = '''\
                    if args.train_mode != "control":
                        ref_latents = _batch_encode_vae(ref_pixel_values)
                        if args.add_full_ref_image_in_self_attention:
                            full_ref = ref_latents[:, :, 0].clone()

                        ref_latents_conv_in = torch.zeros_like(latents).to(ref_latents.device, ref_latents.dtype)
                        ref_latents_conv_in[:, :, :1] = ref_latents
                        for bs_index in range(ref_latents.size()[0]):
                            if rng is None:
                                zero_init_ref_latents_conv_in = np.random.choice([0, 1], p = [0.90, 0.10])
                            else:
                                zero_init_ref_latents_conv_in = rng.choice([0, 1], p = [0.90, 0.10])

                            # ── [ANTIDRIFT] ──────────────────────────────────────────
                            _is_ad = (
                                is_antidrift_batch is not None
                                and is_antidrift_batch[bs_index].item()
                            )
                            if _is_ad:
                                # Add noise to the tail-frame ref latent (matches
                                # noise_aug_strength used at inference).
                                noise_aug = args.antidrift_noise_strength
                                if noise_aug > 0:
                                    ref_latents_conv_in[bs_index, :, :1] = (
                                        ref_latents_conv_in[bs_index, :, :1]
                                        + noise_aug * torch.randn_like(
                                            ref_latents_conv_in[bs_index, :, :1]
                                        )
                                    )
                                # CFG-style dropout on the tail ref (10% chance → zeros)
                                if rng is None:
                                    drop_ref = np.random.random() < 0.10
                                else:
                                    drop_ref = rng.random() < 0.10
                                if drop_ref:
                                    ref_latents_conv_in[bs_index, :, :1] = 0
                            # ── [/ANTIDRIFT] ─────────────────────────────────────────
                            elif clip_idx[bs_index] != 0 or (zero_init_ref_latents_conv_in and latents.size()[1] != 1):
                                ref_latents_conv_in[bs_index, :, :1] = ref_latents_conv_in[bs_index, :, :1] * 0'''

assert OLD3B in src, "PATCH 3b anchor not found."
src = src.replace(OLD3B, NEW3B, 1)

# ─────────────────────────────────────────────────────────────────
# Write output
# ─────────────────────────────────────────────────────────────────
header = textwrap.dedent("""\
    # ============================================================
    # AUTO-GENERATED by make_antidrift_train_script.py
    # DO NOT EDIT DIRECTLY — re-run the generator instead.
    #
    # Differences from train_control.py:
    #   PATCH 1: --antidrift_noise_strength arg
    #   PATCH 2: control_ref_image="antidrift" data format in collate_fn
    #   PATCH 3: noise aug + skip-zeroing for antidrift samples in training loop
    # ============================================================

""")

with open(DST, "w") as f:
    f.write(header + src)

print(f"Written: {DST}")
print("Run it with --control_ref_image antidrift --antidrift_noise_strength 0.04")
