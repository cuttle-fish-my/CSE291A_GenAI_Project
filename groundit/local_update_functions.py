import torch

@torch.no_grad()
def MainBranch(prompt_args, misc_args, latents, pipe):
    """
    Main branch for processing latents with a noise prediction model and optional guidance.

    Args:
        prompt_args (dict): Contains prompt-related arguments such as embeddings and attention masks.
        misc_args (dict): Miscellaneous arguments such as guidance scale, timesteps, and configuration.
        latents (torch.Tensor): Latent tensor to process.
        pipe: The pipeline object containing the scheduler and transformer.

    Returns:
        torch.Tensor: Updated latents after processing.
    """
    # Extract arguments from dictionaries
    prompt_embeds = prompt_args["prompt_embeds"]
    prompt_attention_mask = prompt_args["prompt_attention_mask"]
    added_cond_kwargs = prompt_args["added_cond_kwargs"]

    do_cfg = misc_args["do_cfg"]
    guidance_scale = misc_args["guidance_scale"]
    extra_step_kwargs = misc_args["extra_step_kwargs"]
    t = misc_args["t"]
    latent_channels = misc_args["latent_channels"]

    # Prepare latent model input
    latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
    latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

    # Process the current timestep
    current_timestep = pipe._timestep_process(
        t, 
        latent_model_input.device, 
        latent_model_input.shape[0]
    )

    # Predict noise model output
    noise_pred, _, _ = pipe.transformer(
        latent_model_input,
        encoder_hidden_states=prompt_embeds,
        encoder_attention_mask=prompt_attention_mask,
        timestep=current_timestep,
        added_cond_kwargs=added_cond_kwargs,
        return_dict=False,
        return_attn_maps=False,  # GrounDiT flag
        is_object_branch=False,  # GrounDiT flag
    )

    # Perform classifier-free guidance (CFG)
    if do_cfg:
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

    # Adjust noise prediction for learned sigma
    if pipe.transformer.config.out_channels // 2 == latent_channels:
        noise_pred = noise_pred.chunk(2, dim=1)[0]

    # Compute previous latents (x_t -> x_t-1)
    latents = pipe.scheduler.step(
        noise_pred, t, latents, 
        **extra_step_kwargs, 
        return_dict=False
    )[0]

    return latents

@torch.no_grad()
def ObjectBranch(object_image_args, local_patch_args, phrase_args, misc_args, latents, pipe):
    # Get all the arguments #####################################################################
    object_image_latents_list = object_image_args["object_image_latents_list"]
    obj_img_scheduler_list = object_image_args["obj_img_scheduler_list"]
    obj_img_added_cond_kwrags_list = object_image_args["obj_img_added_cond_kwrags_list"]

    # Support both bbox and mask modes
    all_bbox_coord_in_latent_space = local_patch_args.get("all_bbox_coord_in_latent_space")
    all_mask_coord_in_latent_space = local_patch_args.get("all_mask_coord_in_latent_space")
    
    # Determine which coordinate list to use
    if all_mask_coord_in_latent_space is not None:
        coord_list = all_mask_coord_in_latent_space
        use_mask_mode = True
    else:
        coord_list = all_bbox_coord_in_latent_space
        use_mask_mode = False
    
    local_patch_scheduler_list = local_patch_args["local_patch_scheduler_list"]

    phrase_embeds_list = phrase_args["phrase_embeds_list"]
    phrase_attention_mask_list = phrase_args["phrase_attention_mask_list"]

    do_cfg = misc_args["do_cfg"]
    guidance_scale = misc_args["guidance_scale"]
    extra_step_kwargs = misc_args["extra_step_kwargs"]
    t = misc_args["t"]
    latent_channels = misc_args["latent_channels"]
    ################################################################################################

    local_patch_latent_list = dict()
    zips = enumerate(zip(object_image_latents_list, obj_img_scheduler_list, obj_img_added_cond_kwrags_list, coord_list, 
                            local_patch_scheduler_list, phrase_embeds_list, phrase_attention_mask_list)) 
    
    for phrase_idx, zips_item in zips:
        phrase_embeds = zips_item[5]
        phrase_attention_mask = zips_item[6]
        
        # Both mask and bbox modes use the same format: list of coordinates per phrase
        zipss = enumerate(zip(zips_item[0], zips_item[1], zips_item[2], zips_item[3], zips_item[4]))
        
        for inner_idx, zipss_item in zipss:
            object_image_latent = zipss_item[0]
            obj_img_scheduler = zipss_item[1]
            added_cond_kwargs_obj = zipss_item[2]
            local_patch_coord = zipss_item[3]
            local_patch_scheduler = zipss_item[4]

            latent_obj_input = torch.cat([object_image_latent] * 2) if do_cfg else object_image_latent
            latent_obj_input = obj_img_scheduler.scale_model_input(latent_obj_input, t)

            local_patch_ul_x, local_patch_ul_y = local_patch_coord[0], local_patch_coord[1]
            local_patch_lr_x, local_patch_lr_y = local_patch_coord[2] + 1, local_patch_coord[3] + 1

            local_patch_latent = latents[:, :, local_patch_ul_y:local_patch_lr_y, local_patch_ul_x:local_patch_lr_x].clone()
            local_patch_latent_input = torch.cat([local_patch_latent] * 2) if do_cfg else local_patch_latent
            local_patch_latent_input = local_patch_scheduler.scale_model_input(local_patch_latent_input, t)

            current_timestep = pipe._timestep_process(t, latent_obj_input.device, latent_obj_input.shape[0])

            noise_pred_obj_img, _, noise_pred_local_patch = pipe.transformer(
                latent_obj_input,
                encoder_hidden_states=phrase_embeds,
                encoder_attention_mask=phrase_attention_mask,
                timestep=current_timestep,
                added_cond_kwargs=added_cond_kwargs_obj,
                return_dict=False,
                # >>> GrounDiT
                return_attn_maps = False,
                is_object_branch = True,
                local_patch_latent_input = local_patch_latent_input,
                # <<< GrounDiT
            )

            # perform guidance
            if do_cfg:
                # perform guidance on Object Image
                noise_pred_obj_img_uncond, noise_pred_obj_img_text = noise_pred_obj_img.chunk(2)
                noise_pred_obj_img = noise_pred_obj_img_uncond + guidance_scale * (noise_pred_obj_img_text - noise_pred_obj_img_uncond)
                # perform guidance on Local Patch
                noise_pred_local_patch_uncond, noise_pred_local_patch_text = noise_pred_local_patch.chunk(2)
                noise_pred_local_patch = noise_pred_local_patch_uncond + guidance_scale * (noise_pred_local_patch_text - noise_pred_local_patch_uncond)
            # learned sigma
            if pipe.transformer.config.out_channels // 2 == latent_channels:
                noise_pred_obj_img = noise_pred_obj_img.chunk(2, dim=1)[0]
                noise_pred_local_patch = noise_pred_local_patch.chunk(2, dim=1)[0]
            else:
                noise_pred_obj_img = noise_pred_obj_img
                noise_pred_local_patch = noise_pred_local_patch
            # compute previous less noisy image for Object Image and Local Patch
            object_image_latents_list[phrase_idx][inner_idx] = obj_img_scheduler.step(noise_pred_obj_img, t, object_image_latent, **extra_step_kwargs, return_dict=False)[0]
            local_patch_latent_list[f'{phrase_idx}_{inner_idx}'] = local_patch_scheduler.step(noise_pred_local_patch, t, local_patch_latent, **extra_step_kwargs, return_dict = False)[0].clone()
    return local_patch_latent_list

@torch.no_grad()
def NoisyPatchTransplantation(latents, local_patch_latent_list, all_bbox_coord_in_latent_space=None, 
                              all_mask_coord_in_latent_space=None, all_mask_tensors=None):
    """
    Transplant noisy local patch latents into the global noisy image.
    Supports both bbox-based and mask-based transplantation.

    Args:
        latents (torch.Tensor): The global noisy image to update.
        local_patch_latent_list (dict): A dictionary mapping patch indices to local patch latents.
        all_bbox_coord_in_latent_space (list, optional): Bounding box coordinates in latent space (bbox mode).
        all_mask_coord_in_latent_space (list, optional): Mask coordinates in latent space (mask mode).
        all_mask_tensors (list, optional): List of binary mask tensors (H, W) in latent space (mask mode).

    Returns:
        None: The input `latents` tensor is updated in place.
    """
    # Determine mode: mask-based or bbox-based
    use_mask_mode = all_mask_tensors is not None and len(all_mask_tensors) > 0
    
    if use_mask_mode:
        # Mask-based transplantation
        for phrase_idx, mask_tensor in enumerate(all_mask_tensors):
            # Get the local patch latent (assuming single mask per phrase for now)
            # If multiple masks per phrase, need to handle inner_idx
            inner_idx = 0
            key = f'{phrase_idx}_{inner_idx}'
            
            if key not in local_patch_latent_list:
                continue
            
            # Get bounding box coordinates for extracting the patch
            # all_mask_coord_in_latent_space format: [[[ul_x, ul_y, lr_x, lr_y]], ...]
            if all_mask_coord_in_latent_space is not None and phrase_idx < len(all_mask_coord_in_latent_space):
                # Extract coordinates from nested list format
                coord_list = all_mask_coord_in_latent_space[phrase_idx]
                if len(coord_list) > 0 and inner_idx < len(coord_list):
                    coord = coord_list[inner_idx]
                    ul_x, ul_y = coord[0], coord[1]
                    lr_x, lr_y = coord[2] + 1, coord[3] + 1
                else:
                    # Fallback: compute bbox from mask
                    coords = torch.nonzero(mask_tensor > 0.5, as_tuple=False)
                    if len(coords) == 0:
                        continue
                    y_coords = coords[:, 0]
                    x_coords = coords[:, 1]
                    ul_y, ul_x = y_coords.min().item(), x_coords.min().item()
                    lr_y, lr_x = y_coords.max().item() + 1, x_coords.max().item() + 1
            else:
                # Fallback: compute bbox from mask
                coords = torch.nonzero(mask_tensor > 0.5, as_tuple=False)
                if len(coords) == 0:
                    continue
                y_coords = coords[:, 0]
                x_coords = coords[:, 1]
                ul_y, ul_x = y_coords.min().item(), x_coords.min().item()
                lr_y, lr_x = y_coords.max().item() + 1, x_coords.max().item() + 1
            
            # Get latents for the current region
            local_patch_latent = local_patch_latent_list[key]
            bbox_latents_from_main_branch = latents[:, :, ul_y:lr_y, ul_x:lr_x].clone()
            
            # Resize mask to match the bbox region if needed
            mask_region = mask_tensor[ul_y:lr_y, ul_x:lr_x]
            if mask_region.shape[0] != local_patch_latent.shape[2] or mask_region.shape[1] != local_patch_latent.shape[3]:
                # Resize mask to match local_patch_latent size
                mask_region = mask_region.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                mask_region = torch.nn.functional.interpolate(
                    mask_region, 
                    size=(local_patch_latent.shape[2], local_patch_latent.shape[3]), 
                    mode='nearest'
                ).squeeze(0).squeeze(0)  # (H, W)
            
            # Ensure mask is binary and expand dimensions for broadcasting
            mask_region = (mask_region > 0.5).float()
            mask_region = mask_region.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            
            # Resize local_patch_latent to match bbox region if needed
            if local_patch_latent.shape[2] != bbox_latents_from_main_branch.shape[2] or \
               local_patch_latent.shape[3] != bbox_latents_from_main_branch.shape[3]:
                local_patch_latent = torch.nn.functional.interpolate(
                    local_patch_latent,
                    size=(bbox_latents_from_main_branch.shape[2], bbox_latents_from_main_branch.shape[3]),
                    mode='bilinear',
                    align_corners=False
                )
                # Update mask_region to match
                mask_region = mask_tensor[ul_y:lr_y, ul_x:lr_x]
                mask_region = (mask_region > 0.5).float()
                mask_region = mask_region.unsqueeze(0).unsqueeze(0)
            
            # Combine latents using mask: only update mask region
            mfd_weight = 1.0
            bbox_latents_updated = (
                local_patch_latent * mfd_weight * mask_region
                + bbox_latents_from_main_branch * (1 - mask_region * mfd_weight)
            )
            
            # Update global latents with the combined result
            latents[:, :, ul_y:lr_y, ul_x:lr_x] = bbox_latents_updated
    
    else:
        # Bbox-based transplantation (backward compatibility)
        if all_bbox_coord_in_latent_space is None:
            return
        
        for phrase_idx, bbox_coords_in_latent_space in enumerate(all_bbox_coord_in_latent_space):
            for inner_idx, local_patch_coord in enumerate(bbox_coords_in_latent_space):
                # Extract bounding box coordinates
                ul_x, ul_y = local_patch_coord[0], local_patch_coord[1]
                lr_x, lr_y = local_patch_coord[2] + 1, local_patch_coord[3] + 1

                # Get latents for the current bounding box
                bbox_latents_from_mfd = local_patch_latent_list[f'{phrase_idx}_{inner_idx}']
                bbox_latents_from_main_branch = latents[:, :, ul_y:lr_y, ul_x:lr_x].clone()

                # Combine latents from main branch and local patch
                mfd_weight = 1.0
                bbox_latents_updated = (
                    bbox_latents_from_mfd * mfd_weight 
                    + bbox_latents_from_main_branch * (1 - mfd_weight)
                )

                # Update global latents with the combined result
                latents[:, :, ul_y:lr_y, ul_x:lr_x] = bbox_latents_updated