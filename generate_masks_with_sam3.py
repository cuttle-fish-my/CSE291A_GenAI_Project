#!/usr/bin/env python3
"""
Script to generate segmentation masks using SAM3 based on phrases in config file.
"""

import json
import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path

# SAM3 imports
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def load_config(config_path):
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def ensure_dir(path):
    """Ensure directory exists, create if not."""
    dir_path = os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)


def to_numpy(x):
    """
    统一将 Tensor/List/Array 转为 numpy array。
    """
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def save_mask(mask, save_path):
    """Save mask as PNG image (expects uint8 0-255 numpy array)."""
    ensure_dir(save_path)
    # 确保是 0-255 的 uint8
    if mask.dtype != np.uint8:
        mask = (mask > 0.5).astype(np.uint8) * 255
    
    Image.fromarray(mask, mode='L').save(save_path)
    print(f"Saved mask to: {save_path}")

def find_best_mask(masks, boxes, scores, image_shape):
    """
    Find the best mask based on scores, robustly handling shapes.
    """
    # 1. 统一转为 Numpy，避免后续复杂的 isinstance 判断
    masks_np = to_numpy(masks)
    scores_np = to_numpy(scores)

    if masks_np is None or masks_np.size == 0:
        return None

    # 2. 找到最高分数的索引
    # 如果 scores 为空或不存在，默认取第一个
    if scores_np is None or scores_np.size == 0:
        best_idx = 0
    else:
        # flatten 之后取 argmax，这样无论 scores 是 (1, N) 还是 (N,) 都能处理
        best_idx = np.argmax(scores_np.flatten())

    # 3. 提取对应的 Mask
    # SAM 输出通常是 (N, H, W) 或 (1, N, H, W)。
    # 我们先 reshape 成 (-1, H, W) 这种扁平结构，然后直接用 index 取值
    # 注意：这里假设最后两维是 H, W
    try:
        if masks_np.ndim < 2:
            raise ValueError(f"Mask dimensions too small: {masks_np.shape}")
        
        # 将前面的所有维度 flatten，只保留最后两维 (H, W)
        # 例如 (1, 3, 1024, 1024) -> (3, 1024, 1024)
        flat_masks = masks_np.reshape(-1, masks_np.shape[-2], masks_np.shape[-1])
        
        # 防止索引越界 (比如 scores 长度和 masks 数量不一致的情况)
        best_idx = min(best_idx, flat_masks.shape[0] - 1)
        best_mask = flat_masks[best_idx]
        
    except Exception as e:
        print(f"  Warning: Shape error in find_best_mask: {masks_np.shape}, {e}")
        return None

    # 4. 后处理：Resize 和 二值化
    h, w = image_shape
    
    # 如果尺寸不匹配，进行 Resize
    if best_mask.shape != (h, w):
        # 必须先转 uint8 才能用 PIL resize (虽然 float 也可以，但 mask 建议用 nearest)
        # 使用 Image.NEAREST 保证 mask 边缘锐利
        mask_img = Image.fromarray((best_mask > 0.5).astype(np.uint8))
        mask_img = mask_img.resize((w, h), resample=Image.NEAREST)
        best_mask = np.array(mask_img)
    
    # 5. 返回标准的 uint8 (0-255) 数组
    return (best_mask > 0.5).astype(np.uint8) * 255


def generate_masks_for_single_image(processor, image_path, phrases, output_dir, image_name):
    """
    Generate masks for a single image with given phrases.
    
    Args:
        processor: SAM3 processor (already loaded)
        image_path: Path to input image
        phrases: List of phrases to segment
        output_dir: Directory to save masks
        image_name: Name of the image (for organizing output)
    
    Returns:
        dict: Mapping of phrase to mask path
    """
    print(f"\n{'='*60}")
    print(f"Processing image: {image_name}")
    print(f"Phrases to segment: {phrases}")
    print(f"{'='*60}")
    
    # Load image
    print(f"Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    image_shape = image.size[::-1]  # (height, width)
    print(f"Image shape: {image_shape}")
    
    # Set image in processor
    print("Setting image in processor...")
    inference_state = processor.set_image(image)
    
    # Create output directory for this image
    image_output_dir = os.path.join(output_dir, os.path.splitext(image_name)[0])
    os.makedirs(image_output_dir, exist_ok=True)
    
    # Generate masks for each phrase
    generated_masks = {}
    
    for phrase in phrases:
        print(f"\n  Processing phrase: '{phrase}'")
        
        try:
            # Reset prompts for each new phrase
            processor.reset_all_prompts(inference_state)
            
            # Set text prompt
            output = processor.set_text_prompt(state=inference_state, prompt=phrase)
            
            # Extract masks, boxes, and scores
            masks = output.get("masks", None)
            boxes = output.get("boxes", None)
            scores = output.get("scores", None)
            
            # Debug output
            if masks is not None:
                if isinstance(masks, torch.Tensor):
                    num_masks = masks.shape[0] if len(masks.shape) > 2 else 1
                else:
                    num_masks = len(masks) if isinstance(masks, (list, tuple)) else 1
                print(f"    Found {num_masks} mask(s) for '{phrase}'")
            else:
                print(f"    Warning: No masks returned for '{phrase}'")
            
            if scores is not None:
                if isinstance(scores, torch.Tensor):
                    scores_flat = scores.cpu().numpy().flatten()
                else:
                    scores_flat = np.array(scores).flatten()
                if len(scores_flat) > 0:
                    print(f"    Score range: {scores_flat.min():.3f} - {scores_flat.max():.3f}")
                    print(f"    Best score: {scores_flat.max():.3f}")
            
            # Find best mask
            best_mask = find_best_mask(masks, boxes, scores, image_shape)
            
            if best_mask is not None and best_mask.sum() > 0:
                mask_filename = f"{phrase.replace(' ', '_')}_mask.png"
                save_path = os.path.join(image_output_dir, mask_filename)
                
                # Save mask
                save_mask(best_mask, save_path)
                generated_masks[phrase] = save_path
                print(f"    ✓ Successfully saved mask for '{phrase}'")
            else:
                print(f"    ✗ Warning: No valid mask found for '{phrase}'")
                generated_masks[phrase] = None
                
        except Exception as e:
            import traceback
            print(f"    ✗ Error processing '{phrase}': {e}")
            traceback.print_exc()
            generated_masks[phrase] = None
    
    return generated_masks


def generate_masks_from_caption_json(caption_json_path, output_dir=None):
    """
    Generate segmentation masks using SAM3 for all images in caption.json.
    
    Args:
        caption_json_path: Path to caption.json file (array format)
        output_dir: Directory to save masks (default: 'masks' next to caption.json)
    """
    # Load caption.json
    with open(caption_json_path, 'r') as f:
        caption_data = json.load(f)
    
    # Get directory containing caption.json (for relative image paths)
    caption_dir = os.path.dirname(os.path.abspath(caption_json_path))
    
    # Set default output directory
    if output_dir is None:
        output_dir = os.path.join(caption_dir, "masks")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Caption JSON: {caption_json_path}")
    print(f"Output directory: {output_dir}")
    print(f"Number of images to process: {len(caption_data)}")
    
    # Load SAM3 model once
    print("\nLoading SAM3 model...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    print("SAM3 model loaded successfully")
    
    # Process each entry
    all_results = {}
    
    for idx, entry in enumerate(caption_data):
        image_name = entry["image"]
        caption = entry.get("caption", "")
        phrases = entry["phrases"]
        
        # Construct full image path
        image_path = os.path.join(caption_dir, image_name)
        
        # Check if image exists
        if not os.path.exists(image_path):
            print(f"\n⚠️  Warning: Image not found: {image_path}")
            all_results[image_name] = {"error": "Image not found"}
            continue
        
        print(f"\n[{idx + 1}/{len(caption_data)}] Processing: {image_name}")
        print(f"Caption: {caption}")
        
        # Generate masks for this image
        masks = generate_masks_for_single_image(
            processor=processor,
            image_path=image_path,
            phrases=phrases,
            output_dir=output_dir,
            image_name=image_name
        )
        
        all_results[image_name] = masks
    
    # Print summary
    print("\n" + "=" * 60)
    print("MASK GENERATION COMPLETE!")
    print("=" * 60)
    
    for image_name, masks in all_results.items():
        print(f"\n{image_name}:")
        if isinstance(masks, dict) and "error" not in masks:
            for phrase, path in masks.items():
                status = "✓" if path is not None else "✗"
                print(f"  {status} {phrase}: {path}")
        else:
            print(f"  ✗ Error: {masks.get('error', 'Unknown error')}")
    
    return all_results


def generate_masks_with_sam3(config_path, image_path, output_dir=None):
    """
    Generate segmentation masks using SAM3 for phrases in config file.
    (Legacy function for old config format)
    
    Args:
        config_path: Path to config JSON file
        image_path: Path to input image
        output_dir: Directory to save masks (optional, uses paths from config if None)
    """
    # Load configuration
    config = load_config(config_path)
    
    # Get the first entry (assuming single entry for now)
    entry_key = list(config.keys())[0]
    entry = config[entry_key]
    
    phrases = entry["phrases"]
    mask_paths = entry["masks"]
    
    print(f"Phrases to segment: {phrases}")
    print(f"Image path: {image_path}")
    
    # Load SAM3 model
    print("Loading SAM3 model...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    print("SAM3 model loaded successfully")
    
    # Load image
    print(f"Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    image_shape = image.size[::-1]  # (height, width)
    print(f"Image shape: {image_shape}")
    
    # Set image in processor
    print("Setting image in processor...")
    inference_state = processor.set_image(image)
    
    # Generate masks for each phrase
    generated_masks = {}
    
    for phrase, mask_path in zip(phrases, mask_paths):
        print(f"\n{'='*60}")
        print(f"Processing phrase: '{phrase}'")
        print(f"{'='*60}")
        
        # Generate masks using text prompt
        try:
            # Reset prompts for each new phrase
            processor.reset_all_prompts(inference_state)
            
            # Set text prompt
            output = processor.set_text_prompt(state=inference_state, prompt=phrase)
            
            # Extract masks, boxes, and scores
            masks = output.get("masks", None)
            boxes = output.get("boxes", None)
            scores = output.get("scores", None)
            
            # Debug output
            if masks is not None:
                if isinstance(masks, torch.Tensor):
                    num_masks = masks.shape[0] if len(masks.shape) > 2 else 1
                else:
                    num_masks = len(masks) if isinstance(masks, (list, tuple)) else 1
                print(f"  Found {num_masks} mask(s) for '{phrase}'")
            else:
                print(f"  Warning: No masks returned for '{phrase}'")
            
            if scores is not None:
                if isinstance(scores, torch.Tensor):
                    scores_flat = scores.cpu().numpy().flatten()
                else:
                    scores_flat = np.array(scores).flatten()
                if len(scores_flat) > 0:
                    print(f"  Score range: {scores_flat.min():.3f} - {scores_flat.max():.3f}")
                    print(f"  Best score: {scores_flat.max():.3f}")
            
            # Find best mask
            best_mask = find_best_mask(masks, boxes, scores, image_shape)
            
            if best_mask is not None and best_mask.sum() > 0:
                # Determine output path
                if output_dir is not None:
                    # Use output_dir with phrase name
                    mask_filename = f"{phrase.replace(' ', '_')}_mask.png"
                    save_path = os.path.join(output_dir, mask_filename)
                else:
                    # Use path from config (convert relative to absolute if needed)
                    save_path = mask_path
                    if not os.path.isabs(save_path):
                        # Make relative to config file directory
                        config_dir = os.path.dirname(os.path.abspath(config_path))
                        save_path = os.path.join(config_dir, save_path)
                
                # Save mask
                save_mask(best_mask, save_path)
                generated_masks[phrase] = save_path
                print(f"  ✓ Successfully saved mask for '{phrase}'")
            else:
                print(f"  ✗ Warning: No valid mask found for '{phrase}'")
                generated_masks[phrase] = None
                
        except Exception as e:
            import traceback
            print(f"  ✗ Error processing '{phrase}': {e}")
            traceback.print_exc()
            generated_masks[phrase] = None
    
    # Update config file with actual paths
    updated_mask_paths = []
    config_dir = os.path.dirname(os.path.abspath(config_path))
    
    for phrase in phrases:
        if generated_masks[phrase] is not None:
            # Use relative path from config file
            rel_path = os.path.relpath(generated_masks[phrase], config_dir)
            updated_mask_paths.append(rel_path)
        else:
            # Keep original path if mask generation failed
            original_idx = phrases.index(phrase)
            updated_mask_paths.append(mask_paths[original_idx])
    
    # Update config
    config[entry_key]["masks"] = updated_mask_paths
    config_backup_path = config_path.replace('.json', '_backup.json')
    
    # Save backup
    with open(config_backup_path, 'w') as f:
        json.dump(load_config(config_path), f, indent=4)  # Save original
    print(f"\nBackup of original config saved to: {config_backup_path}")
    
    # Update original config
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"Config updated with actual mask paths")
    
    print("\n" + "="*50)
    print("Mask generation complete!")
    print("="*50)
    for phrase, path in generated_masks.items():
        status = "✓" if path is not None else "✗"
        print(f"{status} {phrase}: {path}")
    
    return generated_masks


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate segmentation masks using SAM3")
    parser.add_argument(
        "--caption_json",
        type=str,
        default=None,
        help="Path to caption.json file (array format with image, caption, phrases fields). If provided, --config and --image are ignored."
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="/mnt/ultracube/yucheng/GrounDiT/config_mask_example.json",
        help="Path to config JSON file (legacy format)"
    )
    parser.add_argument(
        "--image",
        type=str,
        default="/mnt/ultracube/yucheng/GrounDiT/results/0/img.png",
        help="Path to input image (used with --config)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save masks (optional). If not specified, creates 'masks' directory next to config/caption file."
    )
    
    args = parser.parse_args()
    
    if args.caption_json is not None:
        # Use new caption.json format
        generate_masks_from_caption_json(args.caption_json, args.output_dir)
    else:
        # Use legacy config format
            if args.output_dir is None:
                config_dir = os.path.dirname(os.path.abspath(args.config))
                args.output_dir = os.path.join(config_dir, "masks")
                print(f"Output directory not specified, using: {args.output_dir}")
            
            generate_masks_with_sam3(args.config, args.image, args.output_dir)
