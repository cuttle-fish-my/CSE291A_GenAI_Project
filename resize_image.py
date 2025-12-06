#!/usr/bin/env python3
"""
Simple script to resize an image to 512x512.
"""

import sys
from PIL import Image


def resize_image(input_path, output_path=None, size=(512, 512)):
    """
    Resize an image to the specified size.
    
    Args:
        input_path: Path to input image
        output_path: Path to save resized image (optional, defaults to input_path with _resized suffix)
        size: Target size as (width, height) tuple, default (512, 512)
    """
    # Load image
    print(f"Loading image: {input_path}")
    image = Image.open(input_path)
    original_size = image.size
    print(f"Original size: {original_size[0]}x{original_size[1]}")
    
    # Resize
    print(f"Resizing to {size[0]}x{size[1]}...")
    resized_image = image.resize(size, Image.LANCZOS)
    
    # Determine output path
    if output_path is None:
        # Add _resized suffix before file extension
        if '.' in input_path:
            name, ext = input_path.rsplit('.', 1)
            output_path = f"{name}_resized.{ext}"
        else:
            output_path = f"{input_path}_resized"
    
    # Save
    resized_image.save(output_path)
    print(f"Saved resized image to: {output_path}")
    print(f"New size: {resized_image.size[0]}x{resized_image.size[1]}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Resize image to 512x512")
    parser.add_argument(
        "input_image",
        type=str,
        help="Path to input image"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output path (optional, defaults to input_path with _resized suffix)"
    )
    parser.add_argument(
        "-w", "--width",
        type=int,
        default=512,
        help="Target width (default: 512)"
    )
    
    args = parser.parse_args()
    
    resize_image(args.input_image, args.output, size=(args.width, args.width))

