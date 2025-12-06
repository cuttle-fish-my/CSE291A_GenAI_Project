# Mask2Image Usage Guide


## Prerequisites

```bash
conda activate diffusers  # or your environment with required packages
```

## Pipeline

### Step 1: Prepare Dataset

Create a `caption.json` file with your images and phrases:

```json
[
    {
        "image": "dog_cat.jpg",
        "caption": "A dog and a cat in a sunny park.",
        "phrases": ["dog", "cat"],
        "height": 1024,
        "width": 1024
    }
]
```

### Step 2: Generate Segmentation Masks

Use SAM3 to generate masks for each phrase:

```bash
python generate_masks_with_sam3.py --caption_json dataset/caption.json
```

Masks will be saved to `dataset/masks/<image_name>/<phrase>_mask.png`.

### Step 3: Create Config for Generation

Create a config file (e.g., `config_groundit.json`):

```json
{
    "0": {
        "prompt": "A dog and a cat in a sunny park.",
        "phrases": ["dog", "cat"],
        "masks": ["dataset/masks/dog_cat/dog_mask.png", "dataset/masks/dog_cat/cat_mask.png"],
        "height": 1024,
        "width": 1024
    }
}
```

### Step 4: Generate Images

```bash
python main.py --input_config_path config_groundit.json --save_dir results
```

## Command Line Arguments

### `main.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--save_dir` | `results` | Output directory |
| `--model_version` | `512` | Model version (`512` or `1024`) |
| `--input_config_path` | `./config.json` | Path to config file |
| `--gpu_id` | `0` | GPU device ID |
| `--seed` | `67` | Random seed |
| `--num_inference_steps` | `50` | Number of denoising steps |
| `--groundit_gamma` | `0.5` | Ratio of timesteps to apply GrounDiT (0 = baseline) |

#### Ablation Flags

| Argument | Description |
|----------|-------------|
| `--no_local_update` | Disable Local Update (only Global Update) |
| `--no_edge_loss` | Disable edge loss component in Global Update |
| `--no_noise_loss` | Disable noise loss component in Global Update |

#### Advanced Hyperparameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--loss_scale` | `10.0` | Loss scale for grounding loss |
| `--gradient_weight` | `5.0` | Gradient weight for latent update |
| `--iou_threshold` | `0.85` | IoU threshold for loss calculation |
| `--edge_loss_weight` | `1.0` | Weight for edge loss |
| `--noise_loss_weight` | `0.5` | Weight for noise loss |

### `generate_masks_with_sam3.py`

| Argument | Description |
|----------|-------------|
| `--caption_json` | Path to caption.json (array format) |
| `--config` | Path to legacy config file |
| `--image` | Path to input image (used with --config) |
| `--output_dir` | Output directory for masks |

## Example Experiments

### Baseline (No Grounding)

```bash
python main.py --input_config_path config.json --save_dir baseline --groundit_gamma 0
```

### Full GrounDiT

```bash
python main.py --input_config_path config.json --save_dir full
```

### Global Update Only (No Local Update)

```bash
python main.py --input_config_path config.json --save_dir global_only --no_local_update
```

### Ablation: Without Edge Loss

```bash
python main.py --input_config_path config.json --save_dir no_edge --no_edge_loss
```

### Ablation: Without Noise Loss

```bash
python main.py --input_config_path config.json --save_dir no_noise --no_noise_loss
```

### Ablation: Main Loss Only

```bash
python main.py --input_config_path config.json --save_dir main_only --no_edge_loss --no_noise_loss
```

### Multiple Seeds

```bash
python main.py --input_config_path config.json --save_dir results_seed42 --seed 42
python main.py --input_config_path config.json --save_dir results_seed123 --seed 123
```

## Output Structure

```
results/
├── 0/
│   ├── img.png           # Generated image
│   └── img_with_bbox.png # Image with bounding box overlay
├── 1/
│   ├── img.png
│   └── img_with_bbox.png
...
```

## Loss Components

The aggregated grounding loss in Global Update consists of:

1. **Main IoU Loss** (always enabled): Core attention alignment loss
2. **Edge Loss** (disable with `--no_edge_loss`): Boundary alignment for multi-object scenes
3. **Noise Loss** (disable with `--no_noise_loss`): Sigmoid-thresholded attention loss
