# CanvasAI 🎨

*An end-to-end, high-performance AI studio for restoring, colorizing, and expanding images using state-of-the-art quantized diffusion, PEFT LoRA, and super-resolution models.*

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Madiy/CanvasAI)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-blue?logo=kaggle)](https://www.kaggle.com/code/mohiadiy/canvasai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div align="center">
  <img src="assets/demo_preview.gif" alt="CanvasAI Demo Preview" width="100%">
</div>

---

## 📖 The Story Behind CanvasAI

Classic photos and modern digital captures often face three distinct technical hurdles: **low spatial resolution**, **lacking or faded color context**, and **restrictive framing dimensions**.

Most existing open-source solutions treat these tasks in isolation—forcing users to chain together multiple heavy notebooks or third-party web tools. **CanvasAI** bridges this gap into a unified, lightweight workflow.

Instead of relying on heavy full-precision models that cause out-of-memory errors on free-tier compute, CanvasAI leverages a **4-bit NF4 quantized architecture** with **unfused PEFT LoRA adapters**, **VAE slicing/tiling**, and **ZeroGPU dynamic acceleration**. By slashing static model VRAM by **~60% (31.4 GB → 12.6 GB)**, it co-hosts multiple diffusion and restoration pipelines in a single workspace—colorizing vintage photography, restoring faces and pixel clarity, and outpainting canvas boundaries within seconds.

---

## 🔗 Live Interactive Demos

- **Hugging Face Spaces (ZeroGPU Accelerated)**: [Madiy/CanvasAI](https://huggingface.co/spaces/Madiy/CanvasAI)
- **Kaggle GPU Notebook**: [mohiadiy/canvasai](https://www.kaggle.com/code/mohiadiy/canvasai)

---

## 🛠️ Feature Breakdown

### 🎨 1. B&W Photo Colorization
Revitalize vintage black-and-white photography using **FLUX.1-Kontext NF4** coupled with the **ColorizeTruer PEFT LoRA** (`colorize_truer`, 456 MB).
- **Unfused PEFT Adapter Integration**: Injects low-rank adapter layers directly into quantized 4-bit transformer modules without calling `fuse_lora()`, preserving 4-bit memory compression.
- **Modulo-16 Precision Alignment**: Snaps target dimensions to exact multiples of 16 to prevent internal pipeline center-cropping and distortion.
- **Luminance-Preserving Strength Blending**: Features an adjustable alpha-blending slider that smoothly mixes predicted color back into the original greyscale structure.

<div align="center">
  <img src="ss/color_gr.png" alt="CanvasAI Colorization UI" width="50%">
</div>

### 🖼️ 2. Single-Pass Outpainting Engine
Expand image boundaries horizontally, vertically, or symmetrically using **FLUX.1-Fill-dev NF4**.
- **Direct Single-Pass Generation**: Eliminates multi-pass edge artifacts by expanding the full target resolution in a single coherent inference call (with canvas guards capping worst-case dimensions at `2048px` / `4.19M` pixels).
- **Context-Aware Style Detection**: Analyzes image saturation and channel warmth dynamically to distinguish monochrome, sepia, and color inputs—automatically appending matching prompt directives.
- **Soft Boundary Feathering**: Applies a 16px Gaussian-blurred protection mask and composites original pixels back over the unmasked region for seamless edge integration.

<div align="center">
  <img src="ss/out_gr.png" alt="CanvasAI Outpainting UI" width="50%">
</div>

### ✨ 3. Dual-Mode Restoration & Super-Resolution
Upscale low-resolution or vintage images by **2× or 4×** with **Real-ESRGAN (`x4plus`)** and optional **GFPGAN v1.4** face restoration.
- **Pure Super-Resolution Mode**: Runs tiled `512×512` `Real-ESRGAN` (`RRDBNet`) upscaling only—safe for group photos where blind face generation can distort identities.
- **Subtle Face Refinement Mode**: Combines `GFPGAN v1.4` face restoration with `Real-ESRGAN` background upsampling, followed by explicit linear alpha blending (`cv2.addWeighted`) against a Lanczos-upscaled copy of the original image (`0.0` to `0.7` original preservation slider) to prevent facial hallucination.

<div align="center">
  <img src="ss/enh_gr.png" alt="CanvasAI Enhancement UI" width="50%">
</div>

---

## ⚙️ Architecture & Data Pipelines

```mermaid
graph TD
    %% Custom Styling
    classDef inputStyle fill:#4A5568,stroke:#2D3748,stroke-width:2px,color:#FFF;
    classDef tabStyle fill:#6B46C1,stroke:#553C9A,stroke-width:2px,color:#FFF;
    classDef procStyle fill:#2B6CB0,stroke:#2C5282,stroke-width:2px,color:#FFF;
    classDef modelStyle fill:#2F855A,stroke:#276749,stroke-width:2px,color:#FFF;
    classDef outStyle fill:#DD6B20,stroke:#C05621,stroke-width:2px,color:#FFF;

    InputImage[Input Image]:::inputStyle

    %% Routing
    InputImage -->|User Selects Action| ColorizeTab
    InputImage -->|User Selects Action| OutpaintTab
    InputImage -->|User Selects Action| EnhanceTab

    %% Colorize Subgraph
    subgraph Colorize_Pipeline ["🎨 Colorization Pipeline"]
        ColorizeTab[Colorize Tab]:::tabStyle --> Pad16_Col[Snap Dimensions to Multiples of 16]:::procStyle
        Pad16_Col --> KontextModel[FLUX.1-Kontext NF4 + ColorizeTruer PEFT LoRA]:::modelStyle
        KontextModel --> Crop_Col[Resize Back to Original Dimensions]:::procStyle
        Crop_Col --> Blend_Col[Alpha Blend with Original Greyscale]:::procStyle
        Blend_Col --> ColOutput[Colorized Result]:::outStyle
    end

    %% Outpaint Subgraph
    subgraph Outpaint_Pipeline ["🖼️ Outpainting Pipeline"]
        OutpaintTab[Outpaint Tab]:::tabStyle --> StyleAnalysis[Greyscale / Sepia / Color Heuristic]:::procStyle
        StyleAnalysis --> GeometryPad[Pad & Snap to Modulo 16 + Guard Limits]:::procStyle
        GeometryPad --> MaskGen[Create Canvas & 16px Blurred Feathered Mask]:::procStyle
        MaskGen --> FluxFillModel[FLUX.1-Fill NF4 Single-Pass Generator]:::modelStyle
        FluxFillModel --> Composite_Out[Composite Original Pixels over Output]:::procStyle
        Composite_Out --> OutOutput[Outpainted Result]:::outStyle
    end

    %% Enhance Subgraph
    subgraph Enhance_Pipeline ["✨ Enhancement Pipeline"]
        EnhanceTab[Enhance Tab]:::tabStyle --> RescaleCap[Cap Max Side to 1200px]:::procStyle
        RescaleCap --> ModeSplit{Restoration Mode}:::procStyle
        ModeSplit -->|Pure SR| ESRGANModel[Real-ESRGAN x4plus Tiled 512x512]:::modelStyle
        ModeSplit -->|Face Refinement| GFPGANModel[GFPGAN v1.4 + Real-ESRGAN Background]:::modelStyle
        GFPGANModel --> AlphaBlend[cv2.addWeighted Blend w/ Lanczos Original]:::procStyle
        ESRGANModel --> EnhOutput[Upscaled Result 2x / 4x]:::outStyle
        AlphaBlend --> EnhOutput
    end

    %% Inter-Tab Routing Flow
    ColOutput -.->|Send to Outpaint| OutpaintTab
    ColOutput -.->|Send to Enhance| EnhanceTab
    OutOutput -.->|Send to Enhance| EnhanceTab
```

---

## 🤖 Models & Quantization Stack

| Model Component | Model Identifier / Weights | Quantization / Precision | Role |
| :--- | :--- | :--- | :--- |
| **Outpainting Base** | `black-forest-labs/FLUX.1-Fill-dev` | `bfloat16` VAE / Text Encoders | Inpainting & boundary extrapolation |
| **Outpainting Transformer** | `sayakpaul/FLUX.1-Fill-dev-nf4` | **NF4 (4-bit NormalFloat)** | Low-VRAM Transformer execution |
| **Colorizer Backbone** | `aniketppanchal/flux.1-kontext-dev-nf4-pkg` | **NF4 (4-bit NormalFloat)** | Image-to-Image structural guidance |
| **Colorizer Adapter** | `AlekseyCalvin/ColorizeTruer_Merge5wRef_KontexFlux_LoRA_bySAP` | `bfloat16` unfused **PEFT LoRA** | Palette & color distribution control |
| **Super-Resolution** | `RealESRGAN_x4plus` (RRDBNet) | `fp16` (CUDA) / `fp32` (CPU) | 2×/4× tiled texture & spatial upscaling |
| **Face Restoration** | `GFPGANv1.4` (`arch="clean"`) | `fp32` (optional refinement mode) | Face deblurring with alpha-blended preservation |
| **Quality Evaluation** | `openai/clip-vit-base-patch32` + `piq` BRISQUE | `fp32` (CPU offloaded) | Optional CLIP, BRISQUE & colorfulness metrics |

---

## 📂 Repository Structure

```text
CanvasAI/
├── app.py              # HF Spaces deployment script (ZeroGPU + Gradio UI)
├── requirements.txt    # Production dependencies
├── weights/            # Local directory for cached Real-ESRGAN & GFPGAN binaries
├── assets/             # Demo GIFs and media previews
├── ss/                 # UI screenshots for documentation
└── README.md           # Project documentation
```

---

## 🚀 Getting Started & Local Installation

### Prerequisites
- Python 3.10+
- NVIDIA GPU with **12 GB+ VRAM** (with CUDA 11.8 / 12.0 support)

### Local Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Mohit485/CanvasAI.git](https://github.com/Mohit485/CanvasAI.git)
   cd CanvasAI
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run:**
   ```bash
   python app.py
   ```

---

## 💡 Key Implementation Insights

- **4-bit NF4 Quantizer Compatibility Shim**: Patches `BnB4BitDiffusersQuantizer.check_quantized_param_shape` at startup to handle flattened 4-bit packed parameter shape checks cleanly when loading pre-quantized `FLUX.1-Fill-dev-nf4` checkpoints.
- **Unfused PEFT LoRA on Quantized Weights**: Loads `ColorizeTruer` (`adapter_name="colorize_truer"`) dynamically into `FLUX.1-Kontext` NF4 transformer layers without fusing weights, preserving low-VRAM execution.
- **Strict CPU Offloading for Evaluation**: `CLIPModel` stays on system RAM by default and moves to CUDA inside a `try...finally` block only when quality metric computation is toggled on, preventing VRAM spikes on high-resolution runs.
- **Atomic Weight Downloads**: Downloads `RealESRGAN_x4plus.pth` and `GFPGANv1.4.pth` into temporary files with size validation before atomically moving them into `weights/` to avoid corrupted partial checkpoints.
- **Modulo-16 Bounds Alignment & OOM Guards**: Aligns all padded and expanded canvases to multiples of 16 while enforcing worst-case canvas bounds (`2048px` max side / `4,194,304` max pixels) for predictable ZeroGPU memory usage.
- **Seamless Inter-Tab Routing**: Users can colorize a B&W photo, send the result directly to Outpaint, and push the expanded composite to Enhance for 2×/4× upscaling without manually downloading intermediate files.

---

## 🛡️ License

This project is open-source and released under the MIT License.

## 🙏 Acknowledgements

- Black Forest Labs for the FLUX.1 model suite.
- Hugging Face for `diffusers`, `peft`, model hosting, and ZeroGPU hardware support.
- Xintao Wang & Tencent ARC for the Real-ESRGAN and GFPGAN architectures.
- Aleksey Calvin for the `ColorizeTruer` LoRA weights.
