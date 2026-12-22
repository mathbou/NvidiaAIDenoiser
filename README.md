# NVidia AI Denoiser command line tool

![badge](https://shieldcn.dev/badge/Made%20with%20AI-red.svg?logo=ri%3ATbBrandGithubCopilot)

This is a simple implementation of NVidia AI denoiser. You can find a pre-built Windows distribution of upstream either on the original author's website [here](https://declanrussell.com/portfolio/nvidia-ai-denoiser/) or in the releases tab. To build you will need the CUDA Toolkit (>= 13.0) from [here](https://developer.nvidia.com/cuda-downloads); OptiX 9.1 headers are bundled in `contrib/optix/include`.

**You will require an Nvidia driver compatible with OptiX 9.1 and an Nvidia GPU of Turing architecture (RTX 2000 / compute 7.5) or newer to use the OptiX denoiser.**

## 🥰 Support My Work

If you appreciate my work, consider ⭐ starring this repository or 💰 making a donation to support
future updates and maintenance.

[![](https://img.shields.io/badge/GITHUB%20SPONSOR-30363d?style=for-the-badge&logo=GitHub-Sponsors&logoColor=EA4AAA)](https://github.com/sponsors/mathbou)
[![Static Badge](https://img.shields.io/badge/STRIPE-f6f9fc?style=for-the-badge&logo=stripe)
](https://donate.stripe.com/5kQ3cn9vd0PB5EB75583C00)

## What's New in This Fork
Compared to upstream [`DeclanRussell/NvidiaAIDenoiser`](https://github.com/DeclanRussell/NvidiaAIDenoiser), this fork adds:

- **Multilayer & multipart EXR support:** denoises beauty directly from single-part multilayer (e.g. Arnold) and multipart (e.g. Blender) EXRs while preserving all other layers/subimages and original bit depths (including 16-bit `half` and 32-bit `float`).
- **Renderer-aware AOV defaults:** automatically detects Arnold (`arnold/*`) and Blender/Cycles (`BlenderMultiChannel`, `cycles.*`) metadata and selects the right beauty, albedo, normal, and motion vector layers, with inline `:b=...:a=...:N=...:mv=...` overrides on `-i` and `-g`.
- **Temporal sequence denoising:** accepts `#` (`####`) or printf (`%04d`) frame patterns in `-i`, auto-detects `-s`/`-e` from disk when omitted, and ping-pongs OptiX temporal history directly in GPU memory (no manual `-pi`/`-pid`/`-oid` wiring).
- **Simpler companion-guide CLI (`-g` / `--guides`):** repeatable flag to point at one or more utility EXR files/sequences (with optional inline `:a=...:N=...:mv=...` overrides), searching all subimages automatically.
- **Output flexibility & safety:** `-o` accepts a folder path (creates it if missing, reuses input filename with `-os`), refuses to target the same folder as `-i`, `-bo`/`--beauty-only` outputs only denoised `R,G,B[,A]` matching the input bit depth, and `-t`/`--temp-dir [path]` stages writes to local temp (default: OS temp) before moving/copying to HDD/network destinations.
- **3-stage CPU/GPU pipeline & fast EXR I/O:** overlaps frame *N+1* prefetch, sequential GPU denoising on frame *N*, and async writing of frame *N−1*; reads single-part EXRs once, uses OpenEXR raw chunk copy (`OutputPart::copyPixels`) for untouched multipart subimages, and converts `HALF` slices when writing back the denoised beauty subimage.
- **Build & compatibility updates:** requires CUDA `>= 13.0` in `CMakeLists.txt`, checks for Turing (compute 7.5 / RTX 2000+) at runtime, links OpenEXR/Imath for raw multipart copy, and disables unused OpenImageIO codec plugins in `conanfile.txt` (keeps a small standalone `.exe` with faster rebuilds while supporting OpenEXR, PNG, JPEG, and TIFF).

### Quick Examples
```powershell
# Single-file or sequence multilayer EXR (range auto-detected)
Denoiser.exe -i render.####.exr -o out\

# Split 16-bit color + 32-bit guide sequences
Denoiser.exe -i render.####.exr -g render.Utils.####.exr -o out\

# Beauty-only output staged through OS temp before moving to a network share
Denoiser.exe -i render.####.exr -g render.Utils.####.exr -o \\nas\shot\denoised\ -bo -t

# Custom AOV names inline
Denoiser.exe -i C:\renders\render.####.exr:b=R,G,B,A:a=albedo -g C:\renders\utils.####.exr:N=N_noice:mv=motionvector -o C:\out\

# Explicit frame range with output suffix (written next to input files)
Denoiser.exe -i render.%04d.exr -s 101 -e 200 -os _dn

# Spatial mode (albedo + normal, no motion/temporal) or pure beauty mode (no AOVs)
Denoiser.exe -i render.####.exr -m spatial -o out_spatial\
Denoiser.exe -i render.####.exr -m beauty -o out_beauty\

# Separate single-pass guide images with inline role assignment
Denoiser.exe -i render.exr -g albedo.exr:a=RGBA -g normal.exr:N=RGBA -o denoised.exr
```

## Building
```powershell
python3 -m pip install conan
conan profile detect --force
# Optional on Windows if vcvarsall.bat fails due to a stray quote in PATH or missing vswhere.exe:
$env:PATH = (($env:PATH -split ';' | Where-Object { $_ -ne '"' }) -join ';') + ';C:\Program Files (x86)\Microsoft Visual Studio\Installer'
conan install . --build=missing -s:h compiler.cppstd=20 -s:b compiler.cppstd=20
cmake -S . -B build "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW" "-DCMAKE_TOOLCHAIN_FILE=build/generators/conan_toolchain.cmake" "-DCMAKE_BUILD_TYPE=Release" "-DCMAKE_INSTALL_PREFIX=./out"
cmake --build build --config Release
cmake --install build --config Release
```

## Usage

| Flag | Argument | Description |
| --- | --- | --- |
| `-i` | `<spec>` | Input image or sequence (`#` / `%0Xd`), with optional `:b=...:a=...:N=...:mv=...` overrides |
| `-g`, `--guides` | `<spec>` | Companion guide EXR(s) with optional `:a=...:N=...:mv=...` overrides (repeatable) |
| `-s` | `<int>` | Start frame for sequence denoising (optional; auto-detected from `-i`) |
| `-e` | `<int>` | End frame for sequence denoising (optional; auto-detected from `-i`) |
| `-o` | `<path>` | Output image or folder (reuses input filename when folder; cannot match `-i` folder) |
| `-os` | `<suffix>` | Output suffix appended before the file extension |
| `-m`, `--mode` | `<mode>` | `temporal` (default), `spatial` (albedo + normal), or `beauty` (no AOVs) |
| `-bo`, `--beauty-only` | — | Output only denoised beauty (`R,G,B[,A]`), preserving input bit depth |
| `-t`, `--temp-dir` | `[path]` | Stage writes to a local temp folder first (defaults to OS temp if omitted) |
| `-b` | `<float>` | Blend amount between noisy input and denoised output (default: `0`) |
| `-gpu` | `<int>` | CUDA GPU index to use (default: `0`) |
| `-v` | `<int>` | Log verbosity: `0` disabled, `1` simple, `2` full (default: `2`) |
| `-h`, `--help` | — | List command line parameters |

You need to at least have an input and output for the app to run. If you also have them, you can add an albedo AOV or albedo and normal AOVs to improve the denoising. All images should be the same resolutions, not meeting this requirement will lead to unexpected results (likely a crash).

For best results provide as many of the AOVs as possible to the denoiser. Generally the more information the denoiser has to work with the better. The denoiser also prefers images rendered with a box filter or by using FIS.

## Examples
Here is a quick example scene that uses the images that can be found in the image folder of this repository.

### Noisy image

![RGBA.png](images/RGBA.png)

### Denoised output

![RGBA_denoised.png](images/RGBA_denoised.png)

# License info
This project is shared under the [MIT License](https://mit-license.org/).
