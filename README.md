# NVidia AI Denoiser command line tool

This is a simple implementation of NVidia AI denoiser. You can find a pre-built windows distribution either on my website [here](https://declanrussell.com/portfolio/nvidia-ai-denoiser/) or in the releases tab of this repro. To build you will need to install the CUDA took availible from [here](https://developer.nvidia.com/cuda-downloads) and the OptiX 7/8 SDK availible [here](https://developer.nvidia.com/designworks/optix/download).

**You will require an Nvidia driver of at least 465.84 or higher and an Nvidia GPU of Maxwell architecture or newer to use the OptiX denoiser.**

## What's New in This Fork
Compared to upstream [`DeclanRussell/NvidiaAIDenoiser`](https://github.com/DeclanRussell/NvidiaAIDenoiser), this fork adds:

- **Multilayer & multipart EXR support:** denoises beauty directly from single-part multilayer (e.g. Arnold) and multipart (e.g. Blender) EXRs while preserving all other layers/subimages and original bit depths (including 16-bit `half` and 32-bit `float`).
- **Renderer-aware AOV defaults:** automatically detects Arnold (`arnold/*`) and Blender/Cycles (`BlenderMultiChannel`, `cycles.*`) metadata and selects the right beauty, albedo, normal, and motion vector layers, with `-ich`/`-ach`/`-nch`/`-mvch`/`-pich` overrides.
- **Temporal sequence denoising:** accepts `#` (`####`) or printf (`%04d`) frame patterns in `-i`, auto-detects `-s`/`-e` from disk when omitted, and ping-pongs OptiX temporal history directly in GPU memory (no manual `-pi`/`-pid`/`-oid` wiring).
- **Simpler companion-guide CLI (`-g` / `--guides`):** repeatable flag to point at one or more utility EXR files/sequences instead of repeating `-a`, `-n`, and `-mv`. Searches all subimages in `-a`/`-n`/`-mv` and `-g` files.
- **Output flexibility & safety:** `-o` accepts a folder path (creates it if missing, reuses input filename with `-os`), refuses to target the same folder as `-i`, `-bo`/`--beauty-only` outputs only denoised `R,G,B[,A]` matching the input bit depth, and `-t`/`--temp-dir [path]` stages writes to local temp (default: OS temp) before moving/copying to HDD/network destinations.
- **3-stage CPU/GPU pipeline & fast EXR I/O:** overlaps frame *N+1* prefetch, sequential GPU denoising on frame *N*, and async writing of frame *N−1*; reads single-part EXRs once and uses OpenEXR raw chunk copy (`OutputPart::copyPixels`, with `HALF` slice support) for untouched multipart subimages.
- **Build updates:** bumps minimum CUDA requirement in `CMakeLists.txt` to `13.5` and links OpenEXR/Imath for raw multipart copy.

### Quick Examples
```powershell
# Single-file or sequence multilayer EXR (range auto-detected)
Denoiser.exe -i images\cube_arnold\cube.####.exr -o out\

# Split 16-bit color + 32-bit guide sequences
Denoiser.exe -i images\cube_splitted\cube.####.exr -g images\cube_splitted\cube.Utils.####.exr -o out\

# Beauty-only output staged through OS temp before moving to a network share
Denoiser.exe -i render.####.exr -g render.Utils.####.exr -o \\nas\shot\denoised\ -bo -t
```

## Building
```
python3 -m pip install conan
conan profile detect --force
$env:PATH = (($env:PATH -split ';' | Where-Object { $_ -ne '"' }) -join ';') + ';C:\Program Files (x86)\Microsoft Visual Studio\Installer'
conan install . --build=missing -s:h compiler.cppstd=20 -s:b compiler.cppstd=20
cmake -S . -B build -DCMAKE_POLICY_DEFAULT_CMP0091=NEW -DCMAKE_TOOLCHAIN_FILE=build/generators/conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=./out
cmake --build build --config Release
cmake --install build --config Release
```

## Usage
Command line parameters
* Command line parameters
* -v [int]         : log verbosity level 0:disabled 1:simple 2:full (default 2)
* -i [string]      : path to input image or sequence (# / %0Xd, supports multilayer EXR)
* -s [int]         : start frame for sequence denoising (optional; auto-detected from -i pattern)
* -e [int]         : end frame for sequence denoising (optional; auto-detected from -i pattern)
* -ich [string]    : beauty layer or comma-separated channels in input EXR (default: R,G,B[,A])
* -pi [string]     : path previous denoised result (optional, required for temporal denoising)
* -pich [string]   : previous denoised layer or channels (default: R,G,B[,A] in -pi)
* -aov%d [string]  : path to additional input AOV image to denoise
* -oaov%d [string] : path to additional AOV output image to denoise
* -o [string]      : path to output image or folder (reuses input filename when folder)
* -os [string]     : output suffix appended to input filename to create output image filename
* -a [string]      : path to input albedo AOV (optional)
* -ach [string]    : albedo layer/subimage or channels (default: per-renderer, e.g. Arnold denoise_albedo/albedo, Blender Denoising Albedo)
* -n [string]      : path to input normal AOV (optional, requires albedo AOV)
* -nch [string]    : normal layer/subimage or channels (default: per-renderer, e.g. Arnold N, Blender Denoising Normal)
* -mv [string]     : path to motion vector AOV (optional, required for temporal denoising)
* -mvch [string]   : motion vector layer/subimage or channels (default: per-renderer, e.g. Arnold motionvector, Blender Vector)
* -g/--guides [str]: companion guide EXR(s) to search for albedo/normal/motion (repeatable)
* -t/--temp-dir [p]: write EXRs to local temp dir first, then move/copy to -o (path optional; defaults to OS temp)
* -pid [string]    : path to prevoius denoiser-internal per-frame data (optional, required for temporal denoising)
* -oid [string]    : path to current denoiser-internal per-frame data (optional, required for temporal denoising)
* -b [float]       : blend amount (default 0)
* -hdr [int]       : Use HDR training data (default 1)
* -gpu [int]       : Select which GPU to use for denoising (default 0)
* -repeat [int]    : Execute the denoiser N times. Useful for profiling.
* -bo/--beauty-only: Output only the denoised beauty layer (R,G,B[,A])
* -h/--help : Lists command line parameters

You need to at least have an input and output for the app to run. If you also have them, you can add an albedo AOV or albedo and normal AOVs to improve the denoising. All images should be the same resolutions, not meeting this requirement will lead to unexpected results (likely a crash).

For best results provide as many of the AOVs as possible to the denoiser. Generally the more information the denoiser has to work with the better. The denoiser also prefers images rendered with a box filter or by using FIS.

## Examples
Here is a quick example scene that uses the images that can be found in the image folder of this repository.

### Noisy image
<p align="center">
  <img src="https://github.com/DeclanRussell/NvidiaAIDenoiser/blob/master/images/RGBA.png" alt="test"/>
</p>

### Denoised output
<p align="center">
  <img src="https://github.com/DeclanRussell/NvidiaAIDenoiser/blob/master/images/RGBA_denoised.png" alt="denoise_test"/>
</p>

# Simple sequence batch script
As it has been widely requested here is a very simple batch script for denoising sequences until I have time to implement something proper into the application itself. It will do the most simple denoising without any feature AOVs. Save the following code into a file named Sequence.bat and place it into the directory where your images are saved. Running this script will denoise all files image files that match the chosen file extension in the folder. There are three parameters that you will need to edit in the script,

* FILE_EXTENSION – the file extension of your image
* PATH_TO_DENOISER – the full directory of the Denoiser.exe
* OUTPUT_PREFIX – a prefix which is prepended to the name of the image to create the output name. I.e. with the prefix denoised_ the image test.jpg will become denoised_test.jpg

```
SET FILE_EXTENSION=jpg
SET PATH_TO_DENOISER=D:\Projects\NvidiaAIDenoiser\Denoiser_v2.0
SET OUTPUT_PREFIX=denoised_

for /r %%v in (*.%FILE_EXTENSION%) do %PATH_TO_DENOISER%\Denoiser.exe -i "%%~nv.%FILE_EXTENSION%" -o "%OUTPUT_PREFIX%%%~nv.%FILE_EXTENSION%"

cmd /k
```

# License info
This project is shared under the [MIT License](https://mit-license.org/).
