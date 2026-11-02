# NVIDIA Image Scaling (NIS) SDK v1.0.3

`NIS_Scaler.h`, `NIS_Main.glsl` and `NIS_Config.h` are NVIDIA's, unmodified, from
github.com/NVIDIAGameWorks/NVIDIAImageScaling at 35e13ba (2022-08-22), under the MIT licence in
`licence.txt`.

`nis_scaler.comp` is generated from them by `expand.sh` (the C preprocessor, for the window's one
configuration, with three patches for naga's GLSL front end, each listed in the script), and is
committed as source: `crates/reims-vgpu-vulkan/build.rs` compiles it to SPIR-V with naga at build
time, and reads the scaler's coefficient tables out of `NIS_Config.h`. Run `./expand.sh` again
after updating the SDK's files.
