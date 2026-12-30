# Known issues

Tambora 0.1.0. If you run into something that is not listed here, please [open an issue](https://github.com/ZDisket/Tambora/issues).

## Not tested yet

- **AMD and Intel cards.** Everything so far ran on NVIDIA.
- **This version on a real Windows PC.** Earlier versions ran on Windows with an RTX 3080 Ti. This one was tried with the Windows version of Blender under Wine on Linux.
- Several monitors and high-resolution (HiDPI) displays.

## macOS (experimental)

- Tried on one machine only: M5 Max, macOS 27.2.1, Blender 5.3.1.
- Ray tracing needs a draft version of the KosmicKrisp driver, see [Building Tambora](BUILDING.md#macos-experimental). With a released driver every quality renders as Raster.
- Final renders are about as fast as Cycles in simple scenes: Classroom at 960 x 540, denoised, takes about 2 s in both, *Quality* with 32 samples and Cycles with 64. With many large materials and subsurface scattering, *Quality* is slower than Cycles; *Speed* or *Ultra Speed* is the better choice there.
- The first render of a scene can take a minute or more, and the 3D view stays empty for as long: Metal compiles the large ray tracing shaders from source. It keeps them for later.
- Two renders with the same seed can differ in a few pixels (at most 170 of a picture, by up to 0.012, in a scene with glass and transparency). We do not know why yet.
- Open Image Denoise 3 runs without fast matrices here (about 0.1 to 0.2 s per Full HD picture on an M5 Max). *Fast Animation* uses it, the 3D view uses NRD.
- *Stop Clean Pixels Early* saves less here. From 64 samples on the denoiser itself should say which pixels are clean, but on macOS it cannot read our GPU memory. Single pictures use the estimate instead, and animations take every sample. The pictures are not worse.
- `TAMBORA_TIMINGS` shows wrong times: the time stamps of the driver cannot be used.

## Hangs and crashes

- All reproducible hangs we know of are fixed. One was never explained: a Barbershop render on 20 December that did not happen again in 840 further renders.
- The 3D view once paused for about two seconds at 4K with Open Image Denoise 3.
- On cards with a single graphics queue (some from AMD and Intel) the 3D view can stop for a moment when it opens.
- Blender itself can crash when a script starts a render, or adds and removes data, while another render is running. This happens with Cycles too.

## Pictures that differ from Cycles

- **Brightness.** Scenes that use *Clamping* or *Fast GI Approximation* in "Replace" mode can come out brighter than in Cycles: Classroom by 11 to 21 %, for example. With both off, the scenes we compared agree within about 3 %.
- **Two surfaces in exactly the same place** shadow each other in Cycles, but mostly not in Tambora.
- **Thin walls** can let a little light through. Switch off *Light Cache for Later Bounces* if you see it.
- **Dense white fur, milk and clouds** lose a little light, because paths stop after 62 bounces.
- **Ultra Speed** is less accurate during quick camera pans when *Share Light Between Frames* is on.

## 3D view and Preview Animation

- Rooms lit only through windows are grainy and a little too dark at first. Area lights with *Portal* switched on in the windows help a lot.
- Glass casts evenly dark shadows without bright caustics. Ribbed glass can glint.
- Thin chrome, stacked transparent layers and reflections of grass or trees can be grainy or blurred.
- Rooms full of fog come out up to 16 % darker than in a final render. Light through glass into fog is missing.
- Preview Animation has no motion blur and no compositing. Where the graphics card cannot write the video itself, Blender does it, and the video has no sound.
- If the view is slow although Tambora is fast, look at *Viewport Shading > Compositor*. A Glare node with Fog Glow costs 0.1 to 0.2 seconds per redraw with every render engine.

## Not supported, or only in part

- Open Shading Language, Shader to RGB, ray portals, stereo rendering and rolling shutter.
- Light linking works for lamps, not for glowing objects, and not for light scattered in fog or smoke.
- Smoke and fire have no motion blur.
- Motion blur looks at the start and the end of the exposure only.
- Copies of an object with different scales share one displacement.
- World textures are limited to 4096 x 2048 pixels.
- **Raster** has no bounced light and no light groups, so its pictures are darker.

## With Persistent Data

Blender does not report every change to the render engine. After changing only *Levels Render* or *show in render* of a modifier, the next render can still show the old mesh, in Cycles too. Any other edit of the object brings the new one.
