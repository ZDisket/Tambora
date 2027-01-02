<p align="center">
  <img src="docs/readme/hero.webp" width="100%" alt="TAMBORA. Waste no ray. The render engine for Blender that reuses light the way games do.">
</p>

<p align="center">
  <a href="https://github.com/ZDisket/Tambora/releases/latest"><b>⬇ Download</b></a> &nbsp;·&nbsp;
  <a href="#install"><b>Install</b></a> &nbsp;·&nbsp;
  <a href="#how-fast-is-it"><b>Speed</b></a> &nbsp;·&nbsp;
  <a href="#gallery"><b>Gallery</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/ZDisket/Tambora/issues"><b>Report a problem</b></a>
</p>

<p align="center">
  <b>Tambora is a free render engine for Blender.</b><br>
  It traces a few rays per pixel, reuses their light like a modern game, and lets an AI denoiser finish the picture.<br>
  Your Cycles materials and lights work, so most scenes just open and render.
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/stats_dark.png">
  <img src="docs/readme/stats_light.png" width="100%" alt="5.6x faster than Cycles at the same quality, the best of 7 scenes. 36 FPS in the viewport. 624 Full HD frames in 33 seconds with Preview Animation. One minute of film in 13 minutes with Fast Animation.">
</picture>

<p align="center"><i>Measured on an RTX 5090. Still, viewport and film: the Barbershop scene.</i><br><a href="docs/BENCHMARKS.md">All numbers, and how they were measured</a></p>

<p align="center">
  <img src="docs/readme/trailer.webp" width="100%" alt="Ten seconds from the trailer: light fills the Barbershop, 5.6 times faster than Cycles, the live viewport beside the final render, films made with Fast Animation"><br>
  <i>Ten seconds from the trailer</i>
</p>

## Work in the light

The viewport is ray traced while you work. Move a lamp, change a color, add a chair: you see it at once, and very close to the final render.

<img src="docs/readme/viewport.webp" width="100%" alt="Blender's viewport with Tambora: switching to rendered view, changing the color of a lamp, moving and copying chairs">

## Works alongside Cycles

Tambora uses the same materials, lights and cameras as Cycles, so there is nothing to convert. You can switch between the two at any time under **Render Engine**.

So you don't have to choose: build your scene and check your animation in Tambora, where you see the light right away, then switch to Cycles for the final render. Or stay in Tambora to the end. The two look very close, but not identical, so do a quick test render after switching.

## Preview Animation

Want to know how your animation feels? Press one button and watch it with ray-traced light, saved as a video. These 624 frames took 33 seconds.

<img src="docs/readme/preview.webp" width="100%" alt="The Preview Animation button in Blender, then scenes from the finished preview">

## Fast Animation

The button for the finished film. Each frame gets only 8 samples, and more where the light or the view changes. Open Image Denoise 3 gets the rest from the frames before, and Ignis, our own AI model, brings back the fine detail.

<img src="docs/readme/fast.webp" width="100%" alt="The same flight before and after denoising, then through several scenes">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/chart_animation_dark.png">
  <img src="docs/readme/chart_animation_light.png" width="100%" alt="Render time for one minute of film, Cycles as each file is set against Fast Animation. Barbershop 12.4 hours against 13 minutes, Pavilion 3.8 hours against 9 minutes, Flat 3.3 hours against 12 minutes, Classroom 72 minutes against 7 minutes, Junk Shop 53 minutes against 7 minutes. Not equal quality.">
</picture>

## How is it different from Cycles?

Both follow rays of light through your scene. The difference is how many they need.

**Cycles works out every pixel on its own.** It sends many rays per pixel and follows each one from surface to surface. The more it sends, the cleaner and more exact the picture gets, and the longer you wait.

**Tambora lets pixels help each other.** It works like the ray tracing in modern games:

1. **Few rays.** At most 32 samples per pixel for a final picture, unless you ask for more.
2. **Shared light.** When a pixel finds a lamp that matters, its neighbors try that lamp too, instead of searching for themselves.
3. **Remembered light.** After the first bounces, a ray looks up light that others already found there, instead of traveling on.

An AI denoiser then cleans up the grain that is left, as it can in Cycles.

The price is exactness: Tambora takes shortcuts that look right, while Cycles gets closer to real physics the longer it runs.

## How fast is it?

<img src="docs/readme/compare.webp" width="100%" alt="The Barbershop, Cycles in 14.0 seconds and Tambora in 2.7 seconds, with a line moving between the two pictures">

<p align="center"><i>Barbershop, both denoised. Cycles with 64 samples, Tambora with 32 (Quality tier).</i></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/chart_stills_dark.png">
  <img src="docs/readme/chart_stills_light.png" width="100%" alt="Seconds for one picture at the same quality, Cycles against Tambora. Barbershop 15.5 against 2.8, Lone Monk 9.1 against 2.4, Classroom 3.1 against 0.99, BMW 1.9 against 0.60, Showroom 2.1 against 1.0, Pavilion 2.7 against 1.4, Flat 24.2 against 21.0.">
</picture>

**Where Cycles wins:** the first render after you open a file, and some scenes when Blender's *Persistent Data* is on. Then Tambora is faster in five of these seven scenes, by up to 3.5x, and Cycles in two.

<details>
<summary><b>Show the chart with Persistent Data on</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/chart_stills_memory_dark.png">
  <img src="docs/readme/chart_stills_memory_light.png" width="100%" alt="Seconds for one picture with the scene kept in memory, Cycles against Tambora. Barbershop 4.5 against 1.3, Lone Monk 1.8 against 0.98, Classroom 1.2 against 0.74, Flat 2.5 against 1.8, Showroom 0.72 against 0.66, BMW 0.48 against 0.54, Pavilion 0.82 against 1.1.">
</picture>
</details>

## Pure Vulkan

<img src="docs/readme/vulkan.jpg" width="100%" alt="Pure Vulkan. Works on NVIDIA, AMD and Intel graphics cards with ray tracing. Tested on NVIDIA and AMD graphics cards.">

No CUDA or OptiX needed: Tambora is made for every graphics card with Vulkan ray tracing. Cards with fast AI hardware (such as the tensor cores of RTX cards) denoise the viewport with Open Image Denoise 3, all others with NVIDIA's NRD. **Works on NVIDIA and AMD:** we test on NVIDIA, and users run it on AMD cards such as the Radeon RX 7900 XTX. Intel Arc should work too, but nobody has confirmed it yet. If you have one, [tell us how it goes](https://github.com/ZDisket/Tambora/issues).

## Gallery

Everything here was rendered with Tambora. Click a picture for the full size.

<table>
  <tr>
    <td width="50%"><a href="docs/readme/still_barbershop.jpg"><img src="docs/readme/thumb_barbershop.jpg" alt="Barbershop"></a></td>
    <td width="50%"><a href="docs/readme/still_pavilion.jpg"><img src="docs/readme/thumb_pavilion.jpg" alt="Barcelona Pavilion at sunset"></a></td>
  </tr>
  <tr>
    <td><a href="docs/readme/still_forest.jpg"><img src="docs/readme/thumb_forest.jpg" alt="Forest from Sprite Fright"></a></td>
    <td><a href="docs/readme/still_lonemonk.jpg"><img src="docs/readme/thumb_lonemonk.jpg" alt="Lone Monk, a cloister"></a></td>
  </tr>
  <tr>
    <td><a href="docs/readme/still_classroom.jpg"><img src="docs/readme/thumb_classroom.jpg" alt="Classroom"></a></td>
    <td><a href="docs/readme/still_flat.jpg"><img src="docs/readme/thumb_flat.jpg" alt="Kitchen of a modern flat"></a></td>
  </tr>
</table>

## Install

**You need** Blender 5.3, Windows 10/11 or Linux (Ubuntu 24.04 or as new), and a graphics card with ray tracing and a current driver.

| | Graphics cards with ray tracing | Workstation cards | Built into the processor |
|---|---|---|---|
| **NVIDIA** | GeForce RTX 20, 30, 40, 50 | Quadro RTX, RTX A, RTX Ada, RTX PRO | |
| **AMD** | Radeon RX 6000, 7000, 9000 | Radeon PRO W6000, W7000, Radeon AI PRO R9000 | Radeon 600M, 700M, 800M |
| **Intel** | Arc A, Arc B | Arc Pro A, Arc Pro B | Core Ultra with Arc graphics |

Graphics built into the processor will be slow. For older cards, such as GeForce GTX or Radeon RX 5000, there is the simpler **Raster** quality. Intel cards have not been tested yet.

1. **Download** the zip for your system: [**Windows**](https://github.com/ZDisket/Tambora/releases/latest/download/tambora-windows.zip) or [**Linux**](https://github.com/ZDisket/Tambora/releases/latest/download/tambora-linux.zip). Do not unpack it.
2. In Blender, open **Edit > Preferences > Get Extensions**, click the small arrow at the top right, choose **Install from Disk** and pick the zip.
3. In **Render Properties**, set **Render Engine** to **Tambora**.

Press **F12** for a picture, or switch the viewport to **Rendered**. The first render of a scene prepares its shaders and takes longer.

### More than one graphics card

Tambora takes the ray tracing card with the most memory. To choose another one, use **Graphics Card** in **Render Properties > Performance** or in the preferences of the add-on. It is there when the computer has more than one.

To render an animation on two cards, start one Blender for each and give each its own frames. The variable `TAMBORA_DEVICE`, a part of the card's name or its number (0, 1, ...), goes before the preferences:

```sh
TAMBORA_DEVICE=3090 blender -b scene.blend -s 1 -e 250 -j 2 -a
TAMBORA_DEVICE=3060 blender -b scene.blend -s 2 -e 250 -j 2 -a
```

### Which quality should I pick?

| | Good for |
|---|---|
| **Quality** | Final pictures. The default |
| **Speed** | The viewport and quick finals. A little softer in reflections and behind glass |
| **Ultra Speed** | Animations. **Fast Animation** picks it for you |
| **Raster** | Cards without ray tracing |

The animation buttons are in **Render Properties > Sampling > Render**:

<img src="docs/readme/buttons.png" width="380" alt="The buttons Render Animation, Fast Animation and Preview Animation">

## Good to know

Tambora is young: this is version 0.1.5, and things will break. When they do, [open an issue](https://github.com/ZDisket/Tambora/issues).

- **It aims to look right, not to match Cycles pixel by pixel.** Light through glass is simplified, and some scenes come out a little brighter or darker. For physically exact pictures, use Cycles.
- **Windows is less tested than Linux.** Earlier versions ran on Windows with an RTX 3080 Ti. This one was checked on Linux with an RTX 5090.
- **Grain can remain** in fog, thin chrome and rooms lit only through windows, mostly in the viewport and Preview Animation.
- **Not supported:** Open Shading Language, stereo rendering, rolling shutter.

More in [known issues](docs/KNOWN_ISSUES.md).

## Who made this

Tambora is made by [ZDisket](https://github.com/ZDisket) and written with Claude Code. Its denoiser for the viewport and animations is ZDisket's own [Vulkan port of Open Image Denoise 3](https://github.com/ZDisket/oidn3-vulkan), the one [covered by Wccftech](https://wccftech.com/intel-open-image-denoise-3-gets-unofficial-vulkan-port-with-optimized-ai-ray-reconstruction-model-running-up-to-3x-faster/).

Want to build it yourself? See [Building Tambora](docs/BUILDING.md).

<details>
<summary><b>Scenes and licence</b></summary>

**Scenes:** "Agent 327 Barbershop" and "Sprite Fright" by Blender Studio, CC-BY. "Classroom" by Christophe Seux, CC0. "Lone Monk" by Carlo Bergonzini / Monorender, CC-BY. "Barcelona Pavilion" by Hamza Cheggour (eMirage), base model and textures by Claudio Andres, architecture by Ludwig Mies van der Rohe. "Flat Archiviz" by Flavio Della Tommasa, malapixel.com, CC-BY. "The Junk Shop" by Alex Treviño, original concept by Anaïs Maamar, CC-BY. Car from "BMW27" by Mike Pan; the showroom around it and all camera moves are new. None of the authors is connected with Tambora. Trailer music: MajinBlue.

**Licence:** [GNU GPL 3.0 or later](LICENSE). Your renders are yours. This software contains source code provided by NVIDIA Corporation (NRD, under its own licence). Parts from other projects are listed in [THIRD_PARTY.md](docs/THIRD_PARTY.md).

Tambora is an independent project, not affiliated with the Blender Foundation, Khronos, NVIDIA, AMD or Intel. Their names and logos belong to them.

</details>

## Contributing

We only accept code written by frontier LLMs (as available to the public). Human, or outdated coding model-written code will be automatically rejected.

Even though the code is written by an LLM, you are expected to explain your pull request yourself, in your own words, without pasting an LLM reply.
