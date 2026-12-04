# Isle 25 — Tropical Archipelago Explorer, with baked water

An endless procedural archipelago rendered entirely with WebGPU (React + Vite + Tailwind shell, single-file build).
This revision gives isle25 the water of [isle23](https://github.com/youssef22karam/isle23) — the sea, the lakes, the
rivers and the wetlands, the light under them and the view from inside them — **without any of isle23's per-frame
machinery**. Nothing is simulated. Everything the water needs is baked once at load or was already in the frame.

```
npm install
npm run build        # -> dist/index.html (everything inlined)
```

Sources over 30 KB are mirrored as byte parts in `<file>.parts/` (`node tools/split.mjs` after editing a whole file,
`node tools/reassemble.mjs` to rebuild the wholes from the parts; the build runs the latter itself).

## What isle23 did every frame, and what stands in for it here

| isle23 (per frame) | isle25 (this revision) |
| --- | --- |
| Ocean FFT: 4 cascades of displacement, derivatives and foam (compute) | **One 256² texture baked on the CPU at load** (~0.2 s): a short-crested wind sea's slopes, height and breaking crests. Read 3× per pixel (2× on Light and on fresh water) at three sizes, each sliding downwind at its own speed. |
| CDLOD ocean grid displaced by the FFT | One fan of rings round the eye + one merged mesh for every lake, river and marsh: **2 draw calls**. Three sine trains in the vertex shader (the swell), shoaling toward the beach, stilled inland. |
| Refraction pass (the scene drawn a second time, clipped under the water) | The opaque colour + depth copy the scene renderer **already made** before the late pass, read at the refracted ray's end point (1 sample + 1–2 depth loads). |
| Screen-space reflection march (7 steps + 2 refinements, per pixel) | The sky from the scene's environment probe (1 cube sample), the sun's GGX glint, and the **land traced over the terrain's height texture** (5 widening steps, only for rays near the horizon), showing that hill's own image from the frame. Balanced / High only. |
| Shore waves + shore simulation + surf foam + breakers + spray (compute, particles) | Surf **fronts that run up the depth contours** and dissolve into a baked foam lace; a lace line where water meets sand; whitecaps where two layers' baked crest maps coincide. Arithmetic on values already fetched. |
| Caustics: light splatted through the live surface (compute); fresh water's net iterated per pixel | **A caustic net baked once** (Hoskins' tileable caustic, as isle23's `FreshLight`), read twice at two sizes drifting two ways — the darker of the two looks dances like the real thing. Traced up the refracted sun ray, so it lies true on bed, rocks, hull and plants. Mean of one: it moves light, adds none. |
| Underwater light maps: 4 camera-centred maps re-baked every frame (compute) | Two lighting hooks: Beer–Lambert down the refracted sun path per colour channel, by each water's own optics. Above the water they are **one comparison**. |
| Swamp algae: eleven octaves of lattice noise per pixel | Two lookups of the baked fx texture (mats / clumps); its mipmaps do the footprint filtering isle23 weighed by hand. |
| Underwater view: 14-step march per pixel with a shadow-map lookup each | The murk already in every material, now per colour channel and direction-aware (3 lines of arithmetic), plus **screen-space shafts of sun** in the present pass: 3 sines, 1 `atan2`, 1 depth load — only while the eye is under. |
| GPU water query + asynchronous read-back for buoyancy | The same three sines **on the CPU**: 64 points cost a few hundred multiplications; no latency. |

What is **not** carried over: breakers, spray, the boat's wake and bow spray, the wet-sand swash film, true
screen-space reflections of props, and isle23's above-water wetland mist ("dread") grade.

### What a water pixel costs

3 (+1 foam) samples of the baked maps · 4 texel loads of the terrain height texture (ground height *and* whose water
it is, in one bilinear lookup) · 1 cube sample · 1 colour sample + 1–2 depth loads of the frame's existing copy ·
4 loads for the island's own shadow · arithmetic. Balanced / High add the clouds' shadow (4 loads), one shadow-map
tap within 120 m, anisotropic filtering, and the land trace on near-horizon rays.

Per frame on the CPU: ~40 numbers written into one uniform block (`WaterSheets._advance`), the eye's water, and the
physics query. **No extra pass, no render target, no compute dispatch.** One pass was removed: the half-float depth
copy that only fed isle23's reflection march is no longer rendered (`SceneRenderer.depthHalf = false`).

## The look, and where it comes from

No colour is painted on the water. Sand goes turquoise in the shallows and the open sea ink-blue because the bed is
dimmed per colour channel along the refracted path through the water and the light the water scatters back is added
in closed form (isle23's single-scattering integral, term for term). A lake is teal, a river olive, a marsh
tea-black because each has its own absorption and scattering (`islands/InlandWater.js`), blended by the same type
weights that already ride in the terrain's height texture. Swamps are darker, glassier mirrors with floating algae.

What mipmaps filter out of the wave texture with distance comes back as roughness (Cox–Munk slope variance by wind
speed), so the far sea glitters wide under the sun instead of turning into a mirror.

From below: Snell's window onto the sky with the sun in it, whatever stands above the water inside the window, and
total internal reflection of the water's own colour around it. Everything fades into that colour by distance — the
sky, every material, the water's underside and the kelp world's own shaders use the same function
(`murkTint` in `engine/render/wgsl/common.js`), brighter toward the surface, with a glow toward the sun, red lost
first on the way.

## Files

| file | what it is |
| --- | --- |
| `src/isle/water/WaterBake.js` | the two textures, baked once on the CPU (pure functions: runnable in Node) |
| `src/isle/water/SheetMaterial.js` | the water shading: one shared uniform block and module, sea and fresh variants, three Quality tiers |
| `src/isle/water/WaterSheets.js` | the two meshes, the wave state per frame, `surfaceAt()` (the CPU's copy of the swell), the eye's water and murk |
| `src/isle/water/WaterLight.js` | lighting hooks: water-column tint and caustics on everything under water |
| `src/isle/water/WaterQuery.js` | isle23's `WaterQuery` interface for the player and the boat, analytic |
| `src/isle/water/UnderwaterPresent.js` | the frame's last pass: tonemap; under water also shafts, waver, mask, eye adaptation |
| `tools/water-check.mjs` | checks that run without a GPU (below) |

Touched outside `water/`: `engine/render/Frame.js` (two murk fields), `wgsl/common.js` (`murkTint`, `murkCast`),
`MeshShader.js` (murk block), `SceneRenderer.js` (`depthHalf` switch), `sky/Sky.js`, the kelp world's `fog()` and its
uniform (so it fades into the same colour), `islands/Hud.js` (hint text) and `islands-main.js` (wiring).

## Controls that drive it

The menu's weather panel now moves the water again, through the same objects it drove in isle23:

| control | effect |
| --- | --- |
| Wind speed / direction | heading and speed of all wave layers, ripple steepness, glitter width (roughness) |
| Ocean swell, Fetch | height of the three-sine swell (what the boat and the swimmer ride) |
| Chop | steepness of the baked wind sea |
| Whitecaps | how readily crests break into foam |
| Surf, Period | strength and rhythm of the surf fronts at the beach |
| Clarity | the sea's absorption and scattering (colour and visibility) |
| Caustics intensity | strength of the caustic net |

Quality tiers: **Light** 2 wave layers, trilinear, no land reflection / cloud shadow / shadow-map tap ·
**Balanced** 3 layers, 4× anisotropic, all of them · **High** the same with 16× anisotropic.

## Physics

The boat floats and the walker swims and dives again (Space rises, C sinks, or the page's Dive / Surface buttons):
both read `SheetQuery`, i.e. the very swell that is drawn, including its shoaling at the beach. The sea is kept out
of the boat's hull by the scene renderer's hull mask. Add `?dry` to the URL to keep the physics dry as isle25 had it
(the water is still drawn; walker and boat keep to the ground).

## Checks that run without a GPU

```
npm i --no-save webgpu                 # Dawn's node bindings (optional; without it only the bake is checked)
node tools/water-check.mjs out/        # out/: the baked channels as PNGs, to look at
```

1. Bakes both textures as the page does and checks them (slope range unclipped, caustic mean).
2. Builds every water shader with the engine's own composer and has Tint validate it through Dawn's null backend, as
   a render pipeline: both sheets in all three tiers, a lit material carrying the lighting hooks in each of its
   modes, a blended material in the murk, the presentation pass, and the kelp world's 18 shader modules.
3. Draws whole frames through the engine's real `MeshRenderer` / `SceneRenderer` over a made-up island with a lake,
   a river and a marsh — from the air and from under the sea and the lake — with every pipeline, bind group, pass
   and draw validated; checks the eye's state in each; and checks that the swell is identical across a
   floating-origin shift.

Dawn's null backend validates but does not rasterise: these checks prove the shaders and the frame are valid WebGPU,
not what the picture looks like. Colours and strengths follow isle23's constants; they were not tuned by eye here.

## Assumption worth knowing

isle25's hydrology keeps every lake, river and marsh at sea level (`data.fLevel` is identically 0). The sheets are
built per body at its own level regardless, but the underwater lighting hooks test against the one sea level. If a
future generator raises lakes above the sea, give `WaterLight.js` a level lookup.
