# Examples

Outputs of Prime-Inkling-2-Mini and Inkling 2 Mini for the same prompts, with thinking on and the same settings and token budgets for both models. The `.html` files are the three.js scenes exactly as each model wrote them; open one in a browser to see it move. Recordings of the scenes and the SVG outputs are in [`../assets/examples/`](../assets/examples/).

| Example | Decoding | Prime-Inkling-2-Mini | Inkling 2 Mini |
|---|---|---|---|
| Voxel pagoda garden | sampled, temperature 0.7, top-p 0.95, same random seed for both models | [`pagoda-prime.html`](pagoda-prime.html) | [`pagoda-inkling.html`](pagoda-inkling.html) |
| Voxel lighthouse island | greedy, several tool-calling turns | [`lighthouse-prime.html`](lighthouse-prime.html) | [`lighthouse-inkling.html`](lighthouse-inkling.html) |
| SVG pelican | greedy | [`pelican-prime.svg`](../assets/examples/pelican-prime.svg) | [`pelican-inkling.svg`](../assets/examples/pelican-inkling.svg) |
| SVG parrot | sampled, temperature 0.7, top-p 0.95, same random seed for both models | [`parrot-prime.svg`](../assets/examples/parrot-prime.svg) | [`parrot-inkling.svg`](../assets/examples/parrot-inkling.svg) |

## Prompts

**Voxel pagoda garden**

```text
Design and create a very creative, elaborate, and detailed voxel art scene of a pagoda in a beautiful garden with trees, including some cherry blossoms.
Make the scene impressive and varied and use colorful voxels.
Output only a single-page self-contained page, you can use ThreeJS.
```

**Voxel lighthouse island.** The model works in an empty folder with `list_files`, `read_file` and `write_file` tools and writes `index.html`.

```text
Build a single-file three.js scene (one index.html, no external assets).

A small floating voxel island at golden hour, seen from above at a 3/4 angle.
- island ~40x40 voxels, uneven coastline with a small bay and a wooden dock
- a tall red and white striped lighthouse on a rocky point, with a glowing lamp at the top
- 3-4 small houses with red roofs, a dirt path connecting them to the lighthouse
- autumn trees (orange, red, yellow) and a few pink blossom trees
- 2 small boats in the bay, seagulls circling the lighthouse
- teal water around the island, an orange sand rim on the edges
- warm low sun with soft shadows, sky fading from purple to dusk
- slow auto-orbit camera, drag to rotate, scroll to zoom

Make it look like a cozy diorama, not a flat tile map. Every block should have a reason to be there.
```

**SVG pelican**

```text
Generate an SVG of a pelican riding a bicycle.
```

**SVG parrot**

```text
Generate an SVG of a parrot sitting on a branch.
```
