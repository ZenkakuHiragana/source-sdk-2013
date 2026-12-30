# Optional CUDA map compiler stages (experimental, Windows x64)

The normal SDK build does not need CUDA. Without an explicit switch, the tools
use their CPU paths. No engine, BSP format or Hammer changes are required.

[vbuild](VBUILD.md) runs all three stages from one Hammer command or CLI.

## Build and run

[Part 1](PART1.md) covers the clean Windows build and acceptance
checks. It also documents the early-PRT protocol for developers;
the local benchmark driver itself is not included.
For the optional VRAD extension see [Private early VIS](#private-early-vis).

1. Build the SDK's Release x64 VVIS and VRAD DLLs and launchers as usual.
   Use a private SDK checkout/output directory if you already have tools in
   `game/bin/x64`: the SDK post-build step publishes there.
2. In an x64 Visual Studio developer prompt with nvcc on PATH, run from
   the SDK root:
   ```bat
   src\utils\hammer_cuda\build.bat game\bin\x64 sm_75
   ```
   The tested target is an RTX 2070 SUPER (SM 7.5), CUDA Toolkit 12.9 and
   MSVC v143 (14.44). The CUDA build uses CUB radix sort headers
   included in this toolkit; no extra runtime DLL is required. Select the appropriate SM for other hardware. Do not
   enable fast math or FMA contraction: clipping thresholds and addition
   order affect the output. Only `hammer_cuda.dll` is needed at runtime,
   next to the newly built launchers. Keep the companion and tools from
   the same revision together.
3. Start from a **copy** of a BSP and its matching PRT. Both tools update the
   BSP in place. Use the same game content and options as your CPU build:
   ```bat
   vvis.exe -cuda_auto -game "PATH_TO_MOD" "PATH_TO_MAP.bsp"
   vrad.exe -cuda_auto -both -final -game "PATH_TO_MOD" "PATH_TO_MAP.bsp"
   ```
   Keep your normal game, lighting and quality settings. Startup and
   host/device copies can cost more than CPU computation on small maps.

## Everyday Hammer use

Duplicate a full compilation config in Expert mode. Keep VBSP as-is.
Select matching private VVIS and VRAD executables and prepend
`-cuda_auto` to each tool's existing parameters. Example for Full VIS
and both LDR/HDR Final lighting:

```text
VVIS: -cuda_auto -game "$gamedir" "$path\$file"
VRAD: -cuda_auto -both -final -game "$gamedir" "$path\$file"
```

For GMod, add `-gmod_lights` to VRAD separately and supply a game
directory that can resolve the map's models and materials. The auto
flag never selects a game, changes quality, or enables the experimental
`-cuda` bounce solver.

### Optional repeat builds (VVIS only)

This section describes direct vvis.exe use. The newer
[vbuild driver](VBUILD.md#choosing-how-vvis-starts) instead requests
a per-map cache by default. Use its -nocache option for a fresh run.

When iterating on lighting, add `-viscache "D:\private\vis"` to
`-cuda_auto` on VVIS. Specify an existing, trusted, writable local
directory with an absolute drive path. Reserve `vvis-flow-v1.bin` in it
for the tool. It holds one result (up to 128 MiB of portal rows); use
a separate directory per map to avoid eviction. No cache is used by
default, in forced CUDA or verification mode, or on the CPU/fast/trace
paths. A hit still builds the current BSP's PVS, PAS, fog and water data.

The tool compares SHA-256 digests of both DLLs and the full solver
inputs, including geometry, ordering and flood masks. Missing, stale or
damaged entries cause a normal solve. Only completed GPU results replace
the slot; a write failure does not invalidate the compile. Checksums
detect accidental damage, not malicious replacement. Never use untrusted
or shared download directories. To reset, remove the file when idle;
after a crash, leftover `vvis-flow-v1.bin.<pid>.tmp` files can also be
removed when idle. Omit the option for a clean timing or a fresh solve.

To test this on a private copy, add `--viscache` to the VVIS smoke test
below. Choose a modest map that selects CUDA automatically. The test
always runs the full ordered CPU check first, then compares the entire
BSP after a miss, hit, deliberately damaged entry and repaired hit.

### VRAD

On local full Final jobs this requests `-cuda_sky`, `-cuda_transfers`
and `-cuda_leaf`. It requests sky only at the supported sample scale without
fast mode or texture coverage. Leaf-only jobs do not request face or
transfer work. The normal per-stage availability checks and CPU fallbacks
still apply. Unlike VVIS this is not a size threshold. To select fewer
stages, replace auto with the desired individual switches. Explicit
checks and `-no_sky_reuse` / `-no_transfer_reuse` still apply in any order.

`-cuda_auto` alone retains eligible local shadow results for HDR but
does **not** enable the optional LDR `-cuda_direct` queues described below.

For local non-incremental jobs, `-cuda_auto` also schedules detail prop
lighting on CPU workers when there are at least 128 props and multiple
threads. Blocks of 64 are merged in prop order, including any lightstyle
records. This does not require the GPU to be available. Individual CUDA
switches alone keep the serial detail pass.

During local non-incremental FinalLightFace work, auto mode also
indexes the occupied displacement patch cells by face on the CPU. It
visits just the face and its neighbors, retaining the SDK voxel order
and insertion order within each cell. This applies to the default
point-hash configuration. Without auto mode the original lookup is used,
except that `-cuda_leaf_check` compares both ordered patch lists whenever
the lookup runs. A leaf-only run does not assemble new face lightmaps.

Auto mode also assigns direct samples to patches in small blocks. When
blending indirect light on displacements it bounds tiles of up to 8 by 8
actual 3D luxel positions. A patch outside the influence distance even
at the nearest point of the box cannot contribute anywhere in the tile.
On bump-lit receiving faces the indirect blend transforms the normal
once per luxel instead of once per contributing patch.

For direct illumination, each tile of up to 8 by 8 displacement luxels
shares voxel lookups. Per-axis bit sets retain the exact search box of
each luxel, including the extra high cell. VRAD uses the original lookup
if the tile spans more than 16 cells on any axis, the radius is outside
0 to 512 units, or a coordinate is non-finite or has magnitude at least
1,000,000 units. Contributions still arrive in voxel and insertion order.

On a normal bounced build, `-cuda_leaf_check` checks per-patch area
and RGB sums. It also compares the weights and lighting channels of
both tiled blends against the per-luxel loops. A mismatch reports
the face and either the direct light style or the indirect pass.

### Optional static prop vertex lighting

For a local, non-incremental build with `-staticproplighting`, `-cuda_auto`
also accelerates vertex lighting. It does **not** turn it on by itself.
Keep the same model search paths as for CPU lighting. For example:

```text
VRAD: -both -final -cuda_auto -staticproplighting -game "$gamedir" "$path\$file"
```

The GPU traces opaque local-light shadows and sky ambient rays, and
traces the BSP including displacements for indirect samples. The SDK
still evaluates falloff, sunlight, luxels and color sums in light order.
The 40 sky and indirect directions are the SDK's normal fast **vertex**
sequence, even on Final maps. They are not the face sky directions.
A forced texture-coverage path or multiple active sky cameras keep
direct vertex shadows on the CPU. Embedded vertices are recovered on
the CPU; per-texel lighting, if enabled, is separate. No vertex GPU
pass runs with `-fast`, normal display or distributed lighting.

Look for `CUDA vertex shadows complete`, `CUDA vertex BSP complete`
(with bounces) and `CUDA vertex lighting complete` in each pass.
Missing modules or an interrupted/oversized batch keep the affected
work on the CPU. An ambiguous sequence of leaf hits can also require
an SDK walk; its count is reported separately from capacity retries.
The vertex count describes processed source vertices outside solids,
not the number of vertex colors in all rendered meshes and LODs.

### VVIS

This uses the same full visibility search, **not** `-fast`. After the
CPU flood pass, VVIS sums the number of candidate targets across all
directed portals. It tries CUDA at or above `clamp(portals, 512, 1024)^2 / 4`
candidate pairs, otherwise it stays on CPU without loading the companion.
The log reports the count, threshold and decision. This is a startup-cost
heuristic tuned on one RTX 2070 SUPER, not a guarantee or a time estimate.
The threshold affects which solver runs, not which paths it explores.
As noted below, the parallel CPU and ordered GPU can differ.

Use `-cuda` to force a GPU attempt regardless of size; `-cuda_check`
takes precedence over both options. Neither automatic nor forced CUDA
changes a fast or trace job into full VIS. Remove the switches to use
the SDK CPU path or select your original configuration to restore the
game's toolchain.

### Visibility radius at wide openings (optional)

A map can set a visibility radius using the first `env_fog_controller`'s
positive `farz`. The SDK normally compares one portal's center to the other
portal's vertices. This can reject a line through the edges of both
openings even when the endpoints are within the radius. Pass `-radius_bounds`
to **VVIS** to keep a rejected candidate if the two portal bounding boxes
are within that radius (with clipping tolerance). This is a lower bound
only; it does not declare anything visible or disable distance culling.
The existing `-radius_override <units>` still takes precedence over the map.

This changes the CPU candidate masks *before* CPU/CUDA selection. It can
change the PVS, PAS, lighting, file size, and compile and rendering costs.
It is off by default, including under `-cuda_auto`. It has no effect without
a visibility radius. For a regression check on a map with a positive
`farz`, add `--radius-bounds` to the VVIS check below. It requires an active
radius and checks CUDA against the same modified CPU policy, **not** the
stock game. Check the actual map in game as well.

## Garry's Mod lighting (optional, experimental)

Start with the game's own VRAD. For separate tests of this SDK's VRAD,
`-gmod_lights` enables `light_directional` on both CPU and GPU builds.
Each is an additional sun using the sky visibility test and its own
`SunSpreadAngle`. It does not create a sky ambient light or consume the
map's `light_environment` slot. The switch also matches the observed
GMod sun response on bump-lit materials: for each of the three bump
directions, use the positive cosine d weighted by (1+d)/2, then apply
the visible fraction of the sun. This is a fit to GMod reference
compiles, not a guarantee of exact output. It does not change the
flat lightmap or ambient sky calculation. It is independent of `-cuda`.

### Optional displacement supersampling

Use `-disp_extra` on VRAD to sample across displacement shadow edges.
For example, add it to `-both -final -gmod_lights -cuda_auto`. This
**changes the bake** and may take longer. It is separate from both
`-cuda_auto` and `-gmod_lights`, and also works on CPU. Omit it for the
SDK's usual displacement sampling. Neither `-fast` nor `-noextra` uses it.

The usual gradient test picks the cells. Evaluate a 2x2 sky pattern
and a 4x4 direct pattern on the displacement triangles, with a fresh
surface normal per point. This approximates the behavior observed on
GMod terrain; it does not reproduce every stock luxel. Add
`--disp-extra` to the VRAD check command to exercise the same setting
during strict checks and the optional reuse comparison.

### Mounts and limitations

**This is not a full GMod compatibility mode.** The stock SDK normally
resolves relative search paths from the installation containing the tools,
not from the parent of the directory named by `-game`. A private build
can therefore open the correct BSP but silently miss models, materials or
lighting definitions. Use a private mod profile with absolute search paths
to your game, addons and VPKs, and check the log for missing assets. The
game's mount configuration is not reproduced automatically. In particular,
matching CUDA and CPU bounces cannot validate content common to both.
Use `--gmod-lights` with the smoke test below to pass the VRAD switch.
The test treats an unavailable model reported by VRAD as a failure.

VRAD also accepts the SDK's 64-byte v6 static prop records on input.
It expands each record in memory but keeps the original v6 game lump.
Other unsupported versions or an inconsistent v6 layout still require
rebuilding the map. This does not supply missing models. For a previously
lit BSP, include `-staticproplighting` to rebuild baked vertex lighting
and set its level flags; otherwise the flags are cleared even if the
old embedded VHV files remain. Use `-cuda_auto` to accelerate this work.

Windows x64 VRAD warns about materials with nonpositive texture dimensions
referenced by the active faces. A missing material at VBSP time can leave
its name in the BSP but no size or reflectivity. Fix the material mount
for **VBSP**, then rebuild from the VMF; changing just the VRAD game path
cannot repair the saved values. Normal lighting continues with the stored
data. Strict VRAD CUDA checks stop before lighting. Unused entries, valid
black materials and VVIS-only comparisons do not trigger this check. It
does not prove every texture, model or addon is present.

## Final sky lighting (VRAD, Windows x64)

For a map with a `light_environment`, keep your full-quality options and
add `-cuda_sky` to the **VRAD** command. This is independent of the bounce
switch (`-cuda`). For example, in a duplicated Hammer Expert configuration:

```text
-both -final -cuda_sky -game "$gamedir" "$path\$file"
```

For a separate GMod installation, replace `"$gamedir"` with the absolute
path of the private profile above and add `-gmod_lights`. Include the
mounted games you use: for example, a missing
`GarrysMod/sourceengine/content_cstrike.vpk` can leave props out of the
shadow geometry. A successful exit code alone is not a content check.

Look for `CUDA sky complete:` twice for `-both`, and check for warnings.
HDR may trace fewer packets or none if its other packets were reused
(see `Sky reuse matched:` below). The regular mode uses the CPU if CUDA
is unavailable, there is no ambient sky light, or this is not local full
face lighting with 16x sky sampling. Texture shadows and recursion through
multiple sky cameras also keep their original CPU path. **Do not remove
quality flags just to enable acceleration.** The switch does not accelerate
`-onlydetail`, `-onlystaticprops` or distributed lighting.

## Patch visibility (VRAD, Windows x64)

For maps with VIS and indirect lighting, try **`-cuda_transfers`** on
VRAD. It is independent of `-cuda_sky` and the bounce switch `-cuda`.
For example, append it to a working Final command without changing its
material search paths or quality options:

```text
-both -final -cuda_sky -cuda_transfers -game "$gamedir" "$path\$file"
```

For GMod follow the separate-profile instructions above. A map without VIS
(e.g. a leaked or deliberately unsealed map) has no patch transfers: VRAD
runs direct lighting only, even with `-final`. Likewise `-bounce 0`,
incremental, detail-only, static-prop-only and distributed builds are not
transfer tests. With `-both`, expect a nonzero `CUDA transfers complete:`
count for LDR. For HDR look for either a second completion or
`Transfer reuse matched:` (see below). Device startup and worker synchronization
can exceed the saving. Time the same input with and without just this
switch. Remove it if it is slower; the CPU path still caches visible faces
per source cluster.

## Building the ray tree (VRAD, Windows x64)

Rebuild the x64 raytrace library along with VRAD. For a local,
non-incremental job with `-cuda_auto` and no verification switches,
the CPU counts triangles against four candidate planes at a time.
Look for `Batched ray tree:` and the number of nodes that used this
path. Tiny lists and non-finite geometry use the scalar classifier.
The two paths share candidate order, costs, empty-space growth and
tie breaking. The SDK's existing entry point still uses scalar counting.

## Reusing the ray tree across -both

With the matching x64 launcher, `-cuda_auto` can also skip building the
same CPU ray-tracing tree twice. On local, non-incremental jobs requesting
both sky and transfer acceleration, check for `Ray tree reuse saved:`
and `Ray tree reuse matched:`. The ordered triangle IDs, vertices and
flags must match exactly. VRAD copies only the bounds, nodes and index
list, converts the current triangles for intersection, and still uses
the current materials and colors. The extra snapshot is limited to
128 MiB and 1/32 of available physical and commit memory at setup.
A miss, a missing launcher interface, a strict check, `-no_sky_reuse`
or `-no_transfer_reuse` means independent tree builds.

## Reusing leaf intersections across -both

With the matching x64 VRAD launcher and DLL, local `-both -cuda_auto` jobs can
save LDR leaf-ray intersections while the CUDA leaf path is active.
Check `Ambient reuse saved:` and `Ambient reuse matched:` for ray counts.
The separate `CUDA leaf complete:` count includes restored rays; it is not
a count of GPU launches. The in-memory snapshot is limited to 1 GiB
and a fifth of available physical and commit memory at allocation.
It is additional to sky and transfer storage and never written to disk.

VRAD checks all scene arrays, directions and per-leaf point counts, then
compares every origin in a leaf before copying hit surfaces and flags.
HDR still evaluates its own lighting and probe selection. Vertex probes
are never restored. A changed origin retraces that leaf. Insufficient
memory, an incomplete LDR pass, a CPU retry in LDR, a different scene, a missing launcher
interface, verification switches, `-no_sky_reuse` or `-no_transfer_reuse`
leave the ordinary tracing path in place. Look for `Ambient reuse skipped:`
when VRAD discards the snapshot. Deliberate opt-outs and a missing
launcher interface need not produce a message.

## Optional direct shadows (VRAD, Windows x64)

Try `-cuda_direct` **in addition to** the usual `-cuda_auto -both -final`
on a copy of the map. In CPU-limited runs, compare both modes with the
same thread count. Do not reduce your worker count just to use this.
The new queues compete with ambient sky for GPU time. The local queue
also repeats the CPU cone, normal and falloff tests to avoid tracing
unlikely candidates. The regular light loop still evaluates those terms
in SDK order. Either cost can make the extra queues slower.
They are not enabled by `-cuda_auto` alone.

This switch requests Final sky and uses its LDR scene and in-process
shadow storage. Use the matching launcher, VRAD DLL and CUDA companion.
Single exposures, a redirected VRAD DLL, `-no_sky_reuse`, strict sky
verification, missing ambient sky, unsupported cameras, texture shadows
and unavailable storage do not use the new queues.

* The local queue sends four origins to one point, spot or surface light.
  It groups work by emitter and skips small submissions. Rays that would
  need SDK packet splitting, unsafe lengths and stack overflows defer to
  the original CPU tracer.
* The sun queue handles the primary soft sun's 30 directions as a set.
  Each has its own SSE length table. Recursive rays use the ordinary
  sky length. Unresolved sets are retraced as a whole.
* The GPU supplies only binary visibility. VRAD checks the inputs again
  when computing the contributions in the original light and style order.
  It traces missing masks on CPU, including after a queue failure. Both
  queues end before the shared scene is destroyed. Local staging can use
  another 2.16 MiB of host RAM per worker (32,768 entries at 69 bytes
  each on x64), separate from the shared 512 MiB sky buffer below.

Look for `CUDA direct local complete` or `CUDA direct sun complete`
and `CUDA direct used`. Counts are packets, not individual rays.
Submitted work may include unused candidates. The used count covers
LDR lookups, not HDR reuse. Static prop lighting uses neither queue.
`CUDA direct interrupted` names the first failed operation, not a driver
error code. Rerun without `-cuda_direct` to isolate these queues.

For a separate validation run replace `-cuda_direct` with
`-cuda_direct_check`. This verifies GPU masks against CPU ray tests
before use, and checks consumed masks and sun sums in both passes.
It requires at least one usable GPU result in LDR, a matching HDR
buffer and successful queues. It allows explicit CPU deferrals, which
are counted separately. A mismatch or incomplete check fails the run.
Use only a **copy**: the launcher can write LDR before an HDR failure.
Do not combine this check with `-no_sky_reuse` or `-cuda_sky_check`.

## Reusing Final sky weights within a pass

On x64, VRAD reuses weights only when it has a CUDA sky
mask for a Final ambient sample. CPU-only lighting and
vertex rays skip this table. Each worker remembers the
last four-lane normal basis. All lanes, including any bump
bases, must match bit for bit. The first group records the
basis. The next matching group records the direction weights
and normalization. Later matches still use their **own**
visibility masks, in the original direction order.

The table uses less than 170 KiB per worker. VRAD releases
it after each pass. Allocation failure or a ray that needs
a CPU retry leaves the ordinary calculation available.
There is no new flag or file. This is separate from sharing
a completed coefficient between LDR and HDR.

## Grouping sky samples (VRAD, Windows x64)

In a local Final LDR pass with CUDA sky visibility, one worker
can send regular samples from several faces in the same call.
It takes another face only while it has fewer than 32 groups
and fewer than eight faces. Each group holds up to four
samples from one face. A partial group at the end of a face
still counts as one group. The next face may
take the total past 32. The worker splits requests at the
usual buffer limit and sends the remainder without waiting
for another worker.

Each group keeps its face and starting sample index.
Only groups that pass the sky visibility filter request
masks. On a GPU failure, VRAD can still trace on the CPU.
The worker finishes all regular lighting in the batch
before checking gradients.

For adaptive sampling, each face still selects its own points
from its own lightmap. One group tests four positions around
one selected point. The worker can combine the default style
across the faces it already holds if all need supersampling,
the ambient style is zero and the rectangular lightmaps total
at most 1,024 cells. This bounds the temporary storage. Other
styles and larger sets run one face at a time.

A group keeps its face and sample index through the sky test
and the direct lighting calculation. The worker drains the
last partial batch before recomputing any gradients. Nothing
from the next pass is selected early.

This also applies to the LDR pass of `-cuda_sky_check`.
HDR, incremental lighting, MPI, patch dumps, supersampling
visualization and GPU prefetch of direct shadows keep the
single-face path. No new switch or cache file is needed.

## Reusing Final sky samples across -both

Regular and adaptive samples share one scratch buffer per worker.
Within one gradient pass VRAD can trace the sky for several selected
groups together. The winding test, the grouping of four lanes and
the order of lighting accumulation are unchanged.

A matching x64 launcher and `-cuda_sky` let the HDR pass reuse the
**uncolored** result of LDR sky integration. VRAD first compares
the ray scene and sampling directions. Each group of four must then match
positions, normals (including bump bases) and 3D sky recursion inputs
exactly. HDR still applies its own PVS, light style and color and chooses
its own adaptive supersamples. An adaptive group looks up the original
face and sample, not its order in a gradient pass, and must pass the
same full input comparison. Unmatched groups are traced normally.
`Adaptive sky matched:` is a subset of `Sky reuse matched:`, not extra
packets to add to the total.

Look for `Sky reuse saved:` and `Sky reuse matched:`. The optional buffer
lasts only for this process and uses up to 512 MiB of RAM, also capped at
one tenth of available physical and commit memory at allocation. If the
initial grid estimate is too small, it commits additional pages within
that budget. Groups that do not fit are traced again as usual. As for
transfers, no cache is shared through a file or with an alternate DLL.
Use `-no_sky_reuse` to trace all groups independently. `-cuda_sky_check`
always checks both passes without sharing results between them.

The same budget can hold the visibility sums of the 30 shadow tests
for the primary soft sun. Look for `Sun visibility saved:` (LDR) and
`Sun visibility matched:` (HDR; four
positions per packet). This is not a count of ambient sky directions.
Reuse requires the same scene, sun direction and spread, camera,
positions and recursion decision. Regular samples and the four rows of
each adaptive grid are separate. Brightness, light styles and shading
are evaluated again. A missing entry is retraced, not treated as shadow.
This does not persist between runs or depend on the VVIS disk cache.

For point, spot and emitting surface lights, LDR traces shadows against
opaque geometry (on CPU unless requested above) and saves four
visibility bits per packet. Look for `Local visibility saved:` in LDR.
In ordinary runs each
`Local visibility matched:` packet saves one CPU `TestLine` call in HDR.
`Local visibility retraced:` counts HDR calls that still required tracing.
Do not subtract matched from saved: the two passes may select different
samples. Fully blocked is a valid result, distinct from a missing entry.

The four origins and endpoints (including any surface offset) must
match in the same verified scene. Adaptive sun and local shadows share
positions, not results. Emitter indices outside 0..255, changed inputs
and missing records fall back to tracing. If the shared arena fills,
look for `Sky reuse: storage limit reached`. HDR still evaluates PVS,
styles, cone, distance, normals and color. Static prop lighting and
texture coverage do not use these face masks. The same
`-no_sky_reuse` and strict sky controls apply.

Sky, transfer and leaf workers use up to two regular CUDA
streams per context. If the second stream runs out of memory
at setup, the first remains usable. Each stream has separate
upload and download buffers. The four-ray groups and CPU
accumulation order do not change.

Ambient sky can use up to four extra streams. VRAD tries
to create them at setup, after uploading the scene, only
if both regular streams have enlarged buffers (256 packets
each). It skips this step if a regular stream is missing
or the buffers fell back to 128 packets. If memory runs out
while adding streams, VRAD keeps those already set up.
Other errors at this step fail CUDA sky setup. Ordinary
VRAD falls back to the CPU; strict sky checks fail.

Together the four extra streams use up to 76,720 bytes
of pinned host buffers and 76,720 bytes of device buffers.
These totals exclude allocator and stream overhead.

The first request in the queue gets the next free regular
stream. If both are busy, a request of up to seven packets
can use a free extra stream. Each such batch holds at most
seven packets. No request jumps the queue or waits for more
requests to arrive before launching on an eligible stream.
Sun, local lights, transfers and vertex rays do not use these
extra streams.

## Reusing patch transfers across -both

With the matching Windows x64 launcher, `-cuda_transfers` can reuse the
normalized LDR transfer rows in HDR **within one process only**. VRAD
compares the ray scene, PVS, ordered face/cluster lists, patch geometry,
windings and sky flags byte for byte before attaching the rows. It never
reuses light colors or bounce results. Each nonempty row is normalized
directly into the launcher's process-private allocation. A directory
records patch indices in allocation order without changing the order
of terms within a row. CPU gathers can process receivers in storage order
after checking that every patch occurs exactly once, including empty rows.
Look for `Transfer rows in place:` after LDR and
`Transfer reuse matched:` in HDR. The address reservation is capped
at 4 GiB (1280 MiB for the key) and one sixth of available physical
and commit memory at setup. VRAD commits space on demand in blocks
of up to 2 MiB and checks the one-fifth budget again before publishing.
If a block fails, subsequent LDR rows use the normal heap, and the
entire HDR table is computed independently. A row reservation failure,
a changed scene and a rejected row directory have separate log messages.
With local automatic CPU bounces and at least four threads, VRAD may also
start the LDR leaf intersection work before the bounces. Look for
`Leaf lead: matched` to see how many rays were actually used. It checks
the scene again after the workers join, verifies each group of origins,
and traces missing or mismatched samples at normal shading time.
If reserving the ambient snapshot would leave less than five times
the committed transfer storage available, VRAD postpones ambient work
(`preserving transfer budget`). Other allocations can still change
the available memory before publication.
No sidecar or shared disk cache is created.

Different inputs, insufficient memory, an older launcher or a loaded
`vrad.redirect` module mean ordinary independent calculation. Add
`-no_transfer_reuse` to compare independent passes. The strict
`-cuda_transfers_check` mode always traces and checks both passes.

On x64, each worker can now queue up to 128 whole transfer rows,
flushing after 65,536 tests or a final overshooting row.
Regular sky and transfer streams can combine requests up to
twice their individual limits. If the first enlarged buffer
runs out of memory, the original limit is tried before
abandoning CUDA.

For local automatic transfers with CPU bounces, VRAD prints
`Reflected light:` when it can reserve 16 bytes per patch. Each bounce
precomputes emitted RGB times reflectivity for ordinary receivers;
directional bump receivers retain the original arithmetic. Groups of 64
receivers share a work assignment, not a sum. Add `-cuda_leaf_check`
or `-cuda_transfers_check` to `-cuda_auto` to compare the complete
unpacked light arrays to the original loop after each such gather
(`Reflected light verified:`). Explicit CUDA bounces still use
`-cuda_check` for their own independent comparison.

## Leaf ambient lighting (VRAD, Windows x64)

**Large maps, including CPU builds:** the BSP stores each leaf's first
ambient sample in 16 bits. Per lighting mode, VRAD leaves lists of up to
65,536 samples unchanged. Above that, it reports `Leaf ambient: reduced`
and removes samples that are easiest to reconstruct from the others in
the same leaf. It keeps at least one per previously lit leaf. This is
lossy, but avoids silently reading another leaf's lighting. The logged
gamma delta is for single removals, not a bound on final image error.

Add `-cuda_leaf` for local, non-incremental ambient cubes. This can run
even without VIS or bounces. A typical high-quality invocation is:

```text
-both -final -cuda_sky -cuda_transfers -cuda_leaf -game "$gamedir" "$path\$file"
```

As above, a separate GMod install needs a private mod profile and
`-gmod_lights`. For each mode look for `CUDA leaf complete:`, the number
of completed rays (including any restored from LDR), and CPU retries. VRAD uploads its actual
displacement collision trees, including triangle and leaf order.
An unusually deep BSP can send an individual ray back to the CPU;
an interrupted batch is recomputed there as well. Remove just
`-cuda_leaf` to use ordinary leaf tracing.

## What is accelerated

- **VVIS**: the full PortalFlow search. BasePortalVis, sorting, cluster merge,
  cross-checking and compression stay on the CPU. Fast VIS and trace mode
  do not use this search. Polygons with more than 31 vertices use the CPU.
- **VRAD, `-cuda_sky`**: ambient sky visibility during BuildFacelights.
  The CPU supplies the original kd-tree, triangles and 2,592 directions.
  A packet holds four sample positions. Four CUDA lanes traverse the tree
  together, matching the SDK's packet-wide pruning and sky recursion.
  Warp ballots advance several packets at once. The votes are masked
  back to groups of four before deciding which children to visit.
  A packet that reaches a leaf waits there; retries and completed
  packets leave as whole groups. If a wall and the sky are
  equally close to a ray's origin, the first hit still wins.
  For ambient sky, one warp processes eight nearby directions
  for the same four sample positions and writes the answers at the original indices. This
  does not reorder the solar disc or the static prop directions.
  VRAD still chooses adaptive samples, filters lights and accumulates
  in the original order. Sun, point and spot lights, transfer construction,
  leaf ambient lighting and static props are not accelerated by this option.

  **Global groups (ambient sky and transfers).** A long
  triangle can appear in thousands of leaves. To avoid
  retesting it, VRAD can track up to 64 triangles that
  appear more than once. This requires at least 64 triangles
  in the scene, more list entries than triangles and disjoint
  lists for the leaves. The context also needs a branch index:
  a box per node that bounds possible hits in that subtree.

  VRAD groups tracked triangles at the end of each eligible
  leaf's list on the GPU. A group needs at least three entries
  and no duplicate triangle indices. All triangles in that
  leaf must have the same hit ID. VRAD keeps mixed leaves in
  their original order and never changes the CPU tree.

  On their own these global groups must cover at least a
  quarter of all list entries. Primary ambient rays and transfers
  can also qualify with local groups, as described below.

  Each primary ambient ray and each transfer ray starts
  with an empty 64-bit mask. A ray skips a group only if
  it has tested every triangle in it.
  Retesting a triangle cannot help: its distance is
  unchanged and only a closer hit wins. The leaf still counts
  as nonempty for the packet's stop test. Other rays sharing
  the lists still test them without the mask.

  **Local groups.** A transfer or primary ambient ray can
  also remember one page of up to 32 other triangles. Each
  page has a number. On changing pages, the ray forgets the
  previous page: bit 5 on two pages means two different
  triangles. The global 64 bits stay valid throughout.

  VRAD assigns pages to triangles outside the global set
  that appear at least 32 times. A leaf can put a group
  from one page at the **start** of its list. The group
  needs at least two distinct entries. A repeated index
  on the chosen page or in the global set rules out the
  local group, as does a mix of hit IDs in that leaf.

  The ray skips the local group only if its current page
  mask records every member. Otherwise it tests the whole
  group. It checks the middle normally even when it skips
  both the start and the end.

  Count entries in eligible groups across the whole tree,
  not rays or distinct triangles. One leaf can have just
  a local group. The thresholds are inclusive:

  - At 25% global coverage or above, VRAD can use global groups
    alone. It adds local groups for transfers if they
    cover at least 12.5% of all entries.
  - Below 25% global coverage, VRAD needs at least 25% local
    coverage to enable both groups. It also needs either:
    - at least 12.5% global coverage, or
    - at least 6.25% global coverage and at least 12.5% of
      all entries in local prefixes covered by a sibling.

  Two leaves are siblings if the same split leads directly to
  both. Count a leaf's entire local prefix if its sibling's
  prefix includes all the same triangles on the same page.
  For example, if one prefix contains A and B and its sibling
  contains A, B and C, only the two entries in the smaller
  prefix count. Equal prefixes count on both sides. This
  estimates reuse at setup. At run time the ray must have
  recorded every bit of the prefix on the same page.
  Other bits on that page are irrelevant.

  Primary ambient rays keep the original global-only policy
  if the top 64 candidates account for at least 25% of entries
  **before** leaf eligibility checks. Only when that initial
  count falls short does VRAD try the combined rule for sky.
  A sky-camera ray never uses either mask.

  Global groups use spare words in the branch index and
  up to 24 MiB of host scratch after VRAD frees the
  per-triangle boxes. For one sky or transfer context, local
  groups together need at most 8 MiB of host scratch and
  8 MiB on the GPU. Without host space for pages, the
  25% global requirement applies. If only the GPU page
  allocation runs out of memory, VRAD keeps the selected
  global groups and tests every local entry normally.
  No extra switch is needed.

  Check VRAD's stderr or use `-verbose` with vbuild.
  Example lines from different stages of CUDA setup:

  ```text
  CUDA triangle reuse: ambient sky enabled.
  CUDA local sky groups: enabled.
  CUDA triangle reuse: transfers enabled.
  CUDA local transfer groups: enabled.
  ```

  These lines do not go through VRAD's map log. They do not
  count skipped tests. The first line of each pair reports
  global groups and the second reports local groups. Each can
  say `disabled`; it does not distinguish an ineligible
  scene from insufficient memory for the optional data.

  **Ambient branch index.** Only the first ambient trace
  uses this index to skip pending subtrees. It covers whole
  triangles, including parts outside a leaf. A nearer sky
  hit can replace a wall hit. The GPU skips a subtree only
  if no ray can get a closer hit before its endpoint and
  at least one ray keeps the packet moving through it.

  This shortcut requires a tree that fits the stack.
  Each ray needs an origin within ±32768 on every axis
  and a length of at most 131072. Each sky context owns
  a separate branch index: up to 32 MiB on the GPU and up to
  64 MiB on the host during setup. Local pages can add up to
  8 MiB on the GPU. An oversized branch index
  or insufficient memory for it leaves the ordinary GPU walk
  in place. An upload or synchronization error instead
  triggers CPU fallback or stops a strict check. The batch
  log does not count skipped branches.
- **VRAD, `-cuda_transfers`**: visibility between patches during
  BuildVisLeafs. The GPU uses finite ray segments, not sky visibility.
  The host preserves the SDK's eight sign buckets and four-ray groups,
  including padding, per row. Independent rows are batched. Form factors,
  thresholds and accumulation stay on CPU in the original order. Local
  workers share the load of large clusters in ranges of complete rows;
  the MPI callback path still processes whole clusters. A rejected
  packet is recomputed on CPU as the original four rays; the log reports
  a mixed pass and HDR transfer reuse is disabled. Device errors and
  unknown results still replay complete uncommitted batches on CPU.
  Strict transfer verification rejects any retry.

  On trees that fit the traversal stack, a packet can stop once
  all four rays have opaque hits strictly before their endpoints.
  On those same trees, VRAD can skip a branch saved on the
  stack if it cannot block any ray that is still open. The
  transfer branch index covers whole triangles, including
  parts outside a leaf. Blocked rays still vote in every
  visited branch. As with ambient sky, a ray can skip groups
  of repeated triangles (see **Local groups** above).

  Per transfer context, the optional GPU branch index uses
  32 bytes per node. Local groups can add 8 bytes per node.
  Together these arrays use at most 40 MiB on the GPU.

  During setup, the host holds the branch index (up to
  32 MiB) plus the larger of two scratch requirements:
  32 bytes per triangle for bounds, or 8 bytes per triangle
  plus 4 bytes per list entry and up to 8 bytes per node
  for grouping. This totals at most 64 MiB on the host.
  Oversized trees or lists, endpoints outside
  ±32768 on any axis and insufficient memory for the branch
  index leave the ordinary GPU walk in place.
  If branch index upload or synchronization fails, VRAD warns
  and uses the CPU. Strict transfer verification fails.

  `CUDA transfers complete:` reports rays, packets and
  batches. It does not report which branches were skipped.

  Regardless of tree depth, each stream can sort batches of at least
  32,768 packets. The GPU sorts indices by mean direction. Only the
  execution order uses this hint. The exact kernel reads the original
  endpoints and writes the original result slots. Per stream this uses
  up to 2 MiB of extra arrays plus CUB scratch space. If this optional
  allocation runs out of memory, or a sort would exceed its workspace,
  the same kernel runs in input order.
- **VRAD, `-cuda_leaf`**: walk the BSP, test sky windings, lightmap
  rectangles and displacement intersections for the 162 directions per
  sample. The SDK still generates positions, reads luxels, computes
  colors and prunes ambient samples.
- **VRAD, `-cuda`**: gathering indirect light for each bounce.
  Direction factors are computed once on the CPU using SDK normalization.
  The GPU sums in original transfer order. The CPU still propagates light
  through the patch hierarchy and decides when to stop. Most useful for
  dense transfer matrices with many bounces. A table over 1 GiB stays on CPU.

## Verification

Replace `-cuda` with `-cuda_check` on a full compile, **not** a timing run.
Check the exit code and log; do not accept a fallback as a GPU measurement.

- VVIS prints `CUDA verified ... ordered PortalFlow rows`. Ordinary parallel
  CPU VVIS can read either the preliminary flood or the finished result of
  another portal depending on timing. The GPU targets the **serial SDK sort
  order**. CPU workers independently recompute each row using proposed
  earlier rows and original flood rows for everything else. Row zero uses
  no proposed data. By induction, matching every row verifies the serial
  result. This can take as long as a full CPU compile. Do not use with
  `-fast` or `-trace`.
- VRAD prints `CUDA verified bounce ...` per iteration. It compares the
  unquantized receiver arrays byte-for-byte with CPU recomputation on the
  same input, before CollectLight. Run with bounces enabled on a lit map
  with transfers. A successful comparison does not imply that two separate
  multithreaded VRAD builds produce byte-identical BSPs.

For sky visibility, replace `-cuda_sky` with `-cuda_sky_check`. This
repeats the SDK sky tests for the same four positions, including adaptive
supersamples, and compares the four visibility bits or the all-skipped
decision for every direction. On a weight-table hit it also compares
the uncolored coefficients bit for bit with the SDK loop. Look for
`CUDA sky weights verified:` per pass. A zero count means no replays
were checked. An unsupported pass, no packets, a mismatch
or a CPU retry fails this check. It tests neither unrelated lighting stages
nor compatibility with another game's VRAD. To check an existing VIS
result on a **new copy**, without re-running VVIS or checking bounces:

```bat
python src\utils\hammer_cuda\check_map.py --only vrad --final-sky --bin game\bin\x64 --game PATH_TO_MOD PATH_TO_MAP.bsp NEW_OUTPUT_DIR
```

For a small sky contact test without a BSP, open an x64 MSVC developer
prompt in `src\utils\hammer_cuda`. Set `BIN` to a writable test directory
containing a copy of the built `hammer_cuda.dll`. A CUDA GPU is required.

If the command wraps, copy it from the Markdown source.

```bat
cl /nologo /std:c++17 /O2 /EHsc check_sky.cpp /Fo"%BIN%\check_sky.obj" /Fe:"%BIN%\check_sky.exe" && "%BIN%\check_sky.exe"
```

This checks the SDK rule for a ray starting exactly on a triangle versus
one representable float above or below it. It checks four-lane masks,
including sky recursion and skipped directions, not GMod's choice of
lightmap sample positions. Six callers also share one sky
context, mixing requests of one to eight packets with
requests at the 128-packet limit. The test checks every mask, guards
the end of the output and verifies the total packet count.
A mismatch, missing DLL or failed trace returns a nonzero
exit code.

If the sky context processed at least one batch, look for
`CUDA sky queue:` on stderr at destruction. On success,
the first number counts extra streams created. The next two
count batches sent to those streams and all batches in the
context, respectively. A positive extra batch count confirms
use. A zero count is possible even with four extra streams:
the test does not force concurrent arrivals.

In the same environment, test single-receiver shadows. This checks
static prop exclusion, co-located endpoints, recursion through a sky
camera, invalid directions and the full batch boundary.

```bat
cl /nologo /std:c++17 /O2 /EHsc check_vertices.cpp /Fo"%BIN%\check_vertices.obj" /Fe:"%BIN%\check_vertices.exe" && "%BIN%\check_vertices.exe"
```

To exercise the process-local ray tree and sky buffers without a map or
GPU, use the same x64 prompt in `src\utils\hammer_cuda`. Set `BIN` to a
private writable directory containing the SDK x64 runtime DLLs (including
`tier0.dll` and `vstdlib.dll`). The test links against the SDK libraries.
It compares a restored tree to a fresh build, rejects input changes and
truncated buffers, and tests sky growth and misses under a tight budget.
It checks sun visibility hits and misses after changes to the direction,
spread, camera transform, recursion, sample position or adaptive row.
It also checks all 16 local masks, changed endpoints and origins,
emitter bounds, mixed-size records and storage exhaustion.
It compares scalar and batched trees when the candidate spacing changes, checks
leaf surface and flag order, and rejects changed sample positions, changed scenes,
partial saves, disabled sharing and short buffers. It also checks that
speculative hits are not published directly, that shading replaces
mismatched samples, and that the transfer directory rejects invalid
counts, missing rows and duplicates before installing pointers.
The memory tests cover the exact budget boundary with and without an
earlier ambient snapshot. See [Part 1](PART1.md) for the winding test.

```bat
cl /nologo /O2 /EHsc /MT /DWIN32 /DWIN64 /DPLATFORM_64BITS /DCOMPILER_MSVC /DCOMPILER_MSVC64 /DNDEBUG /DVRAD /DPROTECTED_THINGS_DISABLE /D_CRT_SECURE_NO_WARNINGS /I. /I..\vrad /I..\common /I..\..\common /I..\..\public /I..\..\public\tier0 /I..\..\public\tier1 check_pair.cpp /Fo"%BIN%\pair.obj" /Fe:"%BIN%\pair.exe" /link /libpath:..\..\lib\public\x64 raytrace.lib mathlib.lib tier1.lib tier0.lib vstdlib.lib user32.lib advapi32.lib /OPT:REF && "%BIN%\pair.exe"
```

To test concurrent leaf and vertex BSP traces without SDK assets,
use the same x64 prompt and set BIN to the companion DLL directory.
Eight workers share one scene. The expected UV, fraction and result
type distinguish different points, directions and submissions.

```bat
cl /nologo /std:c++17 /O2 /EHsc check_leaf.cpp /Fo"%BIN%\check_leaf.obj" /Fe:"%BIN%\check_leaf.exe"
"%BIN%\check_leaf.exe"
```

With the same SDK runtime and build prompt, test the CPU patch lookup.
The fixture links the actual SDK sample hash and checks negative cells,
a disconnected query, slot order, reset and out-of-range fallback.

```bat
cl /nologo /O2 /EHsc /MT /DWIN32 /DWIN64 /DPLATFORM_64BITS /DCOMPILER_MSVC /DCOMPILER_MSVC64 /DNDEBUG /DVRAD /DPROTECTED_THINGS_DISABLE /D_CRT_SECURE_NO_WARNINGS /I. /I..\vrad /I..\common /I..\..\common /I..\..\public /I..\..\public\tier0 /I..\..\public\tier1 check_patches.cpp ..\vrad\samplehash.cpp /Fo"%BIN%\\" /Fe:"%BIN%\patches.exe" /link /libpath:..\..\lib\public\x64 mathlib.lib tier1.lib tier0.lib vstdlib.lib user32.lib advapi32.lib /OPT:REF && "%BIN%\patches.exe"
```

To verify transfer visibility, replace `-cuda_transfers` with
`-cuda_transfers_check`. VRAD compares each ray with the SDK stream;
no rays, a failed launch, a retry or disagreement fails the check.

Two distinct patches can have identical endpoints after the normal
offset (e.g. on gm_okinawa). A zero segment participates in the CPU's
four-lane traversal; it is not removed from the packet. Nonzero deltas
whose squared lengths underflow are still rejected. To test these cases
and concurrent submissions without a BSP, run the following in an x64
MSVC developer prompt, from this directory. Set BIN to the directory
containing the compiled hammer_cuda.dll.

```bat
cl /nologo /std:c++17 /O2 /EHsc check_segments.cpp /Fo"%BIN%\check_segments.obj" /Fe:"%BIN%\check_segments.exe"
"%BIN%\check_segments.exe"
```

Use the same prompt and BIN to run `check_packets.exe`. This
synthetic tree combines 24 successful stack pushes, overflow
on the next push, a hit in a leaf visited only by a
neighboring ray, early exits and sky recursion. It checks
both direct queues, mixed signs, zero length, variable sun
offsets, partial warps and the output limit. A second tree
checks a packet that needs blockers in different leaves.
In `PendingSegments`, a short ray hits a plane past its end.
A longer ray, already blocked, leads the group to a leaf
containing a closer triangle that blocks the short ray.

In its own tree, `PendingSky` checks that a nonempty
leaf stops the packet even when none of its triangles can
improve an earlier hit. An empty leaf must not stop it.
Two more cases check resumption and a nearer sky hit
that replaces a wall in only two lanes.

`Mailboxes` checks four cases:

- `Stop`: a nonempty leaf must still stop the packet after
  a ray skips all 64 triangles.
- `Prefix`: an untracked triangle precedes the group.
- `Tie`: a wall precedes a sky triangle at the same distance.
- `Partial`: only bit 63 is new to the ray. It must test
  the group rather than skip it.

Each case runs one sky test. In `Prefix` and `Partial`,
two transfer packets also start in different leaves.
Only their longer segments should hit the blocker: the
untracked triangle in `Prefix` or triangle 63 in `Partial`.

Host checks cover the 25% threshold, duplicate entries,
overlapping lists and the contents of all three test leaves.

`LocalLimits` checks the one-eighth and 32-reference thresholds.
`LocalMajority` checks both coverage floors when local groups
cover more entries, for both ambient and transfer rays.
`LocalSky` places a wall in a different page, a partly
known group or an untracked middle, plus an open control.
`LocalCeiling` pairs a primary page with three sky-camera
probes: clear, partly blocked and blocked. `LocalMajority`
also checks the initial 25% sky gate with one mixed leaf.
`LocalGroups` checks two pages with identical bit positions,
a partially seen group, and leaves where the ray must still
test the end or the middle after skipping the start. It
also checks that a mixed hit ID, a repeated global index
or a repeated index on the chosen page rules out a local
group. The packet checks compare result masks; they do
not count skipped triangles.

A shallow tree also tests all 16 transfer masks in mixed
directions at 32,767, 32,768, 32,769 and 65,536 packets.
This verifies the returned masks in either order, not the
availability of sort scratch.

Copy each command from the Markdown source if the terminal
wraps long lines.

```bat
cl /nologo /std:c++17 /O2 /EHsc check_packets.cpp /Fo"%BIN%\check_packets.obj" /Fe:"%BIN%\check_packets.exe" && "%BIN%\check_packets.exe"
```

The test uses trees that require 24 and 25 stack entries.
The latter must request a retry. Leaf lengths 0, 1, 2, 3, 17
and 65 test the first and last index; equal-distance sky and
wall hits check that the first hit still wins. The ordinary
run checks results, not unused reads beyond a leaf. Use both
tools below on the same executable to check device accesses
and warp synchronization (CUDA Toolkit on PATH).

```bat
compute-sanitizer --tool memcheck --error-exitcode 31 "%BIN%\check_packets.exe"
compute-sanitizer --tool synccheck --error-exitcode 31 "%BIN%\check_packets.exe"
```

Verify dispatch separately with a CUDA profiler. Matching
masks cannot distinguish the optimized and fallback kernels.
Count `segments`, `visibility` and `localSky` launches across one
complete, successful run of `check_packets.exe`. With enough
memory for the optional data, expect these totals:

- 65 `segments<false,false>`
- 93 `segments<true,false>`
- 6 `segments<true,true>`
- 8 `visibility<false,false,false,false>`
- 16 `visibility<false,true,false,false>`
- 4 `visibility<false,true,false,true>`
- 1 `visibility<false,true,true,false>`
- 66 `visibility<true,false,false,false>`
- 4 `localSky<false>`
- 1 `localSky<true>`

For `segments` and `visibility`, the last template argument
turns on global groups. Both `localSky` variants use both
groups; the flag selects the sky-camera ceiling shortcut.
`Mailboxes` accounts for four sky and two transfer launches
with that argument set to `true`. `LocalGroups` adds four
transfer launches. Both depth tests use the same sunlight
kernel (66 launches in total).

The launch counts alone cannot confirm local groups.
With enough memory, check stderr for exactly four lines
saying `CUDA local transfer groups: enabled.` and five saying
`CUDA local sky groups: enabled.` in the same run. A mask
test can pass even if VRAD tests every triangle.

The following checks both LDR and HDR in a new directory. Add
`--final-sky` to check sky visibility too on a map with ambient sky light.

```bat
python src\utils\hammer_cuda\check_map.py --only vrad --transfers --bin game\bin\x64 --game PATH_TO_MOD PATH_TO_MAP.bsp NEW_OUTPUT_DIR
```

For leaf ambient lighting use `-cuda_leaf_check`. Each hit is checked
against CPU traversal for surface, fraction and, when present, luxel
coordinates. A missing result, CPU retry, unavailability or disagreement
fails the test. To run both LDR and HDR checks on a private copy:

```bat
python src\utils\hammer_cuda\check_map.py --only vrad --leaf --bin game\bin\x64 --game PATH_TO_MOD PATH_TO_MAP.bsp NEW_OUTPUT_DIR
```

The script also checks both saved ambient tables against this writer's
sequential layout. It checks the total, the sample ranges and empty-leaf
references. Matching CPU and GPU rays alone cannot detect a wrapped index.

Combine `--leaf` with `--final-sky` and/or `--transfers` only if the map
can run those stages. The checks do not validate material mounting.

For a map with visible static props and shadow rays, use
`-staticproplighting -cuda_props_check`. For each non-solid source vertex
VRAD compares the direct and (when enabled) indirect float RGB vectors
with the CPU path before packing. This is a color check, not a check of
each individual shadow intersection. Missing GPU work, incomplete
batches, BSP overflows and mismatches fail the check. Exact CPU
resolution of ambiguous BSP paths remains part of the algorithm.

```bat
python src\utils\hammer_cuda\check_map.py --only vrad --static-props --bin game\bin\x64 --game PATH_TO_MOD PATH_TO_MAP.bsp NEW_OUTPUT_DIR
```

This requests both Final passes. Use a map with VIS and bounces: the
script requires direct and indirect checks, nonzero vertex counts and
both baked-lighting flags in the saved BSP. To compare the everyday
preset as well, add all of `--final-sky --transfers --leaf --reuse`.
As with other checks, start small: both CPU and GPU work are performed.

To test the reuse paths, add `--reuse` to a sky and/or transfer check.
The script keeps a second copy of the same input, runs the requested
GPU stages without the check switches (via `-cuda_auto` when all three
are selected), requires HDR hits for the selected sky and
transfer caches, and compares both completed BSPs byte for byte.
For leaf lighting it checks completed ray counts, not cache hits: inspect
`Ambient reuse matched:` separately.
Choose a small, sealed map with a sky light and nonzero indirect transfers.
A sky or transfer cache miss is safe in normal use but does not pass this test.

```bat
python src\utils\hammer_cuda\check_map.py --only vrad --final-sky --transfers --leaf --reuse --bin game\bin\x64 --game PATH_TO_MOD PATH_TO_MAP.bsp NEW_OUTPUT_DIR
```

### Test a scout collision

From an x64 developer prompt in `src\utils\hammer_cuda`, with
`BIN` set to the absolute path of a private directory
containing the built `hammer_cuda.dll`, run:

```bat
cl /nologo /O2 /std:c++17 /EHsc /MD check_flow.cpp ^
  /Fo"%BIN%\check_flow.obj" /Fe"%BIN%\check_flow.exe"
"%BIN%\check_flow.exe"
```

Look for exit code 0 and the final line:
`PortalFlow fork: both orders matched.`
Two routes through one window compete for a scout ticket.
The test checks that the solver restarts within the same
batch and the first root sees both routes' exits but not the
third exit, in either order.
The test also spreads these exits across 8,194 directed portals
and prints this line for each order:

    Wide fork: all 8194 rows matched.

Add `--large` to also test the last band with 65,534 portals.
For this optional test, budget well over 1 GiB of host memory
and 2 GiB of free device memory. These are planning estimates,
not measured peaks.

### Test VVIS plane orientation

This test uses `check_flow_geometry.cu`, `geometry.cuh` and
`flow.h`. It needs no DLL or map. In an x64 developer prompt
with MSVC v143 (14.44) and CUDA 12.9, go to
`src\utils\hammer_cuda`. Set `BIN` to the absolute path
of an existing private output directory. Replace `sm_75`
with your device target if necessary.

```bat
nvcc -std=c++17 -arch=sm_75 --fmad=false -O3 ^
  check_flow_geometry.cu -o "%BIN%\geometry.exe"
"%BIN%\geometry.exe"
```

Expect exit code 0 and `PortalFlow orientations matched.`
The test checks `oriented` in `geometry.cuh` against a scan
in vertex order for polygons with 3 to 31 vertices. It
checks both the plane normal's z component and the plane
offset. Cases include the closing edge, distances at the
tolerance, conflicting signs and warps where only some
lanes have a valid edge to test.
On a mismatch it reports one example and the total count.
It does not test the complete visibility search.

### Test VVIS history and slot reuse

This standalone test compiles the solver source, not the DLL.
Use an x64 developer prompt in `src\utils\hammer_cuda` with
CUDA 12.9. Set `BIN` to the absolute path of an existing
private output directory (no DLL required). Replace
`sm_75` with your device target if necessary.

```bat
nvcc -std=c++17 -arch=sm_75 --fmad=false -O3 ^
  check_flow_history.cu -o "%BIN%\history.exe"
"%BIN%\history.exe"
```

Look for exit code 0 and
`PortalFlow history and slot reuse matched.`
The first test checks two independent masks, a stale hint
whose slot now has the same timestamp as the hint, and a
missing band. It also submits five identical paths together.
At least one must continue; only paths that continue may
publish a suggestion. The second test sends three chains
through ten slots and checks the visibility row and counters
after the free list wraps twice.

## How VVIS advances the search

A row lists possible destinations, one bit per directed portal.
The GPU scans rows of up to 8,192 bits directly. For longer rows
it tracks which 1,024-bit bands can still contain candidates.
Each child intersects its parent mask with another mask, so a
zero band cannot acquire new candidates. Storage for skipped
bands can contain unrelated old data. Even a single exit lookup
must check the band first. A coverage test must also reject a
representative missing any band required by the other path.
A set band alone never proves coverage or visibility.


VVIS works through a group of tiles before the host reads the queue
state back from the GPU. Each tile runs three kernels in order on the
same default stream: expand the frontier, clip the resulting jobs, then
update the queue offsets and check capacity. The third kernel also
adds the tile to the work counters. Do not overlap these phases.
Expansion reads paths, including retired ones. Clipping can
reuse storage from earlier tiles and updates the visible set.

The signed tile size (`Cursor::take`) is positive while work remains.
Zero ends a pass. A negative size records the tile that overflowed;
the host rejects the whole attempt. Neither case can restart work
within the group. In the current implementation (`steps` in `flow.cu`),
12 tiles are submitted at a time. This reduces synchronous readbacks
but increases kernel launches. Small tiles cannot use the whole fixed
grid, and any launches left after a stop still run as no-ops.

Scouts take a whole wave at a time. During the exhaustive
search the solver can recognize duplicate paths across tiles.
For one root the tile limit is the queue capacity divided by
32, rounded down. With multiple roots the solver
budgets a third of the free space per tile, but never less
than twice the single-root limit or more than eight times
that limit. This changes which paths meet, not the memory
limit or the overflow checks. The lookup uses both ordered
polygons, but a matching key is never enough to skip a path.

In `geometry.cuh`, each warp in `separate` tests up to 32
planes at once. Each lane pairs an edge of one polygon
with a vertex of the other to define a plane. A lane is
valid if it has a pair and the squared length of the
cross product exceeds 0.01.

To orient the plane, `oriented` scans the edge polygon in
vertex order, skipping both endpoints. For edge (0, 1),
the first test uses vertex 2. For the closing edge, it uses
vertex 1. The first vertex outside the plane tolerance
sets the orientation. If none qualifies, the lane rejects
the plane.

If all valid lanes settle the orientation on the first
test, the warp skips the loop over the remaining vertices.
Otherwise, all lanes participate until every valid lane
has an orientation or the scan ends. Later tests never
change an orientation. The check on the other polygon
skips the defining vertex. Clipping still applies the
surviving planes in their original order.

When proving multiple roots at once, a retry may leave later proofs
intact. Only already proved rows may be held. Restore those rows in
rank order before committing a contiguous prefix. An unproved row
contributes no bits to any later proof, even if a previous attempt
produced a candidate for it.

## Failure handling

When the queue holds at least 12 states per directed portal,
VVIS can scout before the full search. It groups the clipped
aperture's corners into grid cells to select a ticket. Short
rows use 128 tickets per source and entry with 64-unit cells.
Above 8,192 directed portals the solver uses 512 tickets with
24-unit cells. Only ticket selection uses the grid. Corners in
one cell count only once, so different openings tend to
get priority over near-duplicates. Clipping always uses
the original coordinates. A ticket is not a proof. Only a
successful clip can set a bit. If even one continuation lost
its ticket to a collision, restart an exhaustive search from
all its roots, retaining witnesses and bits but never partial
coverage entries. Otherwise the first pass was itself
exhaustive. The same ordered proof is required in both cases.

During the exhaustive restart (or if scouting is unavailable), even
multi-source batches process a frontier in tiles. Waiting states stay
on the stack with their original source and trail. On pressure the
solver discards the whole attempt and splits a batch; a single root
can retry without scouting before falling back to the CPU.

### Skipping a repeated path

Two routes can enter the same portal but leave different parts
of it visible. During the exhaustive search, one path can stand
in for another only if they share the source and entry portal,
both ordered polygons match bit for bit, and the representative
alone covers the other path's entire mask. Two partial masks do
not suffice. A hash only suggests where to look.

Each bucket holds two suggestions. A path checks both as needed
before offering itself as a representative. A path that defers
to another is never published. Concurrent misses may therefore
both do the work, but neither can skip it on the other's behalf.
Every proposed bit still needs the ordered proof below.

During a full traversal, expansion can use the outstanding targets
of the parent for all its exits. An exit with no possible continuation
is still tested when the exit itself is unseen. Dense masks fall back
to the full per-exit test.

### How long a suggestion is valid

The two logical stacks still determine which paths run next.
To retain useful examples, the exhaustive pass recycles their
physical slots in first-in, first-out order. There are twice as
many physical slots as the live-state limit. Even at the limit,
one full tile of children can use previously free slots without
overwriting its own inputs. The two arrays of 32-bit indices
cost at most 4 MiB together, included when sizing the queues.
Scouts use direct positions and never consult this history.

Each suggestion records the slot, a short tag and the tile
number (epoch) of publication. If that slot was written in
the same or a later epoch, reject the suggestion: clipping
writes children **after** expansion. The table is cleared
before each exhaustive pass and before the epoch can wrap.
The log reports the number of two-way buckets and their total
size, not a count of successful skips. No path history survives
the run. This is independent of the on-disk cache of final rows.

Device masks use a warp-aligned stride. Only the original words cross
the host boundary; padding starts at zero and cannot introduce bits.

A batch may use an upper bound for unresolved earlier rows. Every new visible bit
retains a path witness; the host validates the unresolved dependencies in
order. At the first unverified row the uncommitted suffix is replayed.
Capacity pressure splits batches; single roots use a stack of tiles. No
overflowed queue is accepted as a completed result. On failure the entire
GPU result is discarded before CPU PortalFlow runs. VRAD retries individual
sky tests on the CPU for out-of-range inputs or traversal depth. If a GPU
batch fails, waiting workers and later requests revert to the CPU; results
from the failed batch are never used. VRAD also recomputes a
failed gather on CPU and stays on CPU for subsequent bounces. In check
mode an unavailable GPU result is an error, not a successful verification.

For a repeatable smoke test, run the included Python script from the SDK root.
It creates a **new** output directory, copies the BSP and PRT there, checks
both compilers and keeps their logs. Choose a small, lit, sealed map with
portals and indirect transfers. Use `--only vvis` or `--only vrad` to
isolate a stage. VRAD alone uses the VIS already present in its input.
```bat
python src\utils\hammer_cuda\check_map.py --bin game\bin\x64 --game PATH_TO_MOD PATH_TO_MAP.bsp NEW_OUTPUT_DIR
```

## Private early VIS

**Do not put `-early_vis` in Hammer.**
This optional Windows x64 driver protocol lets VRAD prepare
the ray tree and patches while Full VVIS finishes.
Ordinary VRAD and the Part 1 runner do not use it.

Use matching tools on trusted local inputs.
For an uncached reference run do not use `vrad.redirect`, other writers,
caches, incremental lighting or diagnostic modes. For the newer driver,
see [vbuild](VBUILD.md) for the separate VVIS cache policy.
Set the same game search paths as in a serial run.
Keep loose assets out of the private job directories.

1. Follow the [early-PRT contract](PART1.md#private-early-prt-contract)
   through the B confirmation. Require a successful VBSP and
   two identical PRTs, each equal to the original snapshot.
   VVIS updates its own private copy of the fresh BSP.
   Keep the original, still without VIS, for VRAD.
   The two files must have the same map name in separate
   directories. Do not hard-link them.
2. Generate a new `tag = secrets.token_hex(8)` for this job.
   Start VRAD with that tag, a private binary stdin pipe and
   a file-backed log. MAP names the **VRAD** input.
   Use `vrad.exe -both -final -cuda_auto -early_vis TAG`
   followed by `-game MOD MAP`. The LDR pass sets the cluster
   count from the leaves. It waits for visibility before
   creating the first direct light. HDR reads the LDR output.
3. Require Full VVIS success, including the Part 1 log
   confirmation. Verify that the VRAD input still matches
   the original VBSP bytes. Call
   [early_vis_message](early_vis.py) with the tag,
   those original bytes and the completed VVIS bytes.
   Send the returned bytes once and close stdin.
4. Require successful exit, one `Early VIS: joined` line,
   two completed lighting passes, clean logs and verified
   output. Only the VRAD file is the final map.
   The driver must bound each child's lifetime, including
   lighting after the join.
   On any failure, close the pipe, stop and reap remaining
   children and discard the job. Retry serially from scratch.

The helper accepts a restricted uncompressed BSP v20 layout
with v1 leaves. It compares all lumps, allowing relocated
game entries, generated empty ambient samples, VIS, fog
flags and water distances. The DLL checks the job tag,
counts, checksums, PVS and PAS rows, fog values and EOF.
The DLL times out after 300 seconds at the barrier,
including any wait for the driver to close the pipe.
The tag and CRCs detect mix-ups and transfer errors.
Only the driver can ensure VVIS solved this particular map.

To test without a scheduler, open a Windows prompt in
`src\utils\hammer_cuda` with Python 3 on PATH.
Use paths to the new VRAD executable, the game directory,
a small fresh VBSP file and its Full VVIS result, in order:

```bat
python check_early_vis.py VRAD_EXE MOD RAW_BSP VIS_BSP
```

The [integration test](check_early_vis.py) uses temporary
copies. It checks that rejected runs leave the input bytes
unchanged and compares the two lighting results byte for
byte. It does not measure overlap.
