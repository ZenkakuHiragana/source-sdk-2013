# Part 1: build and verify Full VIS / Final lighting

Use the [ordinary Hammer settings](README.md#everyday-hammer-use) for
map editing. The SDK still clips portals, samples the same lighting
directions and solves radiosity in the same order within each receiver.
Part 1 schedules independent work together and avoids repeating
verified calculations. It does not replace the portal or lighting
algorithms. The map and timing driver for the local benchmark
(`gm_waters_d_astra_test`) are not included. That driver overlaps the
first two stages. Its time is **not** a prediction for serial Hammer.

## Build one matching set

Start in a clean, private SDK location with a writable `game\bin\x64`.
Do **not** aim post-build steps at your installed tools. Use an x64
developer prompt with MSVC v143 14.44 and CUDA Toolkit 12.9 on PATH.
The following commands target an RTX 2070 SUPER. Stop on any error.
Regenerate the projects to avoid stale `/fp:fast` settings. Rebuild
mathlib, tier1 and raytrace too: stale objects can affect the lighting.
Run in cmd.exe from the SDK root; keep ^ at the end of continued lines:

```bat
cd src
devtools\bin\vpc.exe /hl2mp /tf /define:SOURCESDK ^
  @vvis_dll @vrad_dll @vvis_launcher @vrad_launcher ^
  /mksln compilers.sln
if not exist compilers.sln if exist compilers (
  copy /b compilers compilers.sln
)
msbuild compilers.sln /m:3 /t:Rebuild ^
  /p:Configuration=Release /p:Platform=win64
cd ..
src\utils\hammer_cuda\build.bat game\bin\x64 sm_75
```

Some VPC builds omit the solution extension. Use the new output, not
an old solution. The solution's win64 platform selects x64 projects.
Build CPU code with `/fp:precise` and CUDA with `--fmad=false`.
Release testing rebuilt the objects from the SDK sources using the
Release x64 project inputs and a private cl/lib/link output directory,
not the MSBuild post-build steps. Match results, not linker timestamps.

Keep `vvis.exe`, `vvis_dll.dll`, `vrad.exe`, `vrad_dll.dll` and
`hammer_cuda.dll` together. Supply the matching x64 runtime DLLs
from Source SDK Base 2013 Multiplayer (tier0, vstdlib, filesystem_stdio,
datacache, materialsystem, shaderapiempty, shaderapidx9, stdshader
libraries and vphysics) and steam_api64.dll. Keep your game's VBSP.
Use the same mounted assets throughout. Run on private copies; the
tools write the BSP in place.

## Compare the same input

These switches match the local benchmark, without its driver. Replace
the game and map paths; the VRAD game directory must mount the map's
models and materials. Keep these settings identical on both sides of a
comparison: see [visibility radius](README.md#visibility-radius-at-wide-openings-optional)
and [displacement sampling](README.md#optional-displacement-supersampling).

```bat
vvis.exe -cuda_auto -radius_bounds -game "GAME" ^
  "MAP.bsp"
vrad.exe -both -final -gmod_lights -cuda_auto ^
  -disp_extra -game "MOUNTED_GAME" "MAP.bsp"
```

1. Rebuild from a matching unlit BSP and PRT. On small fixtures, check
   ordered portal rows against CPU with `-cuda_check`. On larger ones,
   compare every directed row to the frozen reference. Compare the
   resulting BSP as well; equal row counts are not sufficient.
2. With a fixed post-VIS BSP, require byte-identical output to the
   trusted build with identical options. Include both exposure modes,
   a two-thread run, a run without transfer sharing, and the
   [CPU cross-checks](README.md#verification). Never accept missing
   assets or a fallback as a GPU timing. Test vertex lighting separately
   if the map needs it; the local benchmark does not enable it.
3. For a fresh VMF compile, do not reuse a previous map result or
   VIS cache. Verify geometry, VIS, lighting, ambient samples and the
   rest of the BSP. Reject any unexplained difference. The local
   benchmark driver excludes only identified displacement padding, unused
   displacement slots and static-prop alignment bytes. If you cannot
   establish that a difference is unused, fail the comparison.
4. Measure elapsed time from starting VBSP through VRAD, basic log
   checks and the final BSP fingerprint. Exclude rebuilding the tools
   and the independent checks above. Count a time only after validation.
   Never add overlapping stages or combine times from separate runs.

## Private early-PRT contract

**Do not use `-early_prt` in Hammer.** The local benchmark driver overlaps
VBSP and VVIS; VRAD starts only after both succeed. The B byte is a
trust boundary, not proof that the BSP and PRT match. A driver must:

1. Start VBSP in a fresh geometry directory. Wait for its PRT writer
   to close. Validate the PRT1 header, counts and complete records.
   Place those exact bytes under the same map name in a separate
   empty VVIS directory. Start local `-early_prt -cuda_auto` Full VIS
   with a private stdin pipe. Do not supply a radius override or cache.
2. Require VBSP success and clean logs. Recheck **both** PRTs against
   the original bytes. Install the completed new BSP without VIS into
   the VVIS directory. Only then send one ASCII B and close the pipe.
   Close without sending on failure. Discard failed jobs entirely.
3. Require successful VVIS exit and `Early PRT: confirmed`. A missing
   pipe, EOF, invalid byte, 300-second timeout at the barrier, existing
   VIS or positive fog visibility radius rejects the operation. It also
   fails if auto-selection chooses the CPU or the GPU solve fails.
   Use ordinary serial VVIS on a fresh input.

## HDR and displacement scratch space

Ordinary local displacement samples use four temporary corners for
area, then UV offsets for supersampling. Checking and patch dumping
keep the original polygons. Only HDR brush faces reuse freed polygons
of matching capacity within one face; live samples keep their polygons.
The full LDR pass did not show consistent benefit from that pool.

For the CPU winding test use an x64 MSVC developer prompt in
`src\utils\hammer_cuda` after rebuilding the libraries. Set `BIN` to
an absolute private SDK x64 runtime directory. The test supplies its
own worker lock, checks the shared pool, and keeps samples alive beyond
the reuse scope on eight threads.

```bat
cl /nologo /std:c++17 /O2 /Gy /EHsc /MT /DWIN32 ^
  /DWIN64 /DPLATFORM_64BITS /DCOMPILER_MSVC ^
  /DCOMPILER_MSVC64 /DNDEBUG /DVRAD ^
  /DPROTECTED_THINGS_DISABLE /D_CRT_SECURE_NO_WARNINGS ^
  /I..\common /I..\..\common /I..\..\public ^
  /I..\..\public\tier0 /I..\..\public\tier1 ^
  check_windings.cpp ..\common\polylib.cpp /Fo"%BIN%\\" ^
  /Fe:"%BIN%\windings.exe" /link ^
  /libpath:..\..\lib\public\x64 mathlib.lib tier1.lib ^
  tier0.lib vstdlib.lib user32.lib advapi32.lib /OPT:REF ^
  && "%BIN%\windings.exe"
```
