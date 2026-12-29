# vbuild: one local Full VIS + Final LDR/HDR build (Windows x64)

Use the matching development VVIS/VRAD/CUDA kit, not the frozen
[Part 1 kit](PART1.md).
You also need GMod's stock x64 VBSP and a game directory with gameinfo.txt.
From the SDK root in an x64 Native Tools prompt:

    src\utils\hammer_cuda\build_vbuild.bat game\bin\x64

The driver itself needs neither Python nor CUDA headers. It does not build
or install the child tools. For a first check use a disposable copy of a VMF.
A successful run replaces the BSP beside it. By default vbuild can also
write a visibility cache beside the VMF. Add `-nocache` to avoid that file.
Upgrade vbuild and vvis_dll.dll together for the new default. All build
modes require vvis_dll.dll, vrad_dll.dll and hammer_cuda.dll, even with
`-nocache` or when the map is small enough to select the CPU.

## Hammer

Duplicate a Run Map / Expert preset. Disable VBSP, VVIS and VRAD in the
duplicate and add **one** command before Copy File / game launch:

    Command:    C:\your-sdk\game\bin\x64\vbuild.exe
    Parameters: -game "$gamedir" "$path\$file"

Replace the command path. Keep "Don't wait" off. Initially disable copying
and launching too. Check for "Built:" and a successful exit; do not continue
after errors or a stale BSP may be copied. Use the original preset to revert.
If lighting needs a different mount profile, add -radgame "path to profile".
Do not pass early flags or launch individual compilers in parallel yourself.

## CLI

    vbuild.exe -game D:\GMod\garrysmod -dryrun -json D:\a.vmf

Replace the example paths. Quote paths that contain spaces.
Remove -dryrun to build. The plan uses a placeholder job path.
Use -help for paths and overrides. Full VIS (-radius_bounds) and Final
-both -gmod_lights -disp_extra with -cuda_auto are fixed. No static prop
lighting switch or arbitrary pass-through. Use -serial to disable overlap.
Verbose logs print at stage completion, not line by line during a stage.

With -json, consume stdout as one UTF-8 object, separately from stderr.
Exit codes: 0 success, 1 build or input failure, 2 argument error.
Check exit and dryrun before using output. Stages include argv, wall seconds
(overlapping, observed by the parent), exit (-1 if not collected) and
heuristic warning lines. A nonempty fallback reports why overlap was
discarded; earlier failed stages stay in the array. Total time includes
staging and publication, not a reference-map comparison.

## Choosing how VVIS starts

With no extra flags, one normal VBSP produces the portal list (PRT).
As soon as the PRT is ready, VVIS can start the full visibility calculation
or reuse earlier PortalFlow rows. VRAD still recomputes lighting.

For `yard.vmf`, vbuild selects `yard.vviscache` in the same directory.
A GPU solve can save up to 128 MiB of rows plus a small header. A hit
does not rewrite the file. Delete it when idle to start over. Do not commit
or distribute it; cloud sync may copy it and a different Windows account
may replace it after a miss. Reserve that name for vbuild. Use trusted
local inputs, short drive paths and one writer. The protection on the
header uses Windows DPAPI for the current user. The rows are not encrypted.
The tool checks the complete solver input, both DLLs and saved rows.
An incompatible or damaged entry is not a substitute for a fresh solve.

Before a hit or new rows can pass the early-PRT barrier, the driver
checks the final PRT and VVIS checks the fresh BSP (no prior VIS or
positive visibility radius). Even a hit may spend seconds waiting for
VBSP. VVIS rebuilds PVS, PAS, fog and water data for the new map.
A cache write can survive a later lighting or publication failure.
VVIS opens the adjacent file exclusively for writing. Untagged,
hard-linked and reparse-point files are not overwritten. A failed write
can discard a previous entry but does not invalidate the current solve.
A forced exit during row writes normally removes the partial sidecar.
If VVIS reports `could not publish rows`, check for a locked or
unrecognized file. An interruption immediately after creation, before
deletion is armed, can leave an empty file. VVIS will not overwrite it.
Only remove files you recognize, with no build running. If sync software
blocks updates, use the private directory mode instead.
CPU selection, unsupported paths or a large table can leave the cache
unused. Keep `*.vviscache` out of version
control in the map project too.

In the plan, `-viscachefile` is a private vbuild-to-VVIS parameter.
Do not pass it yourself. Direct vvis.exe still defaults to no cache.

To change this behavior:

- **Fresh solve, no cache reads or writes:** use `-nocache`. VVIS can still
  start when the normal PRT is ready, unless you select `-serial`.
  Do not combine `-nocache` with `-viscache`.
- **Long wait for portals:** add `-probeprt`. A second disposable VBSP
  runs with `-dxlevel 60` in a private directory. It can start VVIS
  earlier if cubemap preparation is expensive. This disables caching.
  It costs extra CPU and I/O, so compare against the default on the
  same map. Its BSP is never used. If the helper loses or fails to supply
  a usable PRT, the normal PRT is used. The driver compares its PRT
  byte for byte with the final normal PRT before releasing VVIS.
  A difference discards the speculative VVIS and starts a new one
  in another directory. This can waste an entire VVIS solve. Normal
  VBSP must succeed. Not for `-serial`.
- **Repeated builds with the same visibility inputs:** add
  `-viscache "D:\private\map1"`. Create this trusted local directory
  first. This replaces the adjacent cache; do not use it with `-probeprt`.
  Reserve a directory per map. VVIS waits for the finished BSP, so
  a miss may take longer. VRAD still starts alongside VVIS unless
  you also specify `-serial`. VVIS checks
  its solver inputs and binaries and the saved rows before reuse.
  On a hit it skips only PortalFlow, not the rest of VIS or lighting.
  It can replace the single file `vvis-flow-v1.bin` (up to 128 MiB
  of rows plus a header), even if a later stage fails. Never share
  the folder with untrusted writers: checksums detect accidental
  damage, not deliberate changes. Do not replace binaries during
  a build. Both cache modes invalidate old results on a DLL change.

### Reading the JSON result

`probe` describes the overlap attempt: `off`, `planned`, `skipped`,
`pending` (awaiting confirmation), `matched` or `rejected`. A rejected
probe does not mean the build failed. A stopped helper or abandoned
VVIS has stage exit -1. Check the overall exit and fallback too.

When a cache is planned (including the default), check `viscache` on the completed VVIS stage:
`hit`, `miss` or `unused` (no confirmed lookup, including a CPU run or
unavailable cache). A dry run reports `planned`. Check the warnings:
a miss does not guarantee a successful write. If VVIS reports
`could not publish rows`, the current result is still usable but
the cache was not updated. Look in VVIS warnings or on stderr.
VVIS stage seconds include save time and any wait for the final BSP.
The internal CUDA PortalFlow time does not. An `unavailable` warning
can also mean VVIS failed to read one or both of the DLLs it checks
(vvis_dll.dll and hammer_cuda.dll).

## Optional fixed reflections for GMod VBSP

Use `-fixedenv` **only with a vetted tool-only -game profile**. Remove it
to use VBSP's ordinary material lookup. It does not select a cache mode.
Some materials use a fixed reflection texture. VBSP can repeatedly
open the same VMT to determine that it has no local cubemap to patch.
For approved files, vbuild gives VBSP a private lowercase `patch` VMT
that includes the original bytes under a temporary alias. The material
system resolves the same definition; the raw cubemap scan no longer sees
the fixed key when examining brush surfaces. VVIS and
VRAD use their normal profiles.

The profile author must ensure that these are the winning loose files
in the real mount order. Only allow plain, flat LightmappedGeneric VMTs
with a literal fixed reflection. No env_cubemap, dependencies, patches,
conditional blocks or explicit cubemap assignments. Reserve the
`materials/__vbuild_fixed` namespace. Verify the resulting PRT, geometry,
embedded files and lit BSP against normal VBSP. Compare actual data:
padding and unused fields can differ in displacement and static prop
records even when all meaningful bytes match.
Do not use this option with an installation directory, overlapping mounts
or untrusted inputs.

The profile contains just these three files and `vbuild-env.txt`:

- `gameinfo.txt` with the profile itself first and other mounts absolute
- `cfg/mount.cfg` with absolute paths
- `bin/win64/game_shader_generic_garrysmod.dll`

Use ASCII lines in vbuild-env.txt. The first four are the lowercase
SHA-256 digest, one space, then the literal name: `vbsp.exe` for the
selected executable, then the three paths above in order (forward
slashes). Next is the absolute materials folder, without quotes (ASCII
drive path, at most 220 characters). Add one line per approved material:
lowercase SHA-256, one space and
`folder/name` without extension (lowercase ASCII letters, digits,
underscore and hyphen, up to 80 characters including the slash; no
Windows device names). List 1 to 4,096 entries. All pinned files and
the manifest must fit within 16 MiB each.
A pin change fails the request; remove the flag until revalidated.
Changed or missing materials are skipped individually. The JSON field
`fixedenv` is the number selected (-1 if not prepared), **not** the number
of surfaces. The field `fixedenvListed` gives the total listed.
Before BSP publication, vbuild checks the pinned files and selected
source VMTs again. It does not monitor other mounts or detect edits
that have already been reverted. Keep all inputs stable.

## Scope and failure behavior

Use trusted self-contained maps and tool paths. Use simple short map names
without embedded dots. Paths must fit legacy ANSI tools. Instance references
are not supported; even a textual func_instance match rejects a VMF.
The driver stages the VMF, a matching .rad if present and, only for
-fixedenv, the private VBSP profile. No pointfile or PRT export.
Use ordinary tools for leak diagnostics. Missing assets can still be warnings;
inspect the log and check your mounts.

The job uses PI_SCRATCHPAD if set, otherwise system temp. The driver confirms
the PRT against the finished geometry, then validates VIS changes before
releasing VRAD. Incompatible overlap (including CPU selection by VVIS)
can retry from scratch in serial mode. Geometry errors fail the build.
Each child has a one-hour limit. A per-output lock excludes another vbuild,
not other editors or compilers. A forced kill can leave temporary files.
The driver checks completion logs and required lumps, not artistic correctness.

## Tests

Run these checks manually with Python 3.10 or later. Use a short local
temp path on a volume supporting hard links. From
`src\utils\hammer_cuda`, use absolute paths and a small deterministic map:

    python check_vbuild.py VBUILD_EXE GAME_DIR MAP_VMF

You can append `--radgame PROFILE_DIR` for a different VRAD mount.

The test works on a private copy. It compares automatic, serial,
probe and cache builds byte for byte. Small CPU maps exercise the
uncached path even with a cache directory. To check hits and corruption
recovery with an explicit cache directory, use `check_map.py --viscache`
with a fixture large enough to select CUDA.
Large maps can contain nondeterministic padding; do not use them for this test.

To test speculative PRT rejection without game content, run
`python check_probe.py PATH_TO_EXE` from this directory in the same
x64 MSVC prompt. The test compiles its own fake children. They force
matching portals, different portals and a failed normal VBSP.
A separate case checks that a cache write warning is reported
but the preceding miss is not a warning.

In the same prompt, run `python check_fixedenv.py` for a synthetic
profile test without any map. For sidecar, corruption and early rejection
tests use a small, radius-free map that selects CUDA automatically:

    python check_sidecar.py BIN GAME FRESH_BSP PRT EXPECTED_VIS_BSP

Use absolute paths. Supply the PRT from that fresh VBSP build and the
BSP obtained after running ordinary Full VVIS with -cuda_auto and
-radius_bounds on a copy. The test runs several solves in temp folders.
