# vbuild: one local Full VIS + Final LDR/HDR build (Windows x64)

Use the matching development VVIS/VRAD/CUDA kit, not the frozen Part 1 kit.
You also need GMod's stock x64 VBSP and a game directory with gameinfo.txt.
From the SDK root in an x64 Native Tools prompt:

    src\utils\hammer_cuda\build_vbuild.bat game\bin\x64

The driver itself needs neither Python nor CUDA headers. It does not build
or install the child tools. For a first check use a disposable copy of a VMF.
A successful run replaces the BSP beside it.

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

With no extra flags, VVIS starts on the portal list (PRT) from normal
VBSP. It needs neither a second VBSP nor a cache. Rebuilding the matching
CUDA DLL enables [sparse scans for wide maps](README.md#how-vvis-advances-the-search)
in all three modes. Use at most one of these optional flags:

- **Long wait for portals:** add `-probeprt`. A second disposable VBSP
  runs with `-dxlevel 60` in a private directory. It can start VVIS
  earlier if cubemap preparation is expensive. It costs extra CPU and
  I/O, so try it against the default on the same map. Its BSP is never
  used. If the helper loses or fails to provide a usable PRT, the
  normal PRT is used. If the helper wins, the driver compares its PRT
  byte for byte with the final normal PRT before releasing VVIS.
  A difference discards the speculative VVIS and starts a new one
  in another directory. This can waste an entire VVIS solve. Normal
  VBSP must succeed. Not for `-serial`.
- **Repeated builds with the same visibility inputs:** add
  `-viscache "D:\private\map1"`. Create this trusted local directory
  first. Use a different directory per map. VVIS now waits for the
  finished BSP, so a miss can cost more than the default. VRAD still
  starts alongside VVIS unless you also specify `-serial`. VVIS checks
  its solver inputs and binaries and the saved rows before reuse.
  On a hit it skips only PortalFlow, not the rest of VIS or lighting.
  It can replace the single file `vvis-flow-v1.bin` (up to 128 MiB
  of rows plus a header), even if a later stage fails. Never share
  the folder with untrusted writers: checksums detect accidental
  damage, not deliberate changes. Do not replace binaries during
  a build. Remove the flag for a cold run.

### Reading the JSON result

`probe` describes the overlap attempt: `off`, `planned`, `skipped`,
`pending` (awaiting confirmation), `matched` or `rejected`. A rejected
probe does not mean the build failed. A stopped helper or abandoned
VVIS has stage exit -1. Check the overall exit and fallback too.

With a requested cache, check `viscache` on the completed VVIS stage:
`hit`, `miss` or `unused` (no confirmed lookup, including a CPU run or
unavailable cache). A dry run reports `planned`. Check the warnings:
a miss does not guarantee a successful write. If VVIS reports
`could not publish rows`, the current result is still usable but
the cache was not updated. Look in VVIS warnings or on stderr.

## Scope and failure behavior

Use trusted self-contained maps and tool paths. Use simple short map names
without embedded dots. Paths must fit legacy ANSI tools. Instance references
are not supported; even a textual func_instance match rejects a VMF.
Only the VMF and optional matching .rad travel into the private job.
Only the BSP is published beside the map. No pointfile or PRT export.
Use ordinary tools for leak diagnostics. Missing assets can still be warnings;
inspect the log and check your mounts.

The job uses PI_SCRATCHPAD if set, otherwise system temp. The driver confirms
the PRT against the finished geometry, then validates VIS changes before
releasing VRAD. Incompatible overlap (including CPU selection by VVIS)
can retry from scratch in serial mode. Geometry errors fail the build.
Each child has a one-hour limit. A per-output lock excludes another vbuild,
not other editors or compilers. A forced kill can leave temporary files.
The driver checks completion logs and required lumps, not artistic correctness.

From `src\utils\hammer_cuda`, use absolute paths and a small
deterministic map:

    python check_vbuild.py VBUILD_EXE GAME_DIR MAP_VMF

You can append `--radgame PROFILE_DIR` for a different VRAD mount.

The test works on a private copy. It compares automatic, serial,
probe and cache builds byte for byte. Small CPU maps exercise the
uncached path even with a cache directory. For hit and corruption
checks using an auto-CUDA fixture, see `check_map.py --viscache`.
Large maps can contain nondeterministic padding; do not use them for this test.

To test speculative PRT rejection without game content, run
`python check_probe.py PATH_TO_EXE` from this directory in the same
x64 MSVC prompt. The test compiles its own fake children. They force
matching portals, different portals and a failed normal VBSP.
A separate case checks that a cache write warning is reported
but the preceding miss is not a warning.
