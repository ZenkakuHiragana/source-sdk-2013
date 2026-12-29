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

    vbuild.exe -game "D:\games\GarrysMod\garrysmod" -dryrun -json "D:\maps\test.vmf"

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

## Scope and failure behavior

Use trusted self-contained maps and tool paths. Use simple short map names
without embedded dots. Paths must fit legacy ANSI tools. Instance references
are not supported; even a textual func_instance match rejects a VMF.
Only the VMF and optional matching .rad travel into the private job.
Only the BSP is published. No incremental builds, pointfile or PRT export.
Use ordinary tools for leak diagnostics. Missing assets can still be warnings;
inspect the log and check your mounts.

The job uses PI_SCRATCHPAD if set, otherwise system temp. The driver confirms
the PRT against the finished geometry, then validates VIS changes before
releasing VRAD. Incompatible overlap (including CPU selection by VVIS)
can retry from scratch in serial mode. Geometry errors fail the build.
Each child has a one-hour limit. A per-output lock excludes another vbuild,
not other editors or compilers. A forced kill can leave temporary files.
The driver checks completion logs and required lumps, not artistic correctness.

For a repeatable test, supply a small deterministic map to:

    python check_vbuild.py PATH_TO_EXE GAME_DIR PATH_TO_VMF [--radgame PROFILE_DIR]

The test works on a private copy and compares the two builds byte for byte.
Large maps can contain nondeterministic padding; do not use them for this test.
