"""Compile a tiny fixedenv operator in an x64 Native Tools prompt. No game needed."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile

HARNESS = r'''
#include "vbuild_env.h"
#include <iostream>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::string mode(argv[1]);
    vbuild_env::Overlay view;
    try {
        int count = view.prepare(std::filesystem::absolute("profile"), "vbsp.exe",
                                 std::filesystem::absolute("job"), mode == "dry");
        std::cout << count << "/" << view.entries() << std::endl;
        if (mode == "edit") std::ofstream("materials/example/a.vmt") << "changed";
        view.check();
    } catch (const std::exception &e) {
        std::cerr << e.what();
        return 1;
    }
}
'''


def main():
    include = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="fixed env ", dir=os.getenv("PI_SCRATCHPAD")) as wd:
        base = Path(wd).resolve()
        (base / "test.cpp").write_text(HARNESS, encoding="ascii")
        subprocess.run(["cl", "/nologo", "/W4", "/WX", "/EHsc", "/std:c++17",
                        "/I" + str(include), "test.cpp"], cwd=wd, timeout=60, check=True)
        values = []
        profile = base / "profile"
        for name in ("vbsp.exe", "gameinfo.txt", "cfg/mount.cfg", "bin/win64/game_shader_generic_garrysmod.dll"):
            p = (base if name == "vbsp.exe" else profile) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(name.encode())
            values.append(sha256(p.read_bytes()).hexdigest() + " " + name)
        raw = b'"LightmappedGeneric"\n{ "$envmap" "example/static" }\n'
        material = base / "materials/example/a.vmt"
        material.parent.mkdir(parents=True)
        values.append(str(base / "materials"))
        values.append(sha256(raw).hexdigest() + " example/a")
        manifest = profile / "vbuild-env.txt"
        data = "\n".join(values) + "\n"
        manifest.write_text(data, encoding="ascii")
        job = base / "job"

        def run(mode, expected=1, error=None, listed=1):
            r = subprocess.run([base / "test.exe", mode], cwd=wd, capture_output=True, text=True, timeout=10)
            if error is None:
                ok = r.returncode == 0 and r.stdout.strip() == f"{expected}/{listed}"
            else:
                ok = r.returncode == 1 and error in r.stderr
            if not ok:
                raise RuntimeError(mode, expected, error, r.returncode, r.stdout, r.stderr)

        run("dry", 0)
        material.write_bytes(raw + b"// edited")
        run("dry", 0)
        material.write_bytes(raw)
        run("dry")
        header = "\n".join(values[:-1]) + "\n"
        manifest.write_text(header, encoding="ascii")
        run("dry", error="expected profile pins")
        lines = [values[-1]] + [f"{sha256(raw).hexdigest()} extra/m{i}" for i in range(4096)]
        manifest.write_text(header + "\n".join(lines[:-1]), encoding="ascii")
        run("dry", listed=4096)
        manifest.write_text(header + "\n".join(lines), encoding="ascii")
        run("dry", error="expected profile pins")
        for bad in ("../a", "__vbuild_fixed/a", "folder/nul", "folder/x/y", "x./a",
                    "aux/a", "con/a", "folder/prn", "com1/test", "folder/lpt9", "a/" + "x" * 79):
            manifest.write_text(data.replace("example/a", bad), encoding="ascii")
            run("dry", error="bad or duplicate")
        manifest.write_text(data + values[-1], encoding="ascii")
        run("dry", error="bad or duplicate")
        manifest.write_text(data, encoding="ascii")
        mount = profile / "cfg/mount.cfg"
        saved = mount.read_bytes()
        mount.write_bytes(b"other")
        run("dry", error="mount.cfg changed")
        mount.write_bytes(saved)
        if job.exists():
            raise RuntimeError("dry run created output")
        run("edit", error="input changed")
        alias = "materials/__vbuild_fixed/example/a.vmt"
        view = (job / "materials/example/a.vmt").read_bytes()
        if not (view.startswith(b'"patch"') and alias.encode() in view and (job / alias).read_bytes() == raw):
            raise RuntimeError("invalid patch or snapshot")
        print("PASS fixedenv: dry, counts, limits, devices, allowlist, missing, changed, mount, snapshot and edit")


if __name__ == "__main__":
    main()
