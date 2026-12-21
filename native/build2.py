from pathlib import Path
import os, subprocess as sp

base = Path(__file__).resolve().parents[1]
tool = base / "tools/dist/usr"
lib = tool / "lib/x86_64-linux-gnu"
(base / "utils").mkdir(exist_ok=True)
os.chdir(base / "utils")
sp.run(
    [
        str(tool / "bin/rustc"),
        "--sysroot",
        str(tool),
        "--edition",
        "2021",
        "--crate-type",
        "cdylib",
        "-C",
        "opt-level=3",
        "-C",
        "target-cpu=native",
        "-C",
        "strip=symbols",
        "-C",
        "link-arg=-Wl,-rpath,$ORIGIN",
        "-C",
        "link-arg=-L.",
        "-C",
        "link-arg=-l:libturbojpeg.so.0",
        str(base / "native/pixel2.rs"),
        "-o",
        "pixel2.so",
    ],
    env=dict(os.environ, LD_LIBRARY_PATH=str(lib)),
    check=True,
)
