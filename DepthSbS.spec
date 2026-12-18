# PyInstaller build of the portable one-folder release: DepthSbS.exe and AudioSbS.exe share one folder (see build.bat)
from PyInstaller.utils.hooks import collect_all

datas, binaries, hidden = [], [], []
for pkg in ("glfw", "dxcam", "uiautomation", "comtypes", "moderngl", "glcontext", "sounddevice",
            "_sounddevice_data", "pycaw"):
    try:
        d, b, h = collect_all(pkg)          # their own DLLs (glfw3.dll, portaudio ...) and every submodule
    except Exception:
        continue
    datas += d
    binaries += b
    hidden += h
EXCLUDES = ["sympy", "mpmath", "matplotlib", "PIL", "IPython", "pytest"]

a = Analysis(["DepthSbS.py"], pathex=["."], datas=datas, binaries=binaries,
             hiddenimports=hidden + ["depthsbs.main", "depthsbs.launcher", "depthsbs.learn", "depthsbs.workers"],
             excludes=EXCLUDES)
g = Analysis(["AudioSbS.py"], pathex=["."], datas=datas, binaries=binaries,
             hiddenimports=hidden + ["audiosbs.window", "audiosbs.live", "audiosbs.calib"],
             excludes=EXCLUDES + ["onnxruntime", "glfw", "moderngl", "dxcam", "uiautomation"])
exe_a = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="DepthSbS", console=False, upx=False,
            icon="docs/icons/DepthSbS.ico")
exe_g = EXE(PYZ(g.pure), g.scripts, [], exclude_binaries=True, name="AudioSbS", console=False, upx=False,
            icon="docs/icons/AudioSbS.ico")
coll = COLLECT(exe_a, exe_g, a.binaries, a.datas, g.binaries, g.datas, name="DepthSbS", upx=False)
