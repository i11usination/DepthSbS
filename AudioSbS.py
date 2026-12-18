"""AudioSbS entry point (also the packaged AudioSbS.exe): the AudioSbS window.
  AudioSbS.exe --check   silent self-check (no window, no sound): writes audiosbs_data\\check.txt"""
import multiprocessing
import sys


def check():
    import os
    from audiosbs import audio_io, calib, live, paths  # noqa: F401  (every part loads)
    outs = audio_io.outputs()
    with open(os.path.join(paths.STATE, "check.txt"), "w", encoding="utf-8") as f:
        f.write("ok outputs=%d cable=%s pycaw=%s\n" % (
            len(outs), audio_io.find_cable_input() is not None, bool(__import__("pycaw.pycaw"))))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--check" in sys.argv:
        sys.exit(check())
    from audiosbs import window
    sys.exit(window.main())
