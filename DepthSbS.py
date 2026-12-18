"""DepthSbS entry point (also the packaged DepthSbS.exe).

  DepthSbS.exe / python DepthSbS.py         the DepthSbS window (settings, lessons, start/stop 3D)
  DepthSbS.exe --run / python run.py        the 3D view alone
"""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()          # the 3D view's worker processes start through here
    if "--run" in sys.argv:
        sys.argv.remove("--run")
        from depthsbs import main
        sys.exit(main.main())
    from depthsbs import launcher
    sys.exit(launcher.main())
