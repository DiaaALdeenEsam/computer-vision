"""Entry point:
    python -m ar_wordsearch --source 0 --words words.txt     # terminal / OpenCV window
    python -m ar_wordsearch --web --words words.txt          # web page (upload, camera, filters)
"""

import argparse

from .app import run


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="ar_wordsearch",
                                description="Real-Time AR Word Search Solver")
    p.add_argument("--source", default="0",
                   help="camera index (0,1..), video file, image, or image folder")
    p.add_argument("--words", default=None,
                   help="text file, one word per line")
    p.add_argument("--verbose", action="store_true",
                   help="print the full report every time the solution changes")
    p.add_argument("--width", type=int, default=1280, help="camera width")
    p.add_argument("--height", type=int, default=720, help="camera height")
    p.add_argument("--backend", default="auto", choices=["auto", "msmf", "dshow", "any"],
                   help="camera backend (auto: Media Foundation first on Windows, then DirectShow)")
    p.add_argument("--detect-width", type=int, default=640,
                   help="width of the downscaled copy used for grid detection")
    p.add_argument("--denoise", default="bilateral",
                   choices=["none", "gaussian", "median", "bilateral"])
    p.add_argument("--threshold", default="bgnorm", choices=["bgnorm", "adaptive", "otsu"])
    p.add_argument("--mirror", action="store_true",
                   help="the webcam delivers a mirrored image: flip it back (letters must not be mirrored)")
    p.add_argument("--no-smooth", action="store_true", help="T5: no pose smoothing (for comparison)")
    p.add_argument("--free-path", action="store_true",
                   help="B2: words may bend (each next letter = any of the 8 neighbours); "
                        "key n shows the next path; key ] = next image of a folder")
    p.add_argument("--record", default=None, help="save the displayed video (e.g. demo.mp4)")
    p.add_argument("--debug", action="store_true", help="start in debug mode (key d)")
    p.add_argument("--loop", action="store_true", help="loop video / image folder")
    p.add_argument("--snapshot-dir", default="snapshots")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--no-display", action="store_true",
                   help="run without a window (benchmarking)")
    p.add_argument("--max-frames", type=int, default=0,
                   help="stop after N frames (0 = no limit)")
    w = p.add_argument_group("web page (instead of the OpenCV window)")
    w.add_argument("--web", action="store_true",
                   help="start the web interface: upload / capture images and videos, filter views")
    w.add_argument("--host", default="127.0.0.1", help="web: address to listen on")
    w.add_argument("--port", type=int, default=8000, help="web: port")
    w.add_argument("--no-browser", action="store_true", help="web: do not open the browser")
    return p.parse_args(argv)


def main(argv=None):
    import sys
    args = parse_args(argv)
    if args.web:
        from .web import serve
        serve(args)
        return
    try:
        run(args)
    except (IOError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        if str(args.source).isdigit():
            print("  - is the camera used by another program? try --source 1, or a video file:\n"
                  "    python -m ar_wordsearch --source data/examples/example_2.jpg --words words.txt",
                  file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
