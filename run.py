#!/usr/bin/env python3
"""Cortech Vision launcher:  python run.py   (options: --no-live, --selftest)"""
import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")      # no console spam when probing cameras
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")

if "--selftest" in sys.argv:
    from cortechvision.selftest import main
    sys.exit(main())

from cortechvision.app import main
sys.exit(main())
