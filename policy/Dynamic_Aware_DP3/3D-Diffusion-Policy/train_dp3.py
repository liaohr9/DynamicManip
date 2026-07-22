#!/usr/bin/env python3
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("dp3_train.py")), run_name="__main__")
