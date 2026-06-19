#!/usr/bin/env python3
"""Wrapper historique vers :mod:`emotyc_eval.sanity_check`."""

import os
import sys
from pathlib import Path


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    os.execv(sys.executable, [sys.executable, "-m", "emotyc_eval.sanity_check", *sys.argv[1:]])
