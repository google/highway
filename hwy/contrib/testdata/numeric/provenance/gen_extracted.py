#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: BSD-3-Clause
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Extracts real-data files from public-domain data in open-source repos.

Python 3 standard library only and deterministic. This script only converts or
slices the inputs; see README.md for their licenses.

Usage: gen_extracted.py --seattle=PATH --sf=PATH --talking=PATH [--out=DIR]
  Each flag names an input file; INPUTS below lists where it is located in a
  checkout of its upstream repository. --out defaults to the parent of the
  directory containing this script.
"""

import calendar
import csv
import os
import struct
import sys
import wave

# Flag -> (upstream repository, path within it).
INPUTS = {
    "seattle": (
        "https://github.com/jakevdp/vega_datasets (v0.9)",
        "vega_datasets/_data/seattle-temps.csv",
    ),
    "sf": (
        "https://github.com/jakevdp/vega_datasets (v0.9)",
        "vega_datasets/_data/sf-temps.csv",
    ),
    "talking": (
        "https://github.com/waywardgeek/sonic",
        "samples/talking.wav",
    ),
}


def read(paths, key):
  with open(paths[key], "rb") as f:
    return f.read()


def temps(paths):
  """Hourly temperatures (deg F) in Seattle and San Francisco in 2010.

  8759 records of (u64 seconds since 1970-01-01, f64 Seattle, f64 San
  Francisco). The input times are local (one hour is missing at the DST
  switch); they are converted as if they were UTC.
  """

  def load(key, fmt):
    res = {}
    text = read(paths, key).decode("utf-8").splitlines()
    for r in csv.DictReader(text):
      d = r["date"]
      t = calendar.timegm((
          int(d[0:4]),
          int(d[5:7]),
          int(d[8:10]),
          int(d[11:13]),
          int(d[14:16]),
          0,
      ))
      assert d[16:] == fmt
      res[t] = float(r["temp"])
    return res

  sea = load("seattle", "")
  sf = load("sf", ":00")
  assert sorted(sea) == sorted(sf) and len(sea) == 8759
  rec = b"".join(struct.pack("<Qdd", t, sea[t], sf[t]) for t in sorted(sea))
  return {"noaa_temps_2010_hourly.rec": rec}


def speech(paths):
  """Returns the first 512 KiB of samples of talking.wav (mono 44.1 kHz i16)."""
  with wave.open(paths["talking"], "rb") as w:
    fmt = (w.getnchannels(), w.getframerate(), w.getsampwidth())
    assert fmt == (1, 44100, 2), fmt
    pcm = w.readframes(w.getnframes())
  return {"sonic_talking_44k_mono.i16": pcm[: 512 * 1024]}


def main():
  paths = {}
  here = os.path.dirname(os.path.abspath(__file__))
  out_dir = os.path.dirname(here)
  for arg in sys.argv[1:]:
    name, _, value = arg.lstrip("-").partition("=")
    if name == "out":
      out_dir = value
    elif name in INPUTS and value:
      paths[name] = value
    else:
      sys.exit(__doc__)
  if sorted(paths) != sorted(INPUTS):
    sys.exit(__doc__)
  files = {}
  for fn in (temps, speech):
    files.update(fn(paths))
  os.makedirs(out_dir, exist_ok=True)
  for name in sorted(files):
    with open(os.path.join(out_dir, name), "wb") as f:
      f.write(files[name])
    print("%-36s %8d" % (name, len(files[name])))


if __name__ == "__main__":
  main()
