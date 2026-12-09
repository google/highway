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
"""Generates the synthetic files of this directory (see README.md).

Python 3 standard library only and deterministic. Each output file has its own
`random.Random` seed, so files can be regenerated independently, with one
exception: the four files of user_synth() (synth_ts_ns.u64, synth_offsets.u32,
synth_sensor.f32, synth_walk.i16) share one random.Random(1) and are generated
in this order. Only the two mixed files read an input, the public domain text
`testdata/silesia_dickens.txt`.

Usage: gen_synthetic.py [OUT_DIR] [DICKENS_PATH]
  OUT_DIR defaults to the parent of the directory containing this script (the
  `numeric` data directory), DICKENS_PATH to `silesia_dickens.txt` in the
  parent of OUT_DIR.
"""

import math
import os
import random
import struct
import sys

KiB = 1024


def clip16(v):
  return max(-32768, min(32767, int(round(v))))


def f32_weights(rng, n_bytes, std=0.02):
  """Gaussian f32, similar to an initialized neural network weight."""
  n = n_bytes // 4
  return struct.pack("<%df" % n, *(rng.gauss(0.0, std) for _ in range(n)))


def f64_walk(rng, n_bytes):
  """f64 random walk around 100 with small Gaussian steps (prices, sensors)."""
  n = n_bytes // 8
  x = 100.0
  vals = []
  for _ in range(n):
    x += rng.gauss(0.0, 0.01)
    vals.append(x)
  return struct.pack("<%dd" % n, *vals)


def audio_mono(rng, n_bytes, seed_phase=0.0):
  """i16 mono at 44.1 kHz: three tones with slow amplitude modulation, noise."""
  n = n_bytes // 2
  sr = 44100.0
  vals = []
  for i in range(n):
    t = i / sr
    amp = 6000.0 * (1.0 + 0.5 * math.sin(2 * math.pi * 0.3 * t))
    v = (
        amp * math.sin(2 * math.pi * 220.0 * t + seed_phase)
        + 0.5 * amp * math.sin(2 * math.pi * 331.0 * t)
        + 0.25 * amp * math.sin(2 * math.pi * 1250.0 * t)
        + rng.gauss(0.0, 120.0)
    )
    vals.append(clip16(v))
  return struct.pack("<%dh" % n, *vals)


def audio_stereo(rng, num_frames):
  """i16 PCM, L/R interleaved, 44.1 kHz: correlated tones plus noise.

  The channels have phase offsets and a slowly modulated amplitude.
  """
  sr = 44100.0
  vals = []
  for i in range(num_frames):
    t = i / sr
    amp = 6000.0 * (1.0 + 0.5 * math.sin(2 * math.pi * 0.3 * t))
    left = (
        amp * math.sin(2 * math.pi * 220.0 * t)
        + 0.5 * amp * math.sin(2 * math.pi * 331.0 * t)
        + 0.25 * amp * math.sin(2 * math.pi * 1250.0 * t)
    )
    right = (
        0.7 * amp * math.sin(2 * math.pi * 220.0 * t + 0.4)
        + 0.6 * amp * math.sin(2 * math.pi * 331.0 * t + 1.1)
        + 0.2 * amp * math.sin(2 * math.pi * 1250.0 * t + 2.0)
    )
    vals.append(clip16(left + rng.gauss(0.0, 120.0)))
    vals.append(clip16(right + rng.gauss(0.0, 120.0)))
  return struct.pack("<%dh" % len(vals), *vals)


def u64_snowflake(rng, n_bytes):
  """Snowflake-like ids: 41-bit ms timestamp << 22 | 10-bit node << 12 | seq."""
  n = n_bytes // 8
  ts = 1700000000000
  seq = 0
  vals = []
  for _ in range(n):
    if rng.random() < 0.3:
      ts += rng.choice((1, 1, 2, 5))
      seq = 0
    node = rng.randrange(4)
    vals.append(((ts << 22) | (node << 12) | seq) & 0xFFFFFFFFFFFFFFFF)
    seq = (seq + 1) & 0xFFF
  return struct.pack("<%dQ" % n, *vals)


def rgb24_synth(rng, w, h):
  """Interleaved RGB, 8 bit: smooth gradients, soft blobs and sensor noise."""
  blobs = [
      (
          rng.uniform(0, w),
          rng.uniform(0, h),
          rng.uniform(40, 200),
          [rng.uniform(-80, 80) for _ in range(3)],
      )
      for _ in range(12)
  ]
  out = bytearray()
  for y in range(h):
    for x in range(w):
      c = [60 + 120 * x / w, 40 + 150 * y / h, 200 - 100 * (x + y) / (w + h)]
      for bx, by, r, col in blobs:
        d2 = ((x - bx) ** 2 + (y - by) ** 2) / (r * r)
        if d2 < 9:
          f = math.exp(-d2)
          for k in range(3):
            c[k] += f * col[k]
      for k in range(3):
        out.append(max(0, min(255, int(c[k] + rng.gauss(0, 2.0)))))
  return bytes(out)


def records24(rng, num_rows):
  """24-byte records: id u64, count i32, price f32, flags 8 bytes.

  15% of the rows repeat one of the previous 2000 rows.
  """
  rows = []
  ident = 1000000
  for _ in range(num_rows):
    if rows and rng.random() < 0.15:
      rows.append(rows[rng.randrange(max(0, len(rows) - 2000), len(rows))])
      continue
    ident += rng.randrange(1, 5)
    count = int(rng.expovariate(1 / 50))
    price = round(rng.lognormvariate(3, 1), 2)
    flags = bytes([rng.randrange(4), 0, 0, 0, rng.randrange(2), 0, 0, 0])
    rows.append(struct.pack("<Qif", ident, count, price) + flags)
  return b"".join(rows)


def f32_matrix_reprows(rng, num_rows, num_cols):
  """Row-major f32 N(0, 1) matrix; 30% of rows are copies of earlier rows."""
  mat = []
  for _ in range(num_rows):
    if mat and rng.random() < 0.3:
      mat.append(mat[rng.randrange(len(mat))])
    else:
      mat.append(
          struct.pack(
              "<%df" % num_cols, *[rng.gauss(0, 1) for _ in range(num_cols)]
          )
      )
  return b"".join(mat)


def u64_ids_runs(rng, num_ids):
  """Increasing u64 ids with small gaps and repeated runs.

  10% of the steps re-insert a run of 4..63 earlier ids.
  """
  ids = []
  x = 1 << 40
  while len(ids) < num_ids:
    if ids and rng.random() < 0.1:
      k = rng.randrange(4, 64)
      ids.extend(ids[-k - rng.randrange(0, 5000) :][:k])
      continue
    x += rng.randrange(1, 300)
    ids.append(x)
  del ids[num_ids:]
  return struct.pack("<%dQ" % num_ids, *ids)


def user_synth():
  """Four 512 KiB arrays, in this order from one generator seeded with 1."""
  rng = random.Random(1)
  res = {}
  # u64 nanosecond timestamps, period 1 ms with +-5 us jitter.
  t = 1_700_000_000_000_000_000
  out = bytearray()
  for _ in range(65536):
    t += 1_000_000 + rng.randint(-5000, 5000)
    out += struct.pack("<Q", t)
  res["synth_ts_ns.u64"] = bytes(out)
  # u32 increasing row ids / offsets with gaps 1..40.
  v = 100000
  out = bytearray()
  for _ in range(131072):
    v += rng.randint(1, 40)
    out += struct.pack("<I", v)
  res["synth_offsets.u32"] = bytes(out)
  # f32 smooth sensor: slow sine plus small Gaussian noise.
  out = bytearray()
  for i in range(131072):
    x = 20.0 + 5 * math.sin(i / 500.0) + rng.gauss(0, 0.01)
    out += struct.pack("<f", x)
  res["synth_sensor.f32"] = bytes(out)
  # i16 bounded random walk with steps -30..30.
  v = 0
  out = bytearray()
  for _ in range(262144):
    v = max(-32768, min(32767, v + rng.randint(-30, 30)))
    out += struct.pack("<h", v)
  res["synth_walk.i16"] = bytes(out)
  return res


def mixed(text):
  """Two files alternating synthetic numeric data with English text."""
  res = {}
  rng = random.Random(1001)
  m = bytearray()
  pos = 0
  for _ in range(2):
    m += f32_weights(rng, 128 * KiB)
    m += text[pos : pos + 128 * KiB]
    pos += 128 * KiB
  res["mix_f32_text_128k.bin"] = bytes(m)

  rng = random.Random(1002)
  m = bytearray()
  pos = 1 << 20  # different text than above
  for i in range(2):
    m += f32_weights(rng, 64 * KiB)
    m += text[pos : pos + 64 * KiB]
    pos += 64 * KiB
    m += audio_mono(rng, 64 * KiB, seed_phase=i)
  res["mix_f32_text_i16_64k.bin"] = bytes(m)
  return res


def main():
  numeric = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  out_dir = sys.argv[1] if len(sys.argv) > 1 else numeric
  dickens = (
      sys.argv[2]
      if len(sys.argv) > 2
      else os.path.join(numeric, "..", "silesia_dickens.txt")
  )
  with open(dickens, "rb") as f:
    text = f.read()

  files = {
      "synth_weights.f32": f32_weights(random.Random(11), 256 * KiB),
      "synth_walk.f64": f64_walk(random.Random(12), 256 * KiB),
      "synth_snowflake.u64": u64_snowflake(random.Random(13), 256 * KiB),
      "synth_rgb24_384x256.rgb": rgb24_synth(random.Random(14), 384, 256),
      "synth_records24.bin": records24(random.Random(15), 16384),
      "synth_matrix_reprows_256x256.f32": f32_matrix_reprows(
          random.Random(16), 256, 256
      ),
      "synth_ids_runs.u64": u64_ids_runs(random.Random(17), 32768),
      "synth_stereo_44k.i16": audio_stereo(random.Random(18), 65536),
  }
  files.update(user_synth())
  files.update(mixed(text))
  os.makedirs(out_dir, exist_ok=True)
  for name in sorted(files):
    with open(os.path.join(out_dir, name), "wb") as f:
      f.write(files[name])
    print("%-36s %8d" % (name, len(files[name])))


if __name__ == "__main__":
  main()
