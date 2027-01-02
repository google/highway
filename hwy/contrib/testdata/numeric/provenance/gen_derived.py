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
"""Derives 8-bit audio, base64 and hex files from other files in `numeric/`.

Python 3 standard library only and deterministic. Run it after the other
generators, because it reads their outputs. The outputs have the licenses of
their inputs, see README.md.

Usage: gen_derived.py [NUMERIC_DIR]
  NUMERIC_DIR (input and output) defaults to the parent of the directory
  containing this script.
"""

import base64
import os
import struct
import sys


def read(numeric_dir, name):
  with open(os.path.join(numeric_dir, name), "rb") as f:
    return f.read()


# Upper ends of the eight mu-law segments (14-bit magnitudes plus bias).
_SEG_END = (0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF)


def mulaw(sample):
  """Returns the G.711 mu-law code of a 16-bit linear sample.

  Same algorithm as the widely used Sun Microsystems reference g711.c: the
  sample is reduced to 14 bits, biased by 33 and split into segment and
  4-bit mantissa.
  """
  v = sample >> 2
  mask = 0xFF
  if v < 0:
    v = -v
    mask = 0x7F
  v = min(v, 8159) + 0x21
  seg = 0
  while seg < 8 and v > _SEG_END[seg]:
    seg += 1
  if seg >= 8:
    return 0x7F ^ mask
  return ((seg << 4) | ((v >> (seg + 1)) & 0x0F)) ^ mask


def audio8(numeric_dir):
  """8-bit versions of the public-domain speech and band recordings.

  nasa_artemis_48k_mono.mulaw: G.711 mu-law of nasa_artemis_48k_mono.i16.
  usab_army_song_96k_stereo.u8: unsigned 8-bit PCM (top 8 bits of each signed
  24-bit sample, plus 128) of usab_army_song_96k_stereo.s24, L/R interleaved.
  """
  pcm = read(numeric_dir, "nasa_artemis_48k_mono.i16")
  samples = struct.unpack("<%dh" % (len(pcm) // 2), pcm)
  law = bytes(mulaw(s) for s in samples)
  s24 = read(numeric_dir, "usab_army_song_96k_stereo.s24")
  u8 = bytes((s24[i + 2] + 128) & 0xFF for i in range(0, len(s24), 3))
  return {
      "nasa_artemis_48k_mono.mulaw": law,
      "usab_army_song_96k_stereo.u8": u8,
  }


def b64(numeric_dir):
  """Base64 text of other files.

  gemma4_e2b_it_attn_o_l29.b64mime: MIME base64 (76-character lines ending in
  LF, as produced by base64.encodebytes) of gemma4_e2b_it_attn_o_l29.bf16.
  synth_records24.b64: unwrapped base64 of synth_records24.bin.
  """
  return {
      "gemma4_e2b_it_attn_o_l29.b64mime": base64.encodebytes(
          read(numeric_dir, "gemma4_e2b_it_attn_o_l29.bf16")
      ),
      "synth_records24.b64": base64.b64encode(
          read(numeric_dir, "synth_records24.bin")
      ),
  }


def hex_dumps(numeric_dir):
  """Line-wrapped hexadecimal dumps of binary files.

  sqlite_noaa_2023.hex: lowercase hex of the first 256 KiB of
  sqlite_noaa_2023.db, 60 hex digits per line ending in LF (xxd -p layout).
  usab_army_song_s24.hex: uppercase hex of the first 256 KiB of
  usab_army_song_96k_stereo.s24, 64 hex digits per line ending in LF.
  """

  def wrap(data, cols, upper):
    hx = data.hex().upper() if upper else data.hex()
    return (
        "\n".join(hx[i : i + cols] for i in range(0, len(hx), cols)) + "\n"
    ).encode("ascii")

  return {
      "sqlite_noaa_2023.hex": wrap(
          read(numeric_dir, "sqlite_noaa_2023.db")[: 256 * 1024], 60, False
      ),
      "usab_army_song_s24.hex": wrap(
          read(numeric_dir, "usab_army_song_96k_stereo.s24")[: 256 * 1024],
          64,
          True,
      ),
  }


def main():
  here = os.path.dirname(os.path.abspath(__file__))
  numeric_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(here)
  files = {}
  for fn in (audio8, b64, hex_dumps):
    files.update(fn(numeric_dir))
  for name in sorted(files):
    with open(os.path.join(numeric_dir, name), "wb") as f:
      f.write(files[name])
    print("%-36s %8d" % (name, len(files[name])))


if __name__ == "__main__":
  main()
