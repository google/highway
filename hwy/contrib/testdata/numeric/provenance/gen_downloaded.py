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
"""Extracts real-data files from files downloaded from their official sources.

URLs and SHA-256 of the downloads are listed below; see README.md for their
licenses. Python 3 standard library, plus the `ffmpeg` binary for decoding
FLAC. Deterministic: the inputs are verified by SHA-256 and the outputs only
depend on the decoded samples/pixels.

Usage: gen_downloaded.py DOWNLOAD_DIR [OUT_DIR]
  Missing inputs are downloaded into DOWNLOAD_DIR. OUT_DIR defaults to the
  parent of the directory containing this script.
"""

import calendar
import csv
import gzip
import hashlib
import io
import json
import math
import os
import random
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
import zipfile
import zlib

# Local name -> (URL, SHA-256, optional prefix byte limit or (start, end)).
DOWNLOADS = {
    "46026h2023.txt.gz": (
        "https://www.ndbc.noaa.gov/data/historical/stdmet/46026h2023.txt.gz",
        "26b955b6d1b5df9606db3b4ca885f169b55281d2530b405f162db96521fa3518",
        None,
    ),
    "coos_bay_bridge_520141.tif": (
        (
            "https://upload.wikimedia.org/wikipedia/commons/a/a4/"
            "COOS_BAY_BRIDGE_-_NARA_-_520141.tif"
        ),
        "89fea0a4b086421b472342942b71cf639c639b811fbfc85532758d683afc8c30",
        None,
    ),
    "line_11_kathy_l.wav": (
        (
            "https://upload.wikimedia.org/wikipedia/commons/1/11/"
            "LINE_11_KATHY_L_%28756615028320%29.wav"
        ),
        "6a571c981830fd68c2fcdd5ce51c9d50c27b76bf935ccf351d2d2296227ca9fb",
        None,
    ),
    "usab_disc2side1_head20m.flac": (
        (
            "https://archive.org/download/lp_unitec-states-army-band_none/"
            "disc2/lp_unitec-states-army-band_none_disc2side1.flac"
        ),
        "c66e30624e1b15739ab3476d98c49852db64d18107c08003de0f00293329f2fd",
        20 * 1024 * 1024,
    ),
    "sqlite-tools-linux-x64-3540100.zip": (
        "https://sqlite.org/2026/sqlite-tools-linux-x64-3540100.zip",
        "a21062b333c7d66d7d8c42054c0fab1c1899729185289ad14bd4f25f9f576d14",
        None,
    ),
    "sqlite-tools-osx-arm64-3540100.zip": (
        "https://sqlite.org/2026/sqlite-tools-osx-arm64-3540100.zip",
        "f5ba6f9c08bcb3b7220dea07238cd3de88b936cf5b956d7fe458bf2ff0782db6",
        None,
    ),
    "rainbow_trout_transparent.png": (
        (
            "https://upload.wikimedia.org/wikipedia/commons/1/16/"
            "Rainbow_trout_transparent.png"
        ),
        "69f1e39d46279c6cd1b4c79088ea72696df8cf7139cce09e0255e1a82c23668a",
        None,
    ),
    "GCF_000005845.2_ASM584v2_genomic.fna.gz": (
        (
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/"
            "GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_genomic.fna.gz"
        ),
        "a96d3cfa58c88d477013c768f90a11d2386d42a70d566abfb6d9013dcbd24255",
        None,
    ),
    "GCF_000005845.2_ASM584v2_cds_from_genomic.fna.gz": (
        (
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/"
            "GCF_000005845.2_ASM584v2/"
            "GCF_000005845.2_ASM584v2_cds_from_genomic.fna.gz"
        ),
        "8b7b48b7b905313082141db4b77807b7aafebca7a5c40bbd42832baacd1cfd9b",
        None,
    ),
    "GCF_000010245.2_ASM1024v1_genomic.fna.gz": (
        (
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/010/245/"
            "GCF_000010245.2_ASM1024v1/GCF_000010245.2_ASM1024v1_genomic.fna.gz"
        ),
        "3406446fee02bd947de0c3d834814c4450c3522ea796bbf3c1655b961969b14e",
        None,
    ),
    "GCF_000019425.1_ASM1942v1_genomic.fna.gz": (
        (
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/019/425/"
            "GCF_000019425.1_ASM1942v1/GCF_000019425.1_ASM1942v1_genomic.fna.gz"
        ),
        "f7fd19d29863434153e1a39516bf1f9ed46ce81bdfb796208b52b5ea6d27c3e7",
        None,
    ),
    "2023-11-05_oasst2_ready.messages.jsonl.gz": (
        (
            "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/"
            "179dd21fc55192153d94adb0e0ce8f69e222bf75/"
            "2023-11-05_oasst2_ready.messages.jsonl.gz"
        ),
        "a9f240c4c77aa1378364f70d37e753c07ba284e247b019d700e1947a0e5da751",
        None,
    ),
    "httpd_core.html.ja.utf8": (
        (
            "https://raw.githubusercontent.com/apache/httpd/"
            "e5d9341b13e3b86a79193581cc69cdaabf368af3/"
            "docs/manual/mod/core.html.ja.utf8"
        ),
        "bca3e23194700d17ae8a0bab03b8dfb3542c759c1b4244b7a7ec38fd87c6733b",
        None,
    ),
    "sqlite-wasm-3550000.zip": (
        "https://sqlite.org/2026/sqlite-wasm-3550000.zip",
        "99398802a12d3c80c3383f032714b4a9e98c4dddecfd0adaefbe4d2bc0e8febf",
        None,
    ),
    "StormEvents_details-ftp_v1.0_d2023_c20261119.csv.gz": (
        (
            "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
            "StormEvents_details-ftp_v1.0_d2023_c20261119.csv.gz"
        ),
        "731b7c9e73900a815f0352f65c469903976f1c971614963eb5cd37196d0b47a4",
        None,
    ),
    "k8s_flowcontrol_v1.json": (
        (
            "https://raw.githubusercontent.com/kubernetes/kubernetes/"
            "1713caffe1c7b5c1a8c96d96864bafd21663cb15/api/openapi-spec/v3/"
            "apis__flowcontrol.apiserver.k8s.io__v1_openapi.json"
        ),
        "6593ab7e97e88c5d57c39a469fd4db8df708cb3316e01654b86e44d0ba8c14eb",
        None,
    ),
    "oasst2_trees_head512k.jsonl.gz": (
        (
            "https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/"
            "179dd21fc55192153d94adb0e0ce8f69e222bf75/"
            "2023-11-05_oasst2_ready.trees.jsonl.gz"
        ),
        "68c60eadafd81c051d2025fe05be714a6e42b8885cde250f881d699fa23dce57",
        512 * 1024,
    ),
    "qwen25_7b_gptq_attn_q_l0.i4": (
        (
            "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4/"
            "resolve/e9c932ac1893a49ae0fc497ad6e1e86e2e39af20/"
            "model-00001-of-00002.safetensors"
        ),
        "31529e59378c5fb0659b5d737153864195f055ccd8b501575d5f4f50ae1d7340",
        (113351848, 113613991),
    ),
    "qwen25_7b_gptq_mlp_down_l0.i4": (
        (
            "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4/"
            "resolve/e9c932ac1893a49ae0fc497ad6e1e86e2e39af20/"
            "model-00001-of-00002.safetensors"
        ),
        "a4ef74d06d41fbcb4bca7c8f804f98257ba5020be6c0ffa03b8fcb8ac9cf9e49",
        (17006760, 17268903),
    ),
}


def fetch(download_dir, name):
  """Returns the local path of input `name` after verifying its SHA-256."""
  url, sha, byte_spec = DOWNLOADS[name]
  if isinstance(byte_spec, tuple):
    range_start, range_end = byte_spec
    max_bytes = range_end - range_start + 1
  else:
    range_start = 0
    max_bytes = byte_spec
  local = os.path.join(download_dir, name)
  if not os.path.exists(local):
    os.makedirs(download_dir, exist_ok=True)
    headers = {
        "User-Agent": (
            "highway-testdata-generator/1.0 (https://github.com/google/highway)"
        )
    }
    if max_bytes is not None:
      headers["Range"] = "bytes=%d-%d" % (
          range_start,
          range_start + max_bytes - 1,
      )
    for attempt in range(4):
      try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as r, open(local, "wb") as out:
          remaining = max_bytes
          while True:
            to_read = 1 << 20 if remaining is None else min(1 << 20, remaining)
            if to_read <= 0:
              break
            chunk = r.read(to_read)
            if not chunk:
              break
            out.write(chunk)
            if remaining is not None:
              remaining -= len(chunk)
        break
      except urllib.error.HTTPError as e:
        if e.code == 429 and attempt < 3:
          time.sleep(2 ** (attempt + 1))
          continue
        raise
  h = hashlib.sha256()
  with open(local, "rb") as f:
    remaining = max_bytes
    while True:
      to_read = 1 << 20 if remaining is None else min(1 << 20, remaining)
      if to_read <= 0:
        break
      chunk = f.read(to_read)
      if not chunk:
        break
      h.update(chunk)
      if remaining is not None:
        remaining -= len(chunk)
    if remaining is not None and remaining > 0:
      sys.exit("File too short for " + local)
  if h.hexdigest() != sha:
    sys.exit("SHA-256 mismatch for " + local)
  return local


def ndbc(download_dir):
  """NOAA NDBC station 46026 standard meteorological data of 2023.

  The observations are at 10-minute intervals; missing values are the NDBC
  sentinels 99, 999, 9999.
  ndbc46026_2023_rows.rec: the first 3640 rows as 72-byte records: u64 seconds
  since 1970-01-01 UTC, then WDIR, WSPD, GST, WVHT, DPD, APD, PRES, WTMP as f64.
  ndbc46026_2023_cols.f32: the following 5041 rows, all 13 value columns
  (WDIR WSPD GST WVHT DPD APD MWD PRES ATMP WTMP DEWP VIS TIDE) as f32,
  column-major.
  """
  with open(fetch(download_dir, "46026h2023.txt.gz"), "rb") as f:
    text = gzip.decompress(f.read())
  rows = []
  for line in text.decode("ascii").splitlines():
    if line.startswith("#"):
      continue
    f = line.split()
    assert len(f) == 18
    t = calendar.timegm(tuple(int(x) for x in f[0:5]) + (0,))
    rows.append((t, [float(x) for x in f[5:]]))
  pick = (0, 1, 2, 3, 4, 5, 7, 9)
  rec = b"".join(
      struct.pack("<Q8d", t, *[v[i] for i in pick]) for t, v in rows[:3640]
  )
  block = rows[3640 : 3640 + 5041]
  assert len(block) == 5041
  cols = b"".join(
      struct.pack("<%df" % len(block), *[v[c] for _, v in block])
      for c in range(13)
  )
  return {"ndbc46026_2023_rows.rec": rec, "ndbc46026_2023_cols.f32": cols}


def tiff_gray8(data):
  """Returns (width, height, pixels) of an uncompressed single-strip gray8 TIFF."""
  if data[:2] == b"II":
    endian = "<"
  elif data[:2] == b"MM":
    endian = ">"
  else:
    raise AssertionError("Not a TIFF file")
  magic, ifd_off = struct.unpack(endian + "HI", data[2:8])
  assert magic == 42
  (num_entries,) = struct.unpack(endian + "H", data[ifd_off : ifd_off + 2])
  tags = {}
  for i in range(num_entries):
    pos = ifd_off + 2 + i * 12
    tag, typ, cnt = struct.unpack(endian + "HHI", data[pos : pos + 8])
    raw_val = data[pos + 8 : pos + 12]
    if cnt == 1 and typ == 3:
      tags[tag] = struct.unpack(endian + "H", raw_val[:2])[0]
    elif cnt == 1 and typ == 4:
      tags[tag] = struct.unpack(endian + "I", raw_val)[0]
  w, h = tags[256], tags[257]
  assert tags[258] == 8  # BitsPerSample
  assert tags[259] == 1  # Compression: uncompressed
  assert tags[262] == 1  # PhotometricInterpretation: BlackIsZero
  assert tags[277] == 1  # SamplesPerPixel
  off, nbytes = tags[273], tags[279]
  assert nbytes == w * h
  return w, h, data[off : off + nbytes]


def box5(img, w, h):
  """5x5 mean filter with edge clamping (separable)."""
  tmp = [0.0] * (w * h)
  for y in range(h):
    row = img[y * w : (y + 1) * w]
    for x in range(w):
      s = 0.0
      for d in (-2, -1, 0, 1, 2):
        s += row[min(w - 1, max(0, x + d))]
      tmp[y * w + x] = s / 5.0
  out = [0.0] * (w * h)
  for y in range(h):
    for x in range(w):
      s = 0.0
      for d in (-2, -1, 0, 1, 2):
        s += tmp[min(h - 1, max(0, y + d)) * w + x]
      out[y * w + x] = s / 5.0
  return out


def deconvolve(pixels, w, first_row, num_rows):
  """Returns f64 rows of a Richardson-Lucy deconvolution of blurred pixels.

  The band of rows plus a margin of 16 rows on each side (edges clamped) is
  normalized to [0, 1], blurred with a 5x5 box PSF, perturbed with uniform
  noise (std 0.1 of the image std) and deconvolved with 5 iterations. Only
  correctly rounded operations (+ - * / sqrt fsum) are used, so the result does
  not depend on the math library or Python version.
  """
  top = max(0, first_row - 16)
  h = num_rows + (first_row - top) + 16
  img = [pixels[top * w + i] / 255.0 for i in range(w * h)]
  blurred = box5(img, w, h)
  # math.fsum is exactly rounded, unlike sum(), whose float algorithm changed
  # in Python 3.12.
  mean = math.fsum(blurred) / len(blurred)
  std = math.sqrt(
      math.fsum((v - mean) * (v - mean) for v in blurred) / len(blurred)
  )
  rng = random.Random(20)
  scale = 0.1 * std * math.sqrt(12.0)  # uniform noise with std 0.1 * std
  data = [max(1e-6, v + scale * (rng.random() - 0.5)) for v in blurred]
  est = [0.5] * (w * h)
  for _ in range(5):
    conv = box5(est, w, h)
    ratio = [d / max(c, 1e-12) for d, c in zip(data, conv)]
    corr = box5(ratio, w, h)  # the box PSF is symmetric
    est = [e * c for e, c in zip(est, corr)]
  start = (first_row - top) * w
  return struct.pack(
      "<%dd" % (num_rows * w), *est[start : start + num_rows * w]
  )


def coos_bay(download_dir):
  """Coos Bay Bridge (1938) grayscale photo crop and its deconvolution.

  coos_bay_512x512.u8: center 512x512 8-bit grayscale crop (x=1244..1755,
  y=823..1334) of the 3000x2159 National Park Service photograph.
  coos_bay_deconv_512x64.f64: rows 224..287 of our Richardson-Lucy
  deconvolution of a blurred, noisy copy of the crop.
  """
  with open(fetch(download_dir, "coos_bay_bridge_520141.tif"), "rb") as f:
    w, h, pixels = tiff_gray8(f.read())
  assert (w, h) == (3000, 2159)
  x0, y0 = (w - 512) // 2, (h - 512) // 2
  crop = b"".join(
      pixels[(y0 + y) * w + x0 : (y0 + y) * w + x0 + 512] for y in range(512)
  )
  return {
      "coos_bay_512x512.u8": crop,
      "coos_bay_deconv_512x64.f64": deconvolve(crop, 512, 224, 64),
  }


def speech(download_dir):
  """512 KiB of the 48 kHz mono 16-bit NASA Artemis voiceover as raw s16le.

  The source WAV is 48 kHz 24-bit 2-channel with identical L/R channels.
  The excerpt is frames 91200..353343 (starting at 1.9 s), taking the top 16
  bits of each signed 24-bit little-endian sample.
  """
  with wave.open(fetch(download_dir, "line_11_kathy_l.wav"), "rb") as w:
    fmt = (w.getnchannels(), w.getframerate(), w.getsampwidth())
    assert fmt == (2, 48000, 3), fmt
    raw = w.readframes(w.getnframes())
  first = 91200  # 1.9 s
  num_frames = 262144  # 512 KiB of i16
  sl = raw[first * 6 : (first + num_frames) * 6]
  assert len(sl) == num_frames * 6
  for i in range(0, len(sl), 6):
    assert sl[i : i + 3] == sl[i + 3 : i + 6]
  pcm16 = b"".join(sl[i + 1 : i + 3] for i in range(0, len(sl), 6))
  return {"nasa_artemis_48k_mono.i16": pcm16}


def decode_flac(path, sample_fmt, duration_sec=None):
  """Returns the samples of the first audio stream of a FLAC file."""
  cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0"]
  if duration_sec is not None:
    cmd += ["-t", str(duration_sec)]
  cmd += ["-f", sample_fmt, "-acodec", "pcm_" + sample_fmt, "-"]
  return subprocess.run(cmd, check=True, capture_output=True).stdout


def army_song(download_dir):
  """One second of "The Army Goes Rolling Along" (96 kHz 24-bit stereo s24le).

  Performed by the U.S. Army Band and Chorus (Disc 2, Side 1, Track 1).
  The excerpt is frames 5376000..5471999 (starting at 56.0 s).
  """
  pcm = decode_flac(
      fetch(download_dir, "usab_disc2side1_head20m.flac"),
      "s24le",
      duration_sec=58,
  )
  frame = 2 * 3
  first = 56 * 96000
  return {
      "usab_army_song_96k_stereo.s24": pcm[
          first * frame : (first + 96000) * frame
      ]
  }


def sqldiff(download_dir):
  """Contiguous excerpts of the `sqldiff` executable of the SQLite tools.

  sqldiff_x86_64_elf_tail768k.bin: the last 768 KiB of the x86-64 ELF file
  (end of .text, then .rodata, .eh_frame, .data and the section headers).
  sqldiff_arm64_macho_512k.bin: file bytes 0x118000..0x197fff of the arm64
  Mach-O file (end of __text, then __stubs, __const, __cstring, __unwind_info
  and the __DATA_CONST and __DATA segments).
  """
  res = {}
  zips = (
      ("sqlite-tools-linux-x64-3540100.zip", "sqldiff_x86_64_elf_tail768k.bin"),
      ("sqlite-tools-osx-arm64-3540100.zip", "sqldiff_arm64_macho_512k.bin"),
  )
  for zip_name, out_name in zips:
    with zipfile.ZipFile(fetch(download_dir, zip_name)) as z:
      exe = z.read("sqldiff")
    if "x86_64" in out_name:
      assert exe[:4] == b"\x7fELF" and len(exe) == 1596160
      res[out_name] = exe[-768 * 1024 :]
    else:
      assert exe[:4] == b"\xcf\xfa\xed\xfe" and len(exe) == 1700584
      res[out_name] = exe[0x118000:0x198000]
  return res


def ecoli(download_dir):
  """E. coli K-12 RefSeq FASTA excerpts (MG1655, W3110, DH10B).

  ecoli_k12_fasta_9600lines.txt: the MG1655 FASTA header line and the first
  9600 sequence lines (80 bases each, newline-terminated) as distributed.
  ecoli_k12_2bit.bin: the same 768000 bases packed 4 per byte, first base in
  the most significant bits, A=0 C=1 G=2 T=3.
  ecoli_k12_cds_512k.fna: multi-record FASTA of the first 451 complete MG1655
  coding sequences fitting within 512 KiB, 80-base wrapped as distributed.
  ecoli_k12_strains_rep.fna: repetitive 3-strain multi-record single-line FASTA
  concatenating homologous 160000-base slices (lines 6251..8250, bases
  500000..659999) of MG1655, W3110 and DH10B.
  """
  with open(
      fetch(download_dir, "GCF_000005845.2_ASM584v2_genomic.fna.gz"), "rb"
  ) as f:
    mg_lines = gzip.decompress(f.read()).split(b"\n")
  assert mg_lines[0].startswith(b">NC_000913.3 ")
  seq_lines = mg_lines[1:9601]
  assert all(len(l) == 80 for l in seq_lines)
  text = b"\n".join(mg_lines[:9601]) + b"\n"
  bases = b"".join(seq_lines)
  code = {ord("A"): 0, ord("C"): 1, ord("G"): 2, ord("T"): 3}
  packed = bytearray()
  for i in range(0, len(bases), 4):
    v = 0
    for c in bases[i : i + 4]:
      v = (v << 2) | code[c]
    packed.append(v)

  with open(
      fetch(download_dir, "GCF_000005845.2_ASM584v2_cds_from_genomic.fna.gz"),
      "rb",
  ) as f:
    cds_raw = gzip.decompress(f.read())
  parts = cds_raw.split(b"\n>")
  recs = (
      [parts[0] + b"\n"]
      + [b">" + p + b"\n" for p in parts[1:-1]]
      + [b">" + parts[-1]]
  )
  cds_buf = bytearray()
  for r in recs:
    if len(cds_buf) + len(r) > 512 * 1024 and cds_buf:
      break
    cds_buf += r

  rep_buf = bytearray()
  for name, prefix in (
      ("GCF_000005845.2_ASM584v2_genomic.fna.gz", b">NC_000913.3 "),
      ("GCF_000010245.2_ASM1024v1_genomic.fna.gz", b">NC_007779.1 "),
      ("GCF_000019425.1_ASM1942v1_genomic.fna.gz", b">NC_010473.1 "),
  ):
    with open(fetch(download_dir, name), "rb") as f:
      lines = gzip.decompress(f.read()).split(b"\n")
    assert lines[0].startswith(prefix)
    sl = lines[6251:8251]
    assert len(sl) == 2000 and all(len(l) == 80 for l in sl)
    rep_buf += lines[0] + b"\n" + b"".join(sl) + b"\n"

  return {
      "ecoli_k12_fasta_9600lines.txt": text,
      "ecoli_k12_2bit.bin": bytes(packed),
      "ecoli_k12_cds_512k.fna": bytes(cds_buf),
      "ecoli_k12_strains_rep.fna": bytes(rep_buf),
  }


def png_rgba8(data):
  """Returns (width, height, pixels) of a non-interlaced 8-bit RGBA PNG."""
  assert data[:8] == b"\x89PNG\r\n\x1a\n"
  pos = 8
  idat = bytearray()
  w = h = 0
  while pos < len(data):
    n, kind = struct.unpack(">I4s", data[pos : pos + 8])
    body = data[pos + 8 : pos + 8 + n]
    pos += 12 + n
    if kind == b"IHDR":
      w, h, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
      assert (depth, color, interlace) == (8, 6, 0)
    elif kind == b"IDAT":
      idat += body
    elif kind == b"IEND":
      break
  raw = zlib.decompress(bytes(idat))
  bpp = 4
  stride = w * bpp
  out = bytearray()
  prev = bytearray(stride)
  for y in range(h):
    ftype = raw[y * (stride + 1)]
    line = bytearray(raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
    for x in range(stride):
      a = line[x - bpp] if x >= bpp else 0
      b = prev[x]
      c = prev[x - bpp] if x >= bpp else 0
      if ftype == 1:
        line[x] = (line[x] + a) & 0xFF
      elif ftype == 2:
        line[x] = (line[x] + b) & 0xFF
      elif ftype == 3:
        line[x] = (line[x] + (a + b) // 2) & 0xFF
      elif ftype == 4:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
        line[x] = (line[x] + pred) & 0xFF
      else:
        assert ftype == 0
    out += line
    prev = line
  return w, h, bytes(out)


def trout(download_dir):
  """The decoded RGBA image (327x327, interleaved R, G, B, A, row-major)."""
  with open(fetch(download_dir, "rainbow_trout_transparent.png"), "rb") as f:
    w, h, pixels = png_rgba8(f.read())
  assert (w, h) == (327, 327)
  return {"trout_327x327.rgba": pixels}


_OASST_DETOXIFY_KEYS = (
    "toxicity",
    "severe_toxicity",
    "obscene",
    "identity_attack",
    "insult",
    "threat",
    "sexual_explicit",
)
_OASST_LABEL_KEYS = (
    "spam",
    "pii",
    "not_appropriate",
    "hate_speech",
    "sexual_content",
    "violence",
    "lang_mismatch",
)
# Skip messages referencing external licenses or Wikipedia so excerpts remain
# clean crowd-authored text without spurious license-scanner hits.
_OASST_SKIP_SUBSTRS = (
    "gpl",
    "lgpl",
    "agpl",
    "cc-by",
    "creative commons",
    "mit license",
    "bsd license",
    "mpl",
    "copyright",
    "wikipedia",
    "\u7ef4\u57fa\u767e\u79d1",
    "\u30a6\u30a3\u30ad\u30da\u30c7\u30a3\u30a2",
    "\u0432\u0438\u043a\u0438\u043f\u0435\u0434\u0438",
    "wikip\u00e9dia",
)


def oasst_utf8(download_dir):
  """Multilingual UTF-8 prose from OpenAssistant OASST2 (Apache-2.0).

  Extracts clean, reviewed, human-written messages across five scripts/regimes:
  - utf8_zh_oasst.txt: Chinese (wide 3-byte CJK ideographs)
  - utf8_ja_oasst.txt: Japanese (3-byte Kana + Kanji)
  - utf8_th_oasst.txt: Thai (narrow single-block 3-byte U+0E00..U+0E7F)
  - utf8_ru_oasst.txt: Russian (2-byte Cyrillic + ASCII punctuation)
  - utf8_fr_oasst.txt: French (mostly 1-byte ASCII + 2-byte accented Latin)

  Args:
    download_dir: Directory where downloaded inputs are cached.

  Returns:
    Mapping from output filename to UTF-8 encoded bytes.
  """
  specs = {
      "zh": ("utf8_zh_oasst.txt", 384 * 1024),
      "ja": ("utf8_ja_oasst.txt", 256 * 1024),
      "th": ("utf8_th_oasst.txt", 256 * 1024),
      "ru": ("utf8_ru_oasst.txt", 384 * 1024),
      "fr": ("utf8_fr_oasst.txt", 256 * 1024),
  }
  texts = {lang: [] for lang in specs}
  totals = {lang: 0 for lang in specs}
  done = set()
  path = fetch(download_dir, "2023-11-05_oasst2_ready.messages.jsonl.gz")
  with gzip.open(path, "rt", encoding="utf-8") as f:
    for line in f:
      m = json.loads(line)
      lang = m.get("lang")
      if lang not in specs or lang in done:
        continue
      if m.get("deleted") or not m.get("review_result") or m.get("synthetic"):
        continue
      det = m.get("detoxify") or {}
      if any((det.get(k) or 0) > 0.05 for k in _OASST_DETOXIFY_KEYS):
        continue
      labels = m.get("labels") or {}
      if any(
          (labels.get(k, {}).get("value") or 0) > 0.1 for k in _OASST_LABEL_KEYS
      ):
        continue
      t = m.get("text", "").strip()
      if len(t) < 20:
        continue
      low = t.lower()
      if any(sub in low for sub in _OASST_SKIP_SUBSTRS):
        continue
      add = len(t.encode("utf-8")) + (2 if texts[lang] else 1)
      _, max_bytes = specs[lang]
      if totals[lang] + add > max_bytes and texts[lang]:
        done.add(lang)
        continue
      texts[lang].append(t)
      totals[lang] += add
  res = {}
  for lang, (out_name, _) in specs.items():
    data = ("\n\n".join(texts[lang]) + "\n").encode("utf-8")
    assert data.decode("utf-8")
    res[out_name] = data
  return res


def httpd_ja(download_dir):
  """Apache HTTP Server Japanese core manual HTML (mixed ASCII + 3-byte CJK)."""
  with open(fetch(download_dir, "httpd_core.html.ja.utf8"), "rb") as f:
    data = f.read()
  assert data.decode("utf-8")
  return {"utf8_ja_httpd.html": data}


def sqlite_wasm(download_dir):
  """Official SQLite 3.55.0 WebAssembly binary (public domain).

  Args:
    download_dir: Directory where downloaded inputs are cached.

  Returns:
    Mapping containing sqlite3_wasm_355.wasm bytes.
  """
  with zipfile.ZipFile(fetch(download_dir, "sqlite-wasm-3550000.zip")) as z:
    data = z.read("sqlite-wasm-3550000/jswasm/sqlite3.wasm")
  assert data[:8] == b"\x00asm\x01\x00\x00\x00"
  return {"sqlite3_wasm_355.wasm": data}


def qwen_int4(download_dir):
  """4-bit GPTQ tensor excerpts from Qwen2.5-7B-Instruct-GPTQ-Int4 (Apache-2.0).

  Args:
    download_dir: Directory where downloaded inputs are cached.

  Returns:
    Mapping from output filename to packed 4-bit tensor bytes.
  """
  res = {}
  for name in (
      "qwen25_7b_gptq_attn_q_l0.i4",
      "qwen25_7b_gptq_mlp_down_l0.i4",
  ):
    with open(fetch(download_dir, name), "rb") as f:
      data = f.read()
    assert len(data) == 262144
    res[name] = data
  return res


def structured_json(download_dir):
  """Structured/nested JSON from Kubernetes OpenAPI and OASST2 (Apache-2.0).

  Args:
    download_dir: Directory where downloaded inputs are cached.

  Returns:
    Mapping containing json_k8s_flowcontrol_v1.json and json_oasst2_trees.jsonl.
  """
  with open(fetch(download_dir, "k8s_flowcontrol_v1.json"), "rb") as f:
    k8s_b = f.read()
  json.loads(k8s_b)
  with open(fetch(download_dir, "oasst2_trees_head512k.jsonl.gz"), "rb") as f:
    gz_head = f.read()
  dec = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(gz_head)
  lines = dec.split(b"\n")[:-1]
  kept = []
  total = 0
  for raw_line in lines:
    low = raw_line.decode("utf-8", errors="ignore").lower()
    if any(sub in low for sub in _OASST_SKIP_SUBSTRS[:10]):
      continue
    json.loads(raw_line)
    if total + len(raw_line) + 1 > 393216 and kept:
      break
    kept.append(raw_line)
    total += len(raw_line) + 1
  return {
      "json_k8s_flowcontrol_v1.json": k8s_b,
      "json_oasst2_trees.jsonl": b"\n".join(kept) + b"\n",
  }


def _crc32c(data):
  """Computes Castagnoli CRC32C of `data`."""
  poly = 0x82F63B78
  c = 0xFFFFFFFF
  for b in data:
    c ^= b
    for _ in range(8):
      c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
  return c ^ 0xFFFFFFFF


def _mask_crc(crc):
  return (((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) + 0xA282EAD8) & 0xFFFFFFFF


def _encode_varint(n):
  out = bytearray()
  while n >= 0x80:
    out.append((n & 0x7F) | 0x80)
    n >>= 7
  out.append(n)
  return bytes(out)


def _build_leveldb_block(entries, restart_interval=16):
  """Builds one LevelDB/RocksDB prefix-compressed block."""
  buf = bytearray()
  restarts = [0]
  last_key = b""
  counter = 0
  for k, v in entries:
    shared = 0
    if counter < restart_interval:
      lim = min(len(last_key), len(k))
      while shared < lim and last_key[shared] == k[shared]:
        shared += 1
    else:
      restarts.append(len(buf))
      counter = 0
    buf += _encode_varint(shared)
    buf += _encode_varint(len(k) - shared)
    buf += _encode_varint(len(v))
    buf += k[shared:]
    buf += v
    last_key = k
    counter += 1
  for r in restarts:
    buf += struct.pack("<I", r)
  buf += struct.pack("<I", len(restarts))
  return bytes(buf)


def _build_string_table(sorted_kv, block_size=4096):
  """Builds an uncompressed LevelDB/RocksDB v1 string table."""
  out = bytearray()

  def write_block(block_bytes):
    offset = len(out)
    out.extend(block_bytes)
    ctype = b"\x00"  # kNoCompression
    crc = _mask_crc(_crc32c(block_bytes + ctype))
    out.extend(ctype)
    out.extend(struct.pack("<I", crc))
    return (offset, len(block_bytes))

  def enc_handle(handle):
    return _encode_varint(handle[0]) + _encode_varint(handle[1])

  index_entries = []
  cur = []
  cur_est = 4
  for k, v in sorted_kv:
    cur.append((k, v))
    cur_est += len(k) + len(v) + 6
    if cur_est >= block_size:
      blk = _build_leveldb_block(cur, restart_interval=16)
      index_entries.append((cur[-1][0], enc_handle(write_block(blk))))
      cur = []
      cur_est = 4
  if cur:
    blk = _build_leveldb_block(cur, restart_interval=16)
    index_entries.append((cur[-1][0], enc_handle(write_block(blk))))

  meta_handle = write_block(_build_leveldb_block([], restart_interval=1))
  idx_handle = write_block(
      _build_leveldb_block(index_entries, restart_interval=1)
  )
  footer = enc_handle(meta_handle) + enc_handle(idx_handle)
  footer += b"\x00" * (40 - len(footer))
  footer += struct.pack("<Q", 0xDB4775248B80FB57)
  out.extend(footer)
  return bytes(out)


def noaa_structured(download_dir):
  """NOAA Storm Events CSV, SQLite 3 DB, and uncompressed LevelDB string table.

  Args:
    download_dir: Directory where downloaded inputs are cached.

  Returns:
    Mapping for noaa_stormevents_2023.csv, noaa_2023.sst, and
    sqlite_noaa_2023.db.
  """
  se_path = fetch(
      download_dir, "StormEvents_details-ftp_v1.0_d2023_c20261119.csv.gz"
  )
  with open(se_path, "rb") as f:
    raw_csv = gzip.decompress(f.read()).decode("utf-8", errors="replace")
  storm_rows = list(csv.reader(io.StringIO(raw_csv)))

  # 1. CSV slice (~640 KiB of complete rows)
  buf = io.StringIO()
  writer = csv.writer(buf, lineterminator="\n")
  for idx_row, r in enumerate(storm_rows):
    pos = buf.tell()
    writer.writerow(r)
    if buf.tell() > 655360 and idx_row > 10:
      buf.seek(pos)
      buf.truncate(pos)
      break
  csv_bytes = buf.getvalue().encode("utf-8")

  # Load NDBC buoy observations (reused from 46026h2023.txt.gz)
  with open(fetch(download_dir, "46026h2023.txt.gz"), "rb") as f:
    ndbc_text = gzip.decompress(f.read()).decode("ascii")
  ndbc_rows = []
  for line in ndbc_text.splitlines():
    if line.startswith("#"):
      continue
    cols = line.split()
    ts = "%s-%s-%sT%s:%sZ" % tuple(cols[0:5])
    t = calendar.timegm(tuple(int(x) for x in cols[0:5]) + (0,))
    ndbc_rows.append((ts, t, cols[5:]))

  # 2. Uncompressed LevelDB/RocksDB v1 string table with InternalKeys
  hdr = storm_rows[0]
  col = {name: i for i, name in enumerate(hdr)}
  kv = {}
  for r in storm_rows[1:2600]:
    st = r[col["STATE"]].replace(" ", "_")
    ev = r[col["EVENT_TYPE"]].replace(" ", "_")
    eid = r[col["EVENT_ID"]].zfill(9)
    k = ("noaa/storm/2023/%s/%s/%s" % (st, ev, eid)).encode("utf-8")
    v = json.dumps(
        {
            "ep": int(r[col["EPISODE_ID"]]),
            "begin": r[col["BEGIN_DATE_TIME"]],
            "end": r[col["END_DATE_TIME"]],
            "cz": r[col["CZ_NAME"]],
            "wfo": r[col["WFO"]],
            "mag": r[col["MAGNITUDE"]],
            "lat": r[col["BEGIN_LAT"]],
            "lon": r[col["BEGIN_LON"]],
            "dmg": r[col["DAMAGE_PROPERTY"]],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    kv[k] = v
  for ts, t, vals in ndbc_rows[:2400]:
    k = ("noaa/ndbc/46026/" + ts).encode("utf-8")
    pick = (0, 1, 2, 3, 4, 5, 7, 9)
    v = struct.pack("<Q8f", t, *(float(vals[i]) for i in pick))
    kv[k] = v
  sorted_internal = [
      (uk + struct.pack("<Q", ((seq + 1) << 8) | 1), val)
      for seq, (uk, val) in enumerate(sorted(kv.items()))
  ]
  sst_bytes = _build_string_table(sorted_internal, block_size=4096)

  # 3. SQLite 3 database (4 KiB pages, 2 normalized tables + 3 indexes)
  with tempfile.TemporaryDirectory() as tmp:
    db_path = os.path.join(tmp, "sqlite_noaa_2023.db")
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("PRAGMA page_size = 4096")
    cur.execute("PRAGMA journal_mode = DELETE")
    cur.execute(
        "CREATE TABLE storm_events (event_id INTEGER PRIMARY KEY,"
        " episode_id INTEGER NOT NULL, begin_ym INTEGER NOT NULL,"
        " state TEXT NOT NULL, state_fips INTEGER, event_type TEXT NOT NULL,"
        " cz_name TEXT, wfo TEXT, begin_dt TEXT, end_dt TEXT, magnitude REAL,"
        " begin_lat REAL, begin_lon REAL, damage_property TEXT, narrative TEXT)"
    )
    cur.execute(
        "CREATE TABLE buoy_obs (ts_utc INTEGER PRIMARY KEY,"
        " station TEXT NOT NULL, wdir REAL, wspd REAL, gst REAL, wvht REAL,"
        " dpd REAL, pres REAL, atmp REAL, wtmp REAL)"
    )
    ev_rows = []
    for r in storm_rows[1:850]:
      ev_rows.append((
          int(r[col["EVENT_ID"]]),
          int(r[col["EPISODE_ID"]]),
          int(r[col["BEGIN_YEARMONTH"]]),
          r[col["STATE"]],
          int(r[col["STATE_FIPS"]]) if r[col["STATE_FIPS"]] else None,
          r[col["EVENT_TYPE"]],
          r[col["CZ_NAME"]] or None,
          r[col["WFO"]] or None,
          r[col["BEGIN_DATE_TIME"]] or None,
          r[col["END_DATE_TIME"]] or None,
          float(r[col["MAGNITUDE"]]) if r[col["MAGNITUDE"]] else None,
          float(r[col["BEGIN_LAT"]]) if r[col["BEGIN_LAT"]] else None,
          float(r[col["BEGIN_LON"]]) if r[col["BEGIN_LON"]] else None,
          r[col["DAMAGE_PROPERTY"]] or None,
          r[col["EVENT_NARRATIVE"]] or None,
      ))
    cur.executemany(
        "INSERT INTO storm_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ev_rows,
    )
    buoy_rows = [
        (
            t,
            "46026",
            float(vals[0]),
            float(vals[1]),
            float(vals[2]),
            float(vals[3]),
            float(vals[4]),
            float(vals[7]),
            float(vals[8]),
            float(vals[9]),
        )
        for _, t, vals in ndbc_rows[:2800]
    ]
    cur.executemany(
        "INSERT INTO buoy_obs VALUES (?,?,?,?,?,?,?,?,?,?)", buoy_rows
    )
    cur.execute(
        "CREATE INDEX idx_storm_state_type ON"
        " storm_events(state, event_type, begin_ym)"
    )
    cur.execute(
        "CREATE INDEX idx_storm_geo ON storm_events(begin_lat, begin_lon)"
    )
    cur.execute("CREATE INDEX idx_buoy_wspd ON buoy_obs(station, wspd, pres)")
    con.commit()
    assert cur.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    con.close()
    with open(db_path, "rb") as f:
      db_bytes = f.read()

  return {
      "noaa_stormevents_2023.csv": csv_bytes,
      "noaa_2023.sst": sst_bytes,
      "sqlite_noaa_2023.db": db_bytes,
  }


def main():
  if len(sys.argv) < 2:
    sys.exit(__doc__)
  download_dir = sys.argv[1]
  here = os.path.dirname(os.path.abspath(__file__))
  out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(here)
  files = {}
  for fn in (
      ndbc,
      coos_bay,
      speech,
      army_song,
      sqldiff,
      sqlite_wasm,
      ecoli,
      trout,
      oasst_utf8,
      httpd_ja,
      qwen_int4,
      structured_json,
      noaa_structured,
  ):
    files.update(fn(download_dir))
  os.makedirs(out_dir, exist_ok=True)
  for name in sorted(files):
    with open(os.path.join(out_dir, name), "wb") as f:
      f.write(files[name])
    print("%-36s %8d" % (name, len(files[name])))


if __name__ == "__main__":
  main()
