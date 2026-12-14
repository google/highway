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
"""Extracts the gemma4_* files from the Gemma 4 E2B-it safetensors checkpoint.

Each output is the largest run of whole rows <= 128 KiB (at least 1 row) from
the middle of one BF16 tensor (first row = (rows - n) // 2), copied
unmodified. Only the safetensors header and the selected byte ranges are read,
so memory use is small regardless of the checkpoint size.

Python 3 standard library only. The weights are licensed under Apache-2.0, see
README.md.

Usage: gen_gemma.py SAFETENSORS_PATH [OUT_DIR] [--sha256]
  SAFETENSORS_PATH is the checkpoint `model.safetensors` of Gemma 4 E2B-it
  (Kaggle: google/gemma-4, variation transformers/gemma-4-e2b-it, version 1).
  OUT_DIR defaults to the parent of the directory containing this script.
  --sha256 also prints the SHA-256 of the whole checkpoint (streamed).
"""

import hashlib
import json
import os
import struct
import sys

TARGET_BYTES = 128 * 1024
CHUNK_BYTES = 1 << 20  # bound on the size of each read
MAX_HEADER_BYTES = 100 << 20
MAX_PIECE_BYTES = 1 << 20  # bounds memory if a single row is huge
DTYPE_BYTES = {"BF16": 2}

# Output name -> tensor name.
PIECES = {
    "gemma4_e2b_it_embed_tokens.bf16": (
        "model.language_model.embed_tokens.weight"
    ),
    "gemma4_e2b_it_embed_ple.bf16": (
        "model.language_model.embed_tokens_per_layer.weight"
    ),
    "gemma4_e2b_it_attn_q_l0.bf16": (
        "model.language_model.layers.0.self_attn.q_proj.weight"
    ),
    "gemma4_e2b_it_mlp_gate_l7.bf16": (
        "model.language_model.layers.7.mlp.gate_proj.weight"
    ),
    "gemma4_e2b_it_mlp_down_l25.bf16": (
        "model.language_model.layers.25.mlp.down_proj.weight"
    ),
    "gemma4_e2b_it_attn_o_l29.bf16": (
        "model.language_model.layers.29.self_attn.o_proj.weight"
    ),
}


def fail(msg):
  sys.exit("gen_gemma.py: " + msg)


def read_header(f, file_size):
  """Returns (tensor dict, offset of the data region) after validation."""
  raw = f.read(8)
  if len(raw) != 8:
    fail("file too short")
  (n,) = struct.unpack("<Q", raw)
  if n < 2 or n > MAX_HEADER_BYTES or 8 + n > file_size:
    fail("implausible header length %d" % n)
  header = json.loads(f.read(n).decode("utf-8"))
  if not isinstance(header, dict):
    fail("header is not a JSON object")
  data_start = 8 + n
  data_size = file_size - data_start
  tensors = {}
  for name, info in header.items():
    if name == "__metadata__":
      continue
    if not isinstance(info, dict):
      fail("bad entry for " + name)
    shape = info.get("shape")
    offsets = info.get("data_offsets")
    if not isinstance(shape, list) or not isinstance(offsets, list):
      fail("bad shape/offsets for " + name)
    if len(offsets) != 2:
      fail("bad offsets for " + name)
    # bool is a subclass of int; reject it explicitly.
    if not all(
        isinstance(x, int) and not isinstance(x, bool) and x >= 0
        for x in shape + offsets
    ):
      fail("bad shape/offsets for " + name)
    if 0 in shape:
      fail("zero dimension in " + name)
    begin, end = offsets
    if not begin <= end <= data_size:
      fail("offsets of %s outside the data region" % name)
    numel = 1
    for d in shape:
      numel *= d
    elem = DTYPE_BYTES.get(info["dtype"])
    if elem is not None and end - begin != numel * elem:
      fail("size of %s does not match its shape" % name)
    tensors[name] = (info["dtype"], shape, begin, end)
  return tensors, data_start


def read_range(f, offset, size):
  """Reads `size` bytes at `offset` in chunks of at most CHUNK_BYTES."""
  f.seek(offset)
  out = bytearray()
  while len(out) < size:
    chunk = f.read(min(CHUNK_BYTES, size - len(out)))
    if not chunk:
      fail("unexpected end of file")
    out += chunk
  return bytes(out)


def piece(f, tensors, data_start, tensor_name):
  """Returns (bytes, description) of whole rows from the middle of a tensor."""
  if tensor_name not in tensors:
    fail("tensor not found: " + tensor_name)
  dtype, shape, begin, end = tensors[tensor_name]
  if dtype != "BF16":
    fail("%s has dtype %s, expected BF16" % (tensor_name, dtype))
  if len(shape) < 2:
    fail("%s is not a matrix" % tensor_name)
  rows = shape[0]
  if rows <= 0 or end <= begin:
    fail("%s is empty" % tensor_name)
  row_bytes = (end - begin) // rows
  if row_bytes <= 0:
    fail("%s has empty rows" % tensor_name)
  num_rows = max(1, TARGET_BYTES // row_bytes)
  if num_rows > rows:
    fail("%s is too small" % tensor_name)
  if num_rows * row_bytes > MAX_PIECE_BYTES:
    fail("rows of %s are too large (%d bytes)" % (tensor_name, row_bytes))
  first_row = (rows - num_rows) // 2
  offset = data_start + begin + first_row * row_bytes
  data = read_range(f, offset, num_rows * row_bytes)
  desc = "%s %s rows %d..%d file offset %d" % (
      tensor_name,
      shape,
      first_row,
      first_row + num_rows - 1,
      offset,
  )
  return data, desc


def file_sha256(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    while True:
      chunk = f.read(8 << 20)
      if not chunk:
        return h.hexdigest()
      h.update(chunk)


def main():
  args = [a for a in sys.argv[1:] if a != "--sha256"]
  if not args:
    sys.exit(__doc__)
  path = args[0]
  here = os.path.dirname(os.path.abspath(__file__))
  out_dir = args[1] if len(args) > 1 else os.path.dirname(here)
  file_size = os.path.getsize(path)
  os.makedirs(out_dir, exist_ok=True)
  with open(path, "rb") as f:
    tensors, data_start = read_header(f, file_size)
    for name in sorted(PIECES):
      data, desc = piece(f, tensors, data_start, PIECES[name])
      with open(os.path.join(out_dir, name), "wb") as out:
        out.write(data)
      print("%-34s %7d  %s" % (name, len(data), desc))
  if "--sha256" in sys.argv[1:]:
    print("sha256 %s" % file_sha256(path))


if __name__ == "__main__":
  main()
