# Numeric test data: provenance

The parent directory (`numeric/`) holds binary and structured inputs for
benchmarking compressors beyond English ASCII: integers, floats, records,
images, audio, model weights (BF16 and INT4), executables (x86-64, arm64,
WebAssembly), DNA, base64, hex dumps, multilingual UTF-8, JSON, CSV, SQLite and
string table. They complement the baseline files in `testdata/`. Raw numeric
files have no headers and little-endian multi-byte values. Most files are
128-910 KiB, so that many data types fit into about 20.5 MB.

This `provenance/` subdirectory holds the generator scripts, this README
(sources, licenses and derivation of each file) and `SHA256SUMS` (of the data
files). It is not test data. The Bazel filegroup `testdata_numeric` contains
only the data files. Benchmarks that walk `testdata/` recursively skip
directories named `provenance`.

## Licenses

Every data file is either our own synthetic data (same license as Highway:
Apache-2.0 or BSD-3-Clause, see the root Highway `LICENSE`), or third-party data
that imposes no obligations beyond that: public domain or Apache-2.0 (and, for
the E. coli genome, NCBI data on which NCBI places no restrictions). For each
third-party file, the statement that covers the data itself, and where it
appears, is listed below; the root Highway `LICENSE` also records these licenses
for the files in `numeric/`.

## Regenerating

The scripts are Python 3, standard library only (`gen_downloaded.py` also uses
the `ffmpeg` binary to decode FLAC). They are deterministic and by default write
into `numeric/`. To check the results, run `sha256sum -c provenance/SHA256SUMS`
in `numeric/`. Some synthetic files use `random.gauss`, which calls the C math
library; in principle, a math library with different rounding could change those
files.

*   `python3 gen_synthetic.py` writes the `synth_*` and `mix_*` files. The
    `mix_*` files also read `testdata/silesia_dickens.txt`.
*   `python3 gen_extracted.py --seattle=PATH --sf=PATH --talking=PATH` writes
    the files extracted from data in open-source repositories. Each flag names
    one input file; the repository and path are listed below for each file.
*   `python3 gen_downloaded.py DOWNLOAD_DIR` downloads the listed files if they
    are missing (in total about 115 MB), verifies their SHA-256 and extracts the
    `ndbc*`, `coos_bay*`, `nasa_artemis*.i16`, `usab_army_song*.s24`,
    `sqldiff*`, `sqlite3_wasm*`, `ecoli*`, `trout*`, `utf8_*`, `json_*`,
    `qwen25_*`, `noaa_stormevents*`, `sqlite_noaa*` and `noaa_2023.sst`
    files.
*   `python3 gen_gemma.py SAFETENSORS_PATH` extracts the `gemma4_*` pieces from
    the Gemma 4 E2B-it checkpoint (see below). It parses only the safetensors
    header and reads only the selected byte ranges; on the 10 GB checkpoint it
    takes about 1.3 s and 19 MB peak memory.
*   `python3 gen_derived.py` (run last) derives the 8-bit audio, base64 and hex
    dump files from other files in `numeric/`.

## Synthetic data (`gen_synthetic.py`)

License: same as Highway. Each file has its own `random.Random` seed (in
parentheses), except that the four `user_synth` files share one
`random.Random(1)` and are generated in the listed order. The `mix_*` files also
contain Dickens text from `testdata/silesia_dickens.txt` (Silesia corpus; public
domain text).

<!-- mdformat off(keep single-line GFM table rows) -->

| File | Size | Type and layout | Function (seed) | Description |
| --- | ---: | --- | --- | --- |
| `synth_weights.f32` | 262144 | f32 | `f32_weights` (11) | Gaussian, std 0.02 (like freshly initialized NN weights) |
| `synth_walk.f64` | 262144 | f64 | `f64_walk` (12) | random walk from 100.0 with Gaussian steps of std 0.01 |
| `synth_snowflake.u64` | 262144 | u64 | `u64_snowflake` (13) | Snowflake-like ids: ms timestamp << 22, node << 12, sequence |
| `synth_rgb24_384x256.rgb` | 294912 | u8 RGB interleaved, 384x256, row-major | `rgb24_synth` (14) | gradients, soft blobs, Gaussian noise |
| `synth_records24.bin` | 393216 | 16384 records of 24 bytes: u64 id, i32 count, f32 price, 8 flag bytes | `records24` (15) | increasing ids, exponential counts, log-normal prices rounded to cents; 15% of rows repeat a recent row |
| `synth_matrix_reprows_256x256.f32` | 262144 | f32 matrix 256x256, row-major | `f32_matrix_reprows` (16) | N(0, 1); 30% of rows copy an earlier row |
| `synth_ids_runs.u64` | 262144 | u64 | `u64_ids_runs` (17) | increasing ids with gaps 1..299; 10% of steps re-insert a run of 4..63 earlier ids |
| `synth_stereo_44k.i16` | 262144 | i16 PCM, 2 channels interleaved (L, R), 44.1 kHz | `audio_stereo` (18) | three correlated tones per channel, amplitude modulation, noise |
| `synth_ts_ns.u64` | 524288 | u64 | `user_synth` (1, shared, 1st) | ns timestamps from 1.7e18, period 1 ms with jitter of +-5 us |
| `synth_offsets.u32` | 524288 | u32 | `user_synth` (1, shared, 2nd) | increasing offsets/row ids from 100000 with gaps 1..40 |
| `synth_sensor.f32` | 524288 | f32 | `user_synth` (1, shared, 3rd) | 20 + 5 sin(i / 500) + Gaussian noise of std 0.01 |
| `synth_walk.i16` | 524288 | i16 | `user_synth` (1, shared, 4th) | random walk from 0 with steps -30..30, clamped |
| `mix_f32_text_128k.bin` | 524288 | 2 x (128 KiB f32 + 128 KiB text) | `mixed` (1001) | Gaussian f32 as in `synth_weights.f32`, alternating with Dickens text from offset 0 |
| `mix_f32_text_i16_64k.bin` | 393216 | 2 x (64 KiB f32 + 64 KiB text + 64 KiB i16 mono audio) | `mixed` (1002) | Dickens text from offset 1 MiB; tones and noise at 44.1 kHz |

<!-- mdformat on -->

## Data from open-source repositories (`gen_extracted.py`)

### `noaa_temps_2010_hourly.rec` (210216 bytes)

*   Type: 8759 records of 24 bytes: u64 seconds since 1970-01-01 (the local time
    stamps of the input, converted as if they were UTC; one hour is missing at
    the DST switch), then f64 Seattle and f64 San Francisco hourly temperature
    in deg F.
*   Source: vega_datasets v0.9 (https://github.com/jakevdp/vega_datasets), files
    `vega_datasets/_data/seattle-temps.csv` and
    `vega_datasets/_data/sf-temps.csv` (flags `--seattle`, `--sf`).
*   Derivation: the two CSV files joined on time, sorted by time.
*   License: public domain (U.S. Government work). The dataset descriptions in
    `vega_datasets/dataset_info.json` state: "The dataset is drawn from
    public-domain NOAA data <https://www.weather.gov/disclaimer>". That NWS
    disclaimer states: "The information on National Weather Service (NWS) Web
    pages are in the public domain, unless specifically noted otherwise".

### `sonic_talking_44k_mono.i16` (524288 bytes)

*   Type: i16 PCM, mono, 44.1 kHz (5.9 s of speech).
*   Source: Sonic (https://github.com/waywardgeek/sonic), file
    `samples/talking.wav` (flag `--talking`).
*   Derivation: the first 524288 bytes of sample data (WAV header removed).
*   License: public domain. The `samples/README` next to the file states: "All
    sound sampels are in the public domain." It describes talking.wav as a
    recording of the Sonic author's father.

## Downloaded data (`gen_downloaded.py`)

### `ndbc46026_2023_rows.rec` (262080 bytes) and `ndbc46026_2023_cols.f32` (262132 bytes)

*   Type: `ndbc46026_2023_rows.rec` holds the first 3640 observations (10-minute
    intervals) as 72-byte records: u64 seconds since 1970-01-01 UTC, then WDIR,
    WSPD, GST, WVHT, DPD, APD, PRES, WTMP as f64. `ndbc46026_2023_cols.f32`
    holds the following 5041 observations, with all 13 value columns (WDIR WSPD
    GST WVHT DPD APD MWD PRES ATMP WTMP DEWP VIS TIDE) as f32, column-major.
    Values are decimal numbers with 0-2 fractional digits. Missing values are
    the NDBC sentinels (99, 999, 9999).
*   Source: NOAA National Data Buoy Center, station 46026 (San Francisco),
    standard meteorological data 2023:
    https://www.ndbc.noaa.gov/data/historical/stdmet/46026h2023.txt.gz (SHA-256
    26b955b6d1b5df9606db3b4ca885f169b55281d2530b405f162db96521fa3518).
*   Derivation: the text table is parsed as described above.
*   License: public domain (U.S. Government work). The station page
    https://www.ndbc.noaa.gov/station_page.php?station=46026 states "Owned and
    maintained by National Data Buoy Center", which is part of the NOAA National
    Weather Service. The NWS disclaimer https://www.weather.gov/disclaimer
    states: "The information on National Weather Service (NWS) Web pages are in
    the public domain, unless specifically noted otherwise".

### `coos_bay_512x512.u8` and `coos_bay_deconv_512x64.f64` (262144 bytes each)

*   Type: `coos_bay_512x512.u8` is an 8-bit grayscale photo crop, 512x512,
    row-major. `coos_bay_deconv_512x64.f64` is an f64 image of 512 columns x 64
    rows, row-major.
*   Source: "Coos Bay Bridge in 1938" (renamed Conde McCullough Memorial
    Bridge), photographed by George A. Grant, U.S. Department of the Interior,
    National Park Service (National Archives ARC 520141, Local ID 79-OC-41).
    *   License page (Wikimedia Commons file page):
        https://commons.wikimedia.org/wiki/File:COOS_BAY_BRIDGE_-_NARA_-_520141.tif
    *   Download URL (the original upload linked from that page):
        https://upload.wikimedia.org/wikipedia/commons/a/a4/COOS_BAY_BRIDGE_-_NARA_-_520141.tif
    *   Uncompressed 8-bit grayscale TIFF, 3000x2159, 6477282 bytes, SHA-256
        89fea0a4b086421b472342942b71cf639c639b811fbfc85532758d683afc8c30 (the
        SHA-1 matches the one listed by Commons).
*   Derivation: `coos_bay_512x512.u8` is the center 512x512 crop (x=1244..1755,
    y=823..1334) decoded by our own TIFF parser (checked against ffmpeg).
    `coos_bay_deconv_512x64.f64` is computed by our own code (`deconvolve` in
    `gen_downloaded.py`): rows 208..303 of the crop are scaled to [0, 1],
    blurred with a 5x5 box filter, perturbed with uniform noise and deconvolved
    with 5 Richardson-Lucy iterations; rows 224..287 are kept.
*   License: public domain (U.S. Government work). The license section of the
    file page is `{{PD-USGov-Interior-NPS}}` (work of a National Park Service
    employee taken as part of official duties). Our derived f64 image has the
    same status.

### `nasa_artemis_48k_mono.i16` (524288 bytes)

*   Type: i16 PCM, mono, 48 kHz (5.5 s of English speech).
*   Source: NASA Artemis Outreach voiceover recording of Kathy Lueders
    (`LINE 11_KATHY L.wav`, 2020-12-08, NASA External Communications).
    *   License page (Wikimedia Commons file page):
        https://commons.wikimedia.org/wiki/File:LINE_11_KATHY_L_(756615028320).wav
    *   Download URL (the original upload linked from that page):
        https://upload.wikimedia.org/wikipedia/commons/1/11/LINE_11_KATHY_L_%28756615028320%29.wav
    *   PCM WAV, 2 identical channels (dual-mono), 48 kHz, 24 bit, 11.21 s,
        3248590 bytes, SHA-256
        6a571c981830fd68c2fcdd5ce51c9d50c27b76bf935ccf351d2d2296227ca9fb (the
        SHA-1 matches the one listed by Commons).
*   Derivation: read with Python's `wave` module; frames 91200..353343 (starting
    at 1.9 s), verifying L == R on every frame and taking the top 16 bits of
    each signed 24-bit sample (matches ffmpeg `pan=mono|c0=c0` `pcm_s16le` byte
    for byte). SHA-256 of the excerpt:
    483c1116944e14a127f1d046d0649826d4375a3406a4608a6f0036c4e297d81a.
*   License: public domain (U.S. Government work). The license section of the
    file page is `{{PD-USGov-NASA}}`.

### `usab_army_song_96k_stereo.s24` (576000 bytes)

*   Type: signed 24-bit PCM (3 bytes per sample), 2 channels interleaved (L, R),
    96 kHz, 1.0 s of stereo concert band and chorus.
*   Source: "The Army Goes Rolling Along" (Disc 2, Side 1, Track 1, 3:02),
    performed and recorded by the United States Army Band and Chorus (Military
    District of Washington, U.S. Army; sleeve marked "STEREO", "NOT FOR
    SALE/PUBLIC SERVICE").
    *   Provenance page (Internet Archive item with scanned sleeve and labels):
        https://archive.org/details/lp_unitec-states-army-band_none
    *   Download URL (the 96 kHz / 24-bit FLAC of Disc 2, Side 1):
        https://archive.org/download/lp_unitec-states-army-band_none/disc2/lp_unitec-states-army-band_none_disc2side1.flac
    *   FLAC, 2 channels, 96 kHz, 24 bit, 339962372 bytes (Archive.org SHA-1
        7ee3311696055d58afd1115bc38b898f59888b39). `gen_downloaded.py` fetches
        only the first 20 MiB via HTTP Range (`bytes=0-20971519`, SHA-256
        c66e30624e1b15739ab3476d98c49852db64d18107c08003de0f00293329f2fd).
*   Derivation: decoded with ffmpeg (`-t 58`) to s24le; frames 5376000..5471999
    (starting at 56.0 s, inside Track 1). SHA-256 of the excerpt:
    00a10dde722cec20fbddfbf187242ecc13e7a90b05a237d9f487cb4a3b5c4181.
*   License: public domain. The recording was prepared by active-duty U.S. Army
    personnel (U.S. Army Band and Chorus, Military District of Washington) as
    part of official duties (17 U.S.C. 105). The music is by Edmund L. Gruber
    (1908, public domain; Gruber d. 1941) with official Army lyrics/adaptation
    by Harold W. Arberg (1956, written in his official capacity as U.S. Army
    Music Advisor, 17 U.S.C. 105).

### `sqldiff_x86_64_elf_tail768k.bin` (786432 bytes) and `sqldiff_arm64_macho_512k.bin` (524288 bytes)

*   Type: contiguous excerpts of an executable (machine code and data).
    `sqldiff_x86_64_elf_tail768k.bin` is the last 768 KiB of the x86-64 ELF
    file: the end of `.text`, then `.rodata`, `.eh_frame`, `.data` and the
    section headers. `sqldiff_arm64_macho_512k.bin` is file bytes
    0x118000..0x197fff of the arm64 Mach-O file: the end of `__text`, then
    `__stubs`, `__const`, `__cstring`, `__unwind_info` and the `__DATA_CONST`
    and `__DATA` segments.
*   Source: `sqldiff` from the precompiled SQLite 3.54.1 tools, download page
    https://sqlite.org/download.html:
    *   https://sqlite.org/2026/sqlite-tools-linux-x64-3540100.zip (SHA-256
        a21062b333c7d66d7d8c42054c0fab1c1899729185289ad14bd4f25f9f576d14)
    *   https://sqlite.org/2026/sqlite-tools-osx-arm64-3540100.zip (SHA-256
        f5ba6f9c08bcb3b7220dea07238cd3de88b936cf5b956d7fe458bf2ff0782db6)
    *   The SHA3-256 values listed on the download page match.
*   Derivation: `sqldiff` is read from each zip file and sliced as described.
    Both executables link the C library dynamically (ELF: only `libc.so.6` and
    `libm.so.6`); `sqldiff` is used rather than the `sqlite3` shell, which
    contains the linenoise line editor (BSD-2-Clause).
*   License: public domain. https://sqlite.org/copyright.html, linked as
    "License" from the download page, states: "All of the code and documentation
    in SQLite has been dedicated to the public domain by the authors." The ELF
    excerpt also contains the few bytes of compiler/C library startup code
    (`.fini`) that every dynamically linked program contains.

### `ecoli_k12_fasta_9600lines.txt` (777672 bytes), `ecoli_k12_2bit.bin` (192000 bytes), `ecoli_k12_cds_512k.fna` (523876 bytes) and `ecoli_k12_strains_rep.fna` (480221 bytes)

*   Type:
    *   `ecoli_k12_fasta_9600lines.txt`: single-record FASTA text: the MG1655
        header line and the first 9600 sequence lines (80 bases of ACGT per
        line, LF-terminated) as distributed.
    *   `ecoli_k12_2bit.bin`: the same 768000 bases packed 4 per byte, first
        base in the most significant bits, A=0 C=1 G=2 T=3.
    *   `ecoli_k12_cds_512k.fna`: multi-record FASTA of the first 451 complete
        MG1655 coding sequence (CDS) records fitting within 512 KiB (80 bases
        per line as distributed; 80.4% ACGT, 18.5% header metadata).
    *   `ecoli_k12_strains_rep.fna`: repetitive 3-strain multi-record
        single-line FASTA concatenating homologous 160000-base slices (lines
        6251..8250, genomic coordinates 500000..659999) of E. coli K-12
        substrains MG1655, W3110 and DH10B (real SNPs and non-mod-4 indels).
*   Source: Escherichia coli K-12 complete genomes and CDS annotations, NCBI
    RefSeq:
    *   MG1655 genome (NC_000913.3, assembly GCF_000005845.2):
        https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_genomic.fna.gz
        (SHA-256
        a96d3cfa58c88d477013c768f90a11d2386d42a70d566abfb6d9013dcbd24255).
    *   MG1655 CDS (NC_000913.3, assembly GCF_000005845.2):
        https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_cds_from_genomic.fna.gz
        (SHA-256
        8b7b48b7b905313082141db4b77807b7aafebca7a5c40bbd42832baacd1cfd9b).
    *   W3110 genome (NC_007779.1, assembly GCF_000010245.2):
        https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/010/245/GCF_000010245.2_ASM1024v1/GCF_000010245.2_ASM1024v1_genomic.fna.gz
        (SHA-256
        3406446fee02bd947de0c3d834814c4450c3522ea796bbf3c1655b961969b14e).
    *   DH10B genome (NC_010473.1, assembly GCF_000019425.1):
        https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/019/425/GCF_000019425.1_ASM1942v1/GCF_000019425.1_ASM1942v1_genomic.fna.gz
        (SHA-256
        f7fd19d29863434153e1a39516bf1f9ed46ce81bdfb796208b52b5ea6d27c3e7).
*   Derivation: decompressed and sliced/packed as described.
*   License: the NCBI policies page
    https://www.ncbi.nlm.nih.gov/home/about/policies/ states: "NCBI itself
    places no restrictions on the use or distribution of the data contained
    therein." The RefSeq records carry no restriction notice. (Note: this is a
    no-restrictions statement rather than an explicit public-domain dedication;
    the sequences themselves are factual data.)

### `trout_327x327.rgba` (427716 bytes)

*   Type: 8-bit RGBA, interleaved (R, G, B, A), 327x327, row-major: a photo
    cut-out of a fish with a soft shadow; alpha uses all 256 values (54% fully
    transparent, 32% opaque).
*   Source: Wikimedia Commons file page
    https://commons.wikimedia.org/wiki/File:Rainbow_trout_transparent.png (by
    Isarra, 2012). Download (original upload):
    https://upload.wikimedia.org/wikipedia/commons/1/16/Rainbow_trout_transparent.png
    (PNG, 117327 bytes, SHA-256
    69f1e39d46279c6cd1b4c79088ea72696df8cf7139cce09e0255e1a82c23668a; the SHA-1
    matches the one listed by Commons).
*   Derivation: the PNG is decoded by our own code (checked against ffmpeg).
*   License: public domain. The file page's permission field is `{{PD-self}}`.
    It is derived from https://commons.wikimedia.org/wiki/File:RainbowTrout.jpg
    by Ken Hammond, USDA Agricultural Research Service (`{{PD-USGov-USDA}}`).

### `utf8_zh_oasst.txt`, `utf8_ja_oasst.txt`, `utf8_th_oasst.txt`, `utf8_ru_oasst.txt` and `utf8_fr_oasst.txt`

*   Type: UTF-8 conversational prose spanning five UTF-8 byte-length regimes
    (all files also include 4-byte UTF-8 code points to exercise UTF-16
    surrogate pairs):
    *   `utf8_zh_oasst.txt` (393090 bytes): Chinese, 91.9% 3-byte CJK ideographs
        (wide UTF-16 high byte range), UTF-16/UTF-8 raw ratio 0.775.
    *   `utf8_ja_oasst.txt` (176848 bytes): Japanese, 95.7% 3-byte Kana
        (`U+30xx`) and Kanji, UTF-16/UTF-8 raw ratio 0.724.
    *   `utf8_th_oasst.txt` (262074 bytes): Thai, 96.9% 3-byte single-block
        script (`U+0E00..U+0E7F`, constant UTF-16 high byte `0x0E`),
        UTF-16/UTF-8 raw ratio 0.708.
    *   `utf8_ru_oasst.txt` (392644 bytes): Russian, 86.8% 2-byte Cyrillic
        (`U+04xx`) plus ASCII spaces/punctuation, UTF-16/UTF-8 raw ratio 1.131.
    *   `utf8_fr_oasst.txt` (261169 bytes): French, 94.7% 1-byte ASCII plus 5.0%
        2-byte accented Latin (negative control for UTF-8 -> UTF-16),
        UTF-16/UTF-8 raw ratio 1.947.
*   Source: OpenAssistant Conversations Release 2 (OASST2),
    https://huggingface.co/datasets/OpenAssistant/oasst2 (pinned commit
    `179dd21fc55192153d94adb0e0ce8f69e222bf75`), file
    `2023-11-05_oasst2_ready.messages.jsonl.gz` (54301900 bytes, SHA-256
    a9f240c4c77aa1378364f70d37e753c07ba284e247b019d700e1947a0e5da751).
*   Derivation: human-written (`synthetic == false`), non-deleted, reviewed
    messages filtered for low detoxify/moderation scores and concatenated with
    blank lines up to 256 KiB (`ja`, `th`, `fr`) or 384 KiB (`zh`, `ru`).
*   License: Apache-2.0 (`license: apache-2.0` in the dataset card and
    https://github.com/LAION-AI/Open-Assistant/blob/main/LICENSE).

### `utf8_ja_httpd.html` (266933 bytes)

*   Type: UTF-8 HTML documentation mixing 63.1% 1-byte ASCII HTML markup with
    36.9% 3-byte Japanese text (UTF-16/UTF-8 raw ratio 1.508; tests transform
    gating and hybrid handling on mixed ASCII/CJK web content).
*   Source: Apache HTTP Server (`https://github.com/apache/httpd`, pinned commit
    `e5d9341b13e3b86a79193581cc69cdaabf368af3`), file
    `docs/manual/mod/core.html.ja.utf8` (SHA-256
    bca3e23194700d17ae8a0bab03b8dfb3542c759c1b4244b7a7ec38fd87c6733b).
*   Derivation: copied unmodified.
*   License: Apache-2.0 (`https://github.com/apache/httpd/blob/trunk/LICENSE`
    and the Apache-2.0 footer in the file itself).

### `sqlite3_wasm_355.wasm` (909791 bytes)

*   Type: complete WebAssembly v1 binary (798716 bytes LEB128 `code` section,
    98448 bytes `data` section, plus type/import/function/export/element
    sections).
*   Source: official SQLite 3.55.0 WebAssembly release,
    https://sqlite.org/2026/sqlite-wasm-3550000.zip (SHA-256
    99398802a12d3c80c3383f032714b4a9e98c4dddecfd0adaefbe4d2bc0e8febf), file
    `sqlite-wasm-3550000/jswasm/sqlite3.wasm`.
*   Derivation: extracted unmodified from the zip archive.
*   License: public domain (https://sqlite.org/copyright.html).

### `qwen25_7b_gptq_attn_q_l0.i4` and `qwen25_7b_gptq_mlp_down_l0.i4` (262144 bytes each)

*   Type: 4-bit nibble-packed quantized LLM weights (GPTQ `I32`, 8 weights per
    32-bit word): `attn_q_l0` is smooth Gaussian around zero/8 (3.47
    bits/nibble), `mlp_down_l0` is sharply peaked with 31.7% zeros at nibble 8
    (3.19 bits/nibble).
*   Source: `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` (pinned commit
    `e9c932ac1893a49ae0fc497ad6e1e86e2e39af20`), file
    `model-00001-of-00002.safetensors`:
    *   `model.layers.0.self_attn.q_proj.qweight` (`I32` [448, 3584]), byte
        range `113351848..113613991`.
    *   `model.layers.0.mlp.down_proj.qweight` (`I32` [2368, 3584]), byte range
        `17006760..17268903`.
*   Derivation: center 256 KiB slice of each tensor fetched via HTTP Range.
*   License: Apache-2.0
    (`https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4/blob/main/LICENSE`).

### `json_k8s_flowcontrol_v1.json` (250228 bytes) and `json_oasst2_trees.jsonl` (381653 bytes)

*   Type: structured/nested JSON in two forms:
    *   `json_k8s_flowcontrol_v1.json`: pretty-printed deeply nested OpenAPI v3
        JSON schema (depth 9).
    *   `json_oasst2_trees.jsonl`: 23 compact single-line nested conversation
        trees (depth 14) with hex UUIDs, ISO timestamps, float score dicts and
        recursive `replies[]` arrays.
*   Source:
    *   Kubernetes (`https://github.com/kubernetes/kubernetes`, pinned commit
        `1713caffe1c7b5c1a8c96d96864bafd21663cb15`), file
        `api/openapi-spec/v3/apis__flowcontrol.apiserver.k8s.io__v1_openapi.json`
        (SHA-256
        6593ab7e97e88c5d57c39a469fd4db8df708cb3316e01654b86e44d0ba8c14eb).
    *   OpenAssistant OASST2
        (`https://huggingface.co/datasets/OpenAssistant/oasst2`, pinned commit
        `179dd21fc55192153d94adb0e0ce8f69e222bf75`), first 512 KiB of
        `2023-11-05_oasst2_ready.trees.jsonl.gz` (SHA-256
        68c60eadafd81c051d2025fe05be714a6e42b8885cde250f881d699fa23dce57).
*   Derivation: Kubernetes JSON copied unmodified; OASST2 trees decompressed and
    sliced to complete JSON lines <= 384 KiB (excluding lines referencing
    external licenses or Wikipedia).
*   License: Apache-2.0
    (`https://github.com/kubernetes/kubernetes/blob/master/LICENSE` and
    OpenAssistant OASST2 `license: apache-2.0`).

### `noaa_stormevents_2023.csv` (653799 bytes), `noaa_2023.sst` (594081 bytes) and `sqlite_noaa_2023.db` (561152 bytes)

*   Type:
    *   `noaa_stormevents_2023.csv`: 908 complete CSV rows x 51 mixed columns
        (timestamps, IDs, FIPS codes, floats, categoricals, narratives).
    *   `noaa_2023.sst`: uncompressed (`kNoCompression`) LevelDB/RocksDB v1
        string table (4 KiB data blocks, 4999 sorted prefix-coded
        `InternalKey`s, restart interval 16, masked CRC32C trailers, index
        block, 48-byte footer).
    *   `sqlite_noaa_2023.db`: SQLite 3 database (137 x 4 KiB B-tree pages:
        `storm_events` 849 rows, `buoy_obs` 2800 rows, plus 3 secondary B-tree
        indexes). Exact SQLite page bytes can vary slightly across `libsqlite3`
        versions.
*   Source: NOAA NCEI Storm Events 2023,
    https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/StormEvents_details-ftp_v1.0_d2023_c20261119.csv.gz
    (16415689 bytes, SHA-256
    731b7c9e73900a815f0352f65c469903976f1c971614963eb5cd37196d0b47a4), plus NOAA
    NDBC `46026h2023.txt.gz` above.
*   Derivation: CSV sliced to <= 640 KiB of complete records; string table built
    from 2599 storm-event JSON entries + 2400 binary buoy entries; SQLite DB
    built with Python's `sqlite3`.
*   License: public domain (U.S. Government work, NOAA/NCEI/NWS,
    https://www.weather.gov/disclaimer).

## Derived data (`gen_derived.py`)

These files are re-encodings of other files in `numeric/` and have their
licenses.

<!-- mdformat off(keep single-line GFM table rows) -->

| File | Size | Type | Input | Derivation |
| --- | ---: | --- | --- | --- |
| `nasa_artemis_48k_mono.mulaw` | 262144 | G.711 mu-law, 8 bit, mono, 48 kHz | `nasa_artemis_48k_mono.i16` (public domain) | Sun reference g711.c algorithm (14-bit input); differs from ffmpeg's encoder by one code at some segment boundaries |
| `usab_army_song_96k_stereo.u8` | 192000 | unsigned 8-bit PCM, 2 channels interleaved, 96 kHz | `usab_army_song_96k_stereo.s24` (public domain) | top 8 bits of each signed 24-bit sample, plus 128 |
| `gemma4_e2b_it_attn_o_l29.b64mime` | 177064 | base64 text, 76-character lines ending in LF | `gemma4_e2b_it_attn_o_l29.bf16` (Apache-2.0) | `base64.encodebytes` |
| `synth_records24.b64` | 524288 | base64 text, no line breaks | `synth_records24.bin` (Highway) | `base64.b64encode` |
| `sqlite_noaa_2023.hex` | 533027 | lowercase hex text, 60 digits per line ending in LF (`xxd -p` layout) | `sqlite_noaa_2023.db` first 256 KiB (public domain) | `.hex()` wrapped at 60 |
| `usab_army_song_s24.hex` | 532480 | uppercase hex text, 64 digits per line ending in LF | `usab_army_song_96k_stereo.s24` first 256 KiB (public domain) | `.hex().upper()` wrapped at 64 |

<!-- mdformat on -->

## Gemma 4 model weights (`gen_gemma.py`)

*   Source: Gemma 4 E2B-it, Kaggle model `google/gemma-4`, framework
    Transformers, variation `gemma-4-e2b-it`, version 1:
    https://www.kaggle.com/models/google/gemma-4/transformers/gemma-4-e2b-it/1
    (file `model.safetensors`, 10246621918 bytes, SHA-256
    2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550).
*   License: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0). The
    Kaggle model lists license "Apache 2.0" and links
    https://ai.google.dev/gemma/docs/gemma_4_license.
*   Derivation: each file is the largest run of whole rows <= 128 KiB (at least
    1 row) from the middle of one BF16 tensor (first row = (rows - n) // 2),
    copied unmodified (not widened). The script checks that each tensor is BF16.

<!-- mdformat off(keep single-line GFM table rows) -->

| File | Bytes | Tensor [shape] | Rows | Absolute file offset |
| --- | ---: | --- | --- | ---: |
| `gemma4_e2b_it_embed_tokens.bf16` | 129024 | `model.language_model.embed_tokens.weight` [262144, 1536] | 131051..131092 | 1019580696 |
| `gemma4_e2b_it_embed_ple.bf16` | 125440 | `model.language_model.embed_tokens_per_layer.weight` [262144, 8960] | 131068..131074 | 3771036952 |
| `gemma4_e2b_it_attn_q_l0.bf16` | 129024 | `model.language_model.layers.0.self_attn.q_proj.weight` [2048, 1536] | 1003..1044 | 6188290330 |
| `gemma4_e2b_it_mlp_gate_l7.bf16` | 129024 | `model.language_model.layers.7.mlp.gate_proj.weight` [6144, 1536] | 3051..3092 | 9681352026 |
| `gemma4_e2b_it_mlp_down_l25.bf16` | 122880 | `model.language_model.layers.25.mlp.down_proj.weight` [1536, 12288] | 765..769 | 8050050366 |
| `gemma4_e2b_it_attn_o_l29.bf16` | 131072 | `model.language_model.layers.29.self_attn.o_proj.weight` [1536, 4096] | 760..775 | 8669845830 |

<!-- mdformat on -->

Total: 55 data files, 20486362 bytes.
