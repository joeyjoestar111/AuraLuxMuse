# AuraLuxMuse

Official code for **AuraLuxMuse: Adaptive Fusion Modeling for Aesthetic Stage Lighting
Design with Music and Expert Guidance** (SIGGRAPH Asia 2026 Conference Papers).
The code base is called *LightMuse* internally.

[Project page](https://auraluxmuse.github.io/) ·
[Paper (ACM DL)](https://doi.org/10.1145/3829340.3842259) ·
[arXiv](https://arxiv.org/abs/2610.11792) ·
[MusiLux dataset](https://huggingface.co/datasets/JoeyyyD/MusiLux)

Junyu Deng, Jiale Cao, Mengtian Li\*, Zhongxia Ji, Ruhua Chen, Yiyi He, Guangnan Ye, Zuo Hu\*
(\* corresponding authors)

LightMuse turns a music track into a grandMA2 lighting program (Cue Sequence XML +
Timecode XML). It retrieves cues from a corpus of professional programs with
**LAMP (Lighting-Aligned Music Pretraining)**, a joint music/lighting embedding.
**PAMoE** steers the retrieval toward user preferences, and a **Metadata Predictor**
decides how many cues each part of the music needs. A **patching** stage
(supplementary Sec. D) then retargets the retrieved cues onto any stage, including
stages the model has never seen.

![Structure of LAMP](resources/LAMP.png)

## Contents

- [Repository layout](#repository-layout)
- [Environment](#environment)
- [Data](#data)
- [Pipeline](#pipeline)
  - [1. Preprocess raw XML](#1-preprocess-raw-xml-once)
  - [2. Train](#2-train)
  - [3. Inference + XML export](#3-inference--xml-export)
  - [4. Unseen-stage inference with patching](#4-unseen-stage-inference-with-patching)
- [Stage patching (Appendix D)](#stage-patching-appendix-d)
- [Validation](#validation)
- [Outputs](#outputs)
- [Known data issues](#known-data-issues)
- [Legacy](#legacy)
- [Citation](#citation)
- [License](#license)

## Repository layout

```
LightMuse/
├── preprocess.py           # raw XML -> time-aligned cue JSON
├── train_metadata.py       # trains the per-window cue density model (TCN/Transformer)
├── train_retrieval.py      # trains LAMP / LAMP+PAMoE / LAMP+SoftAlignment
├── infer.py                # inference: music -> retrieved cues (+ patching) -> cue/timecode JSON
├── patching.py             # stage patching: MVR/stage IO, cost matrix, Hungarian assignment, metrics
├── export_xml.py           # inference JSON -> grandMA2 XML
├── eval_patching.py        # patching validation: identity check, stress test, run metrics
├── run.sh                  # end-to-end infer + export using paper defaults
├── models/
│   ├── cue_predictor.py        # VGGish wrapper + auxiliary predictors
│   ├── timecode_predictor.py   # LAMP, LAMP_PAMoE, LAMP_SoftAlignment, baselines
│   ├── density.py              # TCN / Transformer per-window density models
│   └── metric.py               # FID helpers
├── utils/
│   ├── read_timecode.py        # timecode.xml  -> timecode/*.json
│   ├── read_sequence_cue.py    # cue_sequence.xml -> cue_sequence/*.json
│   ├── align_cue.py            # timecode + cue_sequence -> cue_aligned
│   ├── corpus.py               # cue corpus building/IO + LAMP encoding (inference)
│   ├── stage_profiles.py       # source-stage fixture profiles (capabilities + pseudo layout), stage MVR export
│   ├── density_decode.py       # overlap-add + NMS peak decoding (inference)
│   ├── xml_export.py           # JSON -> MA XML helpers
│   ├── audio_processing.py     # wav/mp3 -> mel spectrogram
│   ├── embedding.py            # lighting attribute/value embedding
│   ├── cue_tokenizer.py        # tokenization for generative baselines
│   └── get_cue_corpus.py       # legacy builder of data/cue_corpus.json (see Known data issues)
├── tests/
│   ├── test_patching.py        # unit tests for patching.py
│   └── verify_xml.py           # checks exported XML against a target stage
├── outputs/                # inference runs (<run_name>/{cue,timecode,cue_xml,timecode_xml,patch})
├── checkpoints/            # trained weights
├── data/                   # see "Data"
├── resources/              # figures
├── torchvggish/            # VGGish backbone (+ pretrained weights)
└── legacy/                 # retired scripts and comparison artifacts
```

## Environment

Tested with Python 3.10+, torch 2.9 (CUDA 12.8), scipy 1.14, numpy 2.2, librosa 0.10.

```
conda create -n auraluxmuse python=3.10 -y && conda activate auraluxmuse
pip install torch numpy scipy librosa tqdm pydub xgboost
```

Requirements: `torch`, `numpy`, `scipy` (>=1.4, `linear_sum_assignment`),
`librosa`, `tqdm`; `pydub` for audio loading and `xgboost` for `train_retrieval.py`.
Patching uses only the Python standard library, numpy and scipy.
Pick a GPU with `CUDA_VISIBLE_DEVICES=<id>`.

**VGGish backbone.** The audio encoder uses the PyTorch port of AudioSet VGGish.
Put it in `torchvggish/` (not tracked in this repository):

```
git clone https://github.com/tcvrick/audioset-vggish-tensorflow-to-pytorch torchvggish
# download pytorch_vggish.zip from that repository's Releases page, then:
unzip pytorch_vggish.zip -d torchvggish/     # -> torchvggish/pytorch_vggish.pth
```

## Data

The lighting data is released as the **MusiLux** dataset on Hugging Face
(CC BY-NC 4.0). Its layout matches `data/`:

```
pip install -U huggingface_hub
hf download JoeyyyD/MusiLux --repo-type dataset --local-dir data
python preprocess.py        # rebuilds data/cue_sequence/ from the raw XML
```

The public release contains the grandMA2 XML, the parsed and aligned JSON, the
train/val splits and the stage files. It does **not** contain the copyrighted music:
only four freely licensed test tracks are included. `metadata/songs.csv` in the
dataset lists each program's track; supply the audio yourself as
`data/{train,val,test}/audio/<name>.mp3|wav`. The derived files `cue_sequence/`,
`cue_corpus.json` and `corpus_cache/` are not uploaded: `preprocess.py` and
`infer.py` rebuild them.

```
data/
├── original_cue/*.xml          # grandMA2 Sequence exports (one file per show)
├── original_timecode/*.xml     # grandMA2 Timecode exports
├── cue_sequence/<show>_<i>.json  # parsed sequences (utils/read_sequence_cue.py)
├── timecode/<show>.json          # parsed timecodes (utils/read_timecode.py)
├── cue_aligned/<show>.json       # aligned output of preprocess.py
├── train/{audio,cue_aligned}     # training split (read by train_*.py)
├── val/{audio,cue_aligned}       # 8 validation programs (<show>_<genre> names)
├── test/audio                    # 6 unseen tracks: Classical Country Disco Folk Funk Jazz (audio only)
├── cue_corpus.json               # legacy corpus (84,854 entries, heavily duplicated, no provenance)
├── corpus_cache/full_corpus_v2.pkl  # de-duplicated, show-tagged corpus used by infer.py (auto-built)
├── stage_profiles/<show>.json    # per-source-stage fixture profiles (auto-built cache)
└── stages/<show>.{json,mvr}      # target-stage descriptions (utils/stage_profiles.py)
```

**Splits.** `train` and `val` contain audio plus aligned cues. `test` contains only
the six audio tracks: it has no reference lighting program and adds nothing to the
corpus. The test stage is `haoyang` (`data/stages/haoyang.mvr`).

**Retrieval corpus.** `utils/corpus.py:build_full_corpus` builds a corpus of every
lighting program in the dataset and caches it to `data/corpus_cache/full_corpus_v2.pkl`:

1. Every cue referenced by a timecode event (`timecode/` + `cue_sequence/`). The
   sequence file for each reference is resolved per reference (see Known data issues).
2. Every cue in `train/cue_aligned`, `val/cue_aligned` and `cue_aligned`. These
   cover programs that have no cue XML (e.g. `jueai`, `wangfei`).

Cues are de-duplicated by lighting content. Each item records the show it came from
and every other place it appears: `{'number', 'CueDatas', 'show', 'seq', 'source', 'aliases'}`.
The current corpus has **2,727 distinct cues from 44 shows**. Delete the cache to
rebuild it after the data changes.

## Pipeline

### 1. Preprocess raw XML (once)

```
python preprocess.py
```

Reads `data/original_timecode/*.xml` and `data/original_cue/*.xml`, writes
`data/timecode/`, `data/cue_sequence/`, and time-aligned control sequences to
`data/cue_aligned/*.json`. Override paths with `--original_timecode` /
`--original_cue` / `--cue_aligned_out`. `train_retrieval.py` reads
`data/train/cue_aligned`; copy or point the training data there.

### 2. Train

```
# Window-level cue density model -> checkpoints/metadata_density_tcn.pth
python train_metadata.py

# LAMP retrieval model (PAMoE + SoftAlignment recommended)
python train_retrieval.py --use_pamoe --use_softalign
# -> checkpoints/LAMP_PAMoE_SoftAlignment.pth
```

Inference reads its weights from `checkpoints/`. The pretrained checkpoints are not
public yet and will be released later; until then, train them with the two
commands above (about 1–1.5 h on one GPU, see below).

#### Training time

**Question: How long does the training of each component take overall?**

The training time is modest because the dataset is relatively small and
the VGGish audio features are extracted once at the beginning of each
training run. Under the default settings used in this repository
(`batch_size=128`, `epochs=500` for LAMP retrieval; `batch_size=64`,
`epochs=100` with early stopping for the TCN metadata model), the overall
training time is approximately:

| Component | Training setup | Overall time |
| --- | --- | --- |
| LAMP retrieval model | `python train_retrieval.py` or `python train_retrieval.py --use_softalign` | About 50-60 minutes for a 500-epoch run. Existing 500-epoch SoftAlignment logs are in the 40-80 minute range depending on run load, with a median around 56 minutes. |
| PAMoE | `python train_retrieval.py --use_pamoe --use_softalign` | PAMoE is trained jointly with LAMP, rather than as a separate stage. The full LAMP+PAMoE run remains around one hour, with only a small extra cost from the preference embedding, gating network, and expert MLPs. |
| Metadata Predictor (TCN) | `BACKBONE=tcn python train_metadata.py` | About 10-20 minutes for up to 100 epochs; early stopping can finish earlier. This stage is lighter than LAMP/PAMoE and is dominated by VGGish feature extraction and sliding-window construction. |

Overall, training the complete default pipeline - TCN Metadata Predictor
followed by the LAMP+PAMoE retrieval model - takes roughly 1.0-1.5 hours
on a single-GPU setup. Additional ablation sweeps, such as multiple
SoftAlignment lambda values, scale approximately linearly with the number
of retrieval runs.

### 3. Inference + XML export

Per audio file, `infer.py` runs:

```
wav/mp3 -> VGGish frames [T,128] -> Metadata Predictor (TCN, W=64, S=4) -> density lambda
       -> overlap-add + peak picking -> K query frames
       -> LAMP music embedding  vs  (PAMoE-modulated) corpus embeddings, cosine similarity
       -> top-1 cue per query frame -> cue/<song>.json + timecode/<song>.json
```

Run it with `run.sh` (single-show corpus, no patching):

```
bash run.sh                                   # show=haoyang, tag=softalign
SHOW=show9 TAG=softalign bash run.sh
```

Or call each step directly:

```
python infer.py --split test --use_softalign --alignment_type soft \
                --count_method ceil --nms_radius 0 --smooth_kernel 1 \
                --k_factor 2.5 --max_events 300 \
                --density_scale 1.5 --auto_scale_percentile 80
python export_xml.py --run_dir outputs/softalign_all_test --audio_dir data/test/audio
```

Main `infer.py` options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--split {train,val,test}` | – | read `data/<split>/audio` (or `--audio_path DIR`; default `data/test/audio`) |
| `--corpus_source {full,legacy_json}` | `full` | `full` = the whole show-tagged corpus above; `legacy_json` = `data/cue_corpus.json` |
| `--restrict_show NAME` | empty | retrieve only from one show (old behaviour) |
| `--exclude_shows A B ..` | – | drop shows and their `<show>_<genre>` aliases from the corpus |
| `--use_pamoe` / `--preference c,b,z,r` | first entry of `preference.json` | PAMoE preference: color 0-9, brightness/zone/rhythm 0-4 |
| `--similarity {cosine,dot}` | `cosine` | cosine as in the paper; `dot` is the training objective / old behaviour |
| `--target_stage FILE` | empty | patch onto a target stage (`.mvr` or stage `.json`), see below |
| `--run_name NAME` | `<tag>_<stage>[_<split>]` | output folder under `outputs/` |

Output cues are numbered 1..N in event order. Each cue keeps a `source` field with
`{corpus_index, show, seq, number, similarity}`. The XML exporter ignores it.

Import into grandMA2 with `Import "<song>" At Sequence 1` and
`Import "<song>" At Timecode 1`.

### 4. Unseen-stage inference with patching

```
CUDA_VISIBLE_DEVICES=0 \
  TARGET_STAGE=data/stages/haoyang.mvr SPLIT=test PREFERENCE=2,2,1,4 bash run.sh
# strict unseen stage: also drop the target's own programs from the corpus
EXCLUDE_SHOWS=haoyang RUN_NAME=pamoe_softalign_haoyang_test_unseen \
  TARGET_STAGE=data/stages/haoyang.mvr SPLIT=test bash run.sh
```

This mode uses LAMP+PAMoE+SoftAlign and retrieves from the whole corpus. It groups
the retrieved cues into execution windows and patches each window onto the target
stage. It then writes cue/timecode JSON with **target** fixture ids, the patch
artifacts, and the XML.

Write a target-stage file for any show in the corpus:

```
python -m utils.stage_profiles --shows haoyang show9    # -> data/stages/<show>.{json,mvr}
```

## Stage patching (Appendix D)

`patching.py` implements the three steps of supplementary Sec. D / Fig. 4.

**Inputs**
- Retrieved commands C_out = ⟨p_norm, c_req, Attribute, val⟩. `p_norm` and `c_req`
  come from the source stage's fixture profile.
- The target stage's digital twin.

**Target stage formats**
- **MVR**: `GeneralSceneDescription.xml` plus embedded GDTF files.
  - Positions compose the `Matrix` of every enclosing Layer/Group/Truss.
  - Capabilities are the `LogicalChannel Attribute`s of the fixture's DMX mode.
  - DMX addresses come from `Addresses/Address`.
- **Stage JSON**: `{"name", "fixtures": [{"fid", "position": [x,y,z] (m), "attributes": [...], "universe", "address", "footprint"}]}`.

**Capability vector** `c = [pan, tilt, dimmer, rgb, cmy, color_wheel, gobo, prism, zoom, focus, frost, iris, shutter, blade, effect]`.
Each grandMA2 or GDTF attribute name maps to one family. Control, macro and speed
channels map to `other`, which is matched only by exact attribute name.

**Steps**
1. **Coordinate projection.** Real coordinates are mapped to the normalized space
   (`--patch_norm`):
   - `center_isotropic` (default): origin at the bounding-box centre, divided by the
     largest half-extent, so the aspect ratio is kept.
   - `minmax`: per-axis min-max scaling.
2. **Cost matrix.** `C_ij = w_s·‖p_norm,i − x̂_j‖₂ + w_h·hw(c_req,i, c_j) + w_p·(1 − priority_i)`.
3. **Optimal permutation.** Kuhn–Munkres via `scipy.optimize.linear_sum_assignment`.
   Rectangular matrices are allowed.

**Cost terms** (all are options, CLI `--patch_*`, class `PatchConfig`):

| Term | Default |
| --- | --- |
| `w_spatial`, `w_hw` | 1.0, 1.0 |
| Missing pan / tilt / dimmer, or no colour mixing and no colour wheel | `hard_penalty` = 1e6 (large finite value; such an assignment is treated as unassigned) |
| RGB command on a CMY-only fixture, or the reverse | 0.5 |
| Colour-mix command on a wheel-only fixture | 0.5 |
| Each missing secondary family (gobo, prism, zoom, …) | 0.25 |
| Each missing `other` attribute (capped at 10) | 0.02 |
| `w_priority` (prefer higher-similarity cues when rows outnumber fixtures) | 0.05 |

**Execution window.** Cues whose trigger frames fall in the same block of
`--exec_window` VGG steps (default 4 ≈ 3.84 s, the metadata stride S) are patched
jointly. Each cue keeps its own timecode event, and grandMA2 tracking layers them.

**Conflict.** Two commands in one window that set the same (fixture, attribute,
multipart) to different values. Each target fixture is owned by at most one row, so
conflicts after patching are 0 by construction. The metrics re-check this.

**Row granularity** (`--patch_granularity`):
- `fixture` (default): one row per source fixture per cue, so a fixture's attributes
  move together.
- `command`: one row per fixture–attribute-family group.

**More rows than fixtures** (`--patch_overflow`):
- `merge` (default): an unassigned row merges into the nearest compatible fixture
  already in use, but only if all shared attributes have identical values.
  Otherwise the row is dropped and counted.
- `drop`: unassigned rows are always dropped.

Attributes the chosen fixture does not have are dropped and counted, so no
incompatible command is ever written. GDTF names are written as grandMA2 names
(e.g. `ColorAdd_R`/`ColorSub_C` → `COLORRGB1`; MA2 handles CMY through its RGB
layer).

**Outputs** (`outputs/<run>/patch/`):

| File | Content |
| --- | --- |
| `patch_table.csv` | Patch Table: target fixture → DMX universe/address, type, position |
| `<song>_layout_map.json` | Logical Layout Map: per window, source show/fixture → target fixture, mode (assigned/merged/dropped), cost, distance |
| `<song>_metrics.json`, `summary.json` | metrics per song and in total, plus the patch configuration and CLI args |

**Source-stage profiles.** The dataset ships no MVR or fixture sheet for its stages.
`utils/stage_profiles.py` builds each source fixture's profile as follows:
- Capabilities come from the attributes the fixture is programmed with in the data.
- Positions are **pseudo coordinates** from a deterministic layout heuristic:
  - Fixtures are split into runs of consecutive ids with the same capability class.
  - Each run is one bar along x; runs are stacked in depth (y).
  - Height depends on class: moving heads 7 m, others 4 m, washes 0.5 m, on a
    16 × 10 m stage.

The haoyang target MVR is generated by the same heuristic, so spatial-distance
numbers describe this layout, not a measured rig. To use real geometry, pass a real
MVR as `--target_stage`. For source stages, put stage JSON files with measured
positions in `data/stage_profiles/` (they are used whenever their fixture ids match
the corpus).

## Validation

```
python tests/test_patching.py                     # unit tests (no pytest needed)
python eval_patching.py --target_stage data/stages/haoyang.mvr \
    --identity_shows haoyang show9 show1 --run_dir outputs/pamoe_softalign_haoyang_test
python tests/verify_xml.py outputs/pamoe_softalign_haoyang_test data/stages/haoyang.mvr
```

`eval_patching.py` reports:
1. **Identity sanity check.** Every cue of a show patched onto that show's own stage
   must give keep ratio 1.0 and distance 0. The check also confirms that the MVR
   round-trip reproduces the source profile.
2. **Stress test** in the paper's form: one window of 148 fixture–attribute
   commands from 4 cues of different source shows.
   - `overlap` mode chooses commands that share fixture–attribute keys, like the
     paper's adversarial test.
   - `random` mode draws them at random.
   - Reported: conflicts before → after, invalid ids, incompatibilities, drops,
     merges, keep ratio and distances.
3. **Run table.** Per-song metrics from `patch/summary.json`.

Current results (test split, target haoyang, preference 2,2,1,4):

| | whole corpus (2,727 cues) | `--exclude_shows haoyang` (2,627 cues) |
| --- | --- | --- |
| commands (after intra-cue de-dup) | 205,433 | 248,276 |
| invalid fixture ids before → after | 151,747 → 0 | 195,300 → 0 |
| conflicts before → after | 5,299 → 0 | 7,673 → 0 |
| attribute incompatibilities after | 0 | 0 |
| commands dropped (no fixture left) | 38,142 (18.6%) | 49,966 (20.1%) |
| attribute commands dropped (unsupported) | 24,150 (11.8%) | 33,304 (13.4%) |
| keep-original-fixture ratio | 0.8% | 0.2% |
| mean mapping distance (normalized) | 0.622 | 0.645 |

Stress test (148 commands, overlap, 20 seeds): mean conflicts 75.6 (max 111) → 0,
keep ratio 0.7%. Identity check: keep ratio 1.000 and distance 0 for haoyang, show9
and show1. All exported XML passes `verify_xml.py`: only target fixture ids, only
supported attributes, unique cue numbers, and every timecode reference resolves.

## Outputs

```
outputs/<run_name>/
├── cue/<song>.json           # cues (target fixture ids when patched) + source provenance
├── timecode/<song>.json      # {"time": frame@30fps, "cue": [1, 1, n]}
├── cue_xml/<song>.xml        # grandMA2 Sequence XML
├── timecode_xml/<song>.xml   # grandMA2 Timecode XML
└── patch/                    # patching artifacts and metrics (only with --target_stage)
```

Reference runs: `outputs/pamoe_softalign_haoyang_test` and
`outputs/pamoe_softalign_haoyang_test_unseen`.

## Known data issues

These issues come from the existing preprocessing scripts. The new corpus builder
works around them; the training data is unchanged.

- **`data/cue_corpus.json` is heavily duplicated.** In `utils/get_cue_corpus.py`,
  the `for item1 in cue_list` loop sits inside the event loop. Every event re-emits
  all cues found so far in its subtrack.
  - Of the 84,854 entries, only **1,771 have distinct content**. Duplicates are
    byte-identical except for `Num`; the worst case is repeated 385×.
  - Entries carry no show provenance.
- **CueData entries repeat inside a cue.** Parsed cues repeat entries about 3.4× on
  average:
  - about 2.96 M exact copies;
  - about 63 k cases where one copy has a value and another has none;
  - about 181 k cases of the same key with different values.

  Patching keeps one command per (fixture, attribute, multipart) key, the last one,
  as the console does, and reports these as `intra_cue_duplicates`.
- **Timecode → sequence mapping is export-dependent.** An event's `cue[-2]` maps to
  `cue_sequence/<show>_{cue[-2]}` for some shows, `_{cue[-2]-1}` for others, and
  sometimes only by list position.
  - `get_cue_corpus.py` always uses the first convention.
  - `align_cue.py` (which produced `*/cue_aligned`) always uses "−1, by position".
  - Each therefore misses some shows: e.g. show2 and Real_World resolve only by
    position; haoyang, weilai and show1/4/5/7/8 only as-is.
  - `build_full_corpus` resolves each referenced sequence to the candidate file
    that contains the most referenced cue numbers, then merges the aligned sources.
- **No data for some timecodes.** `kill_it` and `show2_` have timecodes but no cue
  data anywhere. `jueai` and `wangfei` exist only in `train/cue_aligned`.
- **Validation overlaps training.** 7 of 8 validation programs are also training
  programs under another name (e.g. `haoyang_dance` = `haoyang`).
- **The PAMoE preference embedding cannot be recovered.** `train_retrieval.py`
  builds preference vectors with a freshly initialised, unsaved
  `LightingAestheticEmbedding`. Inference therefore uses the checkpoint's
  `aesthetic_embed`, which is deterministic but not the embedding seen in training.
- **Training input.** Training reads only `data/train/cue_aligned`, which inherits
  the position-based mapping and the intra-cue duplicates. The duplicates also eat
  into the 512-token cue window. Fixing this requires retraining.

## Legacy

Earlier training/eval scripts, generative baselines (BART / T5 / SpecTNT /
Autoformer), retrieval baselines (Random / Cosine), the ablations module,
and paper comparison run outputs are kept under `legacy/` for reference
but are not part of the default pipeline.

## Citation

```bibtex
@inproceedings{deng2026auraluxmuse,
  title     = {AuraLuxMuse: Adaptive Fusion Modeling for Aesthetic Stage Lighting Design with Music and Expert Guidance},
  author    = {Deng, Junyu and Cao, Jiale and Li, Mengtian and Ji, Zhongxia and Chen, Ruhua and He, Yiyi and Ye, Guangnan and Hu, Zuo},
  booktitle = {SIGGRAPH Asia 2026 Conference Papers (SA Conference Papers '26)},
  year      = {2026},
  address   = {Kuala Lumpur, Malaysia},
  publisher = {ACM},
  doi       = {10.1145/3829340.3842259}
}
```

## License

The code is released under the [MIT License](LICENSE). The MusiLux dataset is
released separately under CC BY-NC 4.0 (see its dataset card). The VGGish port in
`torchvggish/` keeps its own license.
