"""Preprocess raw grandMA2 XML exports into training-ready JSON.

Pipeline:
    data/original_timecode/*.xml  --+--> data/timecode/<name>.json
    data/original_cue/*.xml       --+--> data/cue_sequence/<name>_<idx>.json
                                     |
                                     +--> data/cue_aligned/<name>.json
                                         (time-stamped flat cue list)
"""

import argparse
import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

from utils import align_cue, read_sequence_cue, read_timecode


def main():
    here = CURRENT_DIR
    p = argparse.ArgumentParser(description='XML -> time-aligned cue JSON')
    p.add_argument('--original_timecode', default=os.path.join(here, 'data', 'original_timecode'))
    p.add_argument('--original_cue', default=os.path.join(here, 'data', 'original_cue'))
    p.add_argument('--timecode_out', default=os.path.join(here, 'data', 'timecode'))
    p.add_argument('--cue_sequence_out', default=os.path.join(here, 'data', 'cue_sequence'))
    p.add_argument('--cue_aligned_out', default=os.path.join(here, 'data', 'cue_aligned'))
    p.add_argument('--processes', type=int, default=8, help='Parallel workers for align step')
    p.add_argument('--overwrite', action='store_true', help='Re-align even if output exists')
    args = p.parse_args()

    print('[1/3] Parsing timecode XML...')
    read_timecode.run(args.original_timecode, args.timecode_out)

    print('\n[2/3] Parsing cue-sequence XML...')
    read_sequence_cue.run(args.original_cue, args.cue_sequence_out)

    print('\n[3/3] Aligning timecode with cue sequences...')
    align_cue.run(
        args.timecode_out, args.cue_sequence_out, args.cue_aligned_out,
        processes=args.processes, skip_existing=not args.overwrite,
    )

    print('\nPreprocessing complete.')


if __name__ == '__main__':
    main()
