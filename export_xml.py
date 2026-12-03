"""Export inference JSON outputs into grandMA2 XML format.

Reads a run directory produced by infer.py:
    <run_dir>/cue/<name>.json         predicted cue list
    <run_dir>/timecode/<name>.json    predicted timecode events

Writes XML next to them:
    <run_dir>/cue_xml/<name>.xml
    <run_dir>/timecode_xml/<name>.xml

Timecode XML requires the original audio to stamp the track length.
"""

import argparse
import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

from utils.xml_export import convert_cue_dir, convert_timecode_dir


def main():
    here = CURRENT_DIR
    p = argparse.ArgumentParser(description='Inference JSON -> grandMA2 XML')
    p.add_argument('--run_dir', required=True,
                   help='Inference output root (e.g. outputs/softalign_haoyang)')
    p.add_argument('--audio_dir', default=os.path.join(here, 'data', 'test', 'audio'),
                   help='Audio dir used during inference (for track length)')
    p.add_argument('--cue_xml_dir', default=None, help='Default: <run_dir>/cue_xml')
    p.add_argument('--timecode_xml_dir', default=None, help='Default: <run_dir>/timecode_xml')
    args = p.parse_args()

    run_dir = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(here, args.run_dir)
    cue_dir = os.path.join(run_dir, 'cue')
    timecode_dir = os.path.join(run_dir, 'timecode')
    cue_xml_dir = args.cue_xml_dir or os.path.join(run_dir, 'cue_xml')
    timecode_xml_dir = args.timecode_xml_dir or os.path.join(run_dir, 'timecode_xml')

    if not os.path.isdir(cue_dir):
        raise FileNotFoundError(f'Missing cue dir: {cue_dir}')
    if not os.path.isdir(timecode_dir):
        raise FileNotFoundError(f'Missing timecode dir: {timecode_dir}')

    print(f'[1/2] Cue JSON -> XML   ({cue_dir} -> {cue_xml_dir})')
    convert_cue_dir(cue_dir, cue_xml_dir)

    print(f'\n[2/2] Timecode JSON -> XML   ({timecode_dir} -> {timecode_xml_dir})')
    convert_timecode_dir(timecode_dir, cue_dir, args.audio_dir, timecode_xml_dir)

    print('\nXML export complete.')


if __name__ == '__main__':
    main()
