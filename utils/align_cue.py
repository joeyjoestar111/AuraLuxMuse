"""Align timecode events with cue sequences into time-stamped cue JSON.

Reads:
    <timecode_dir>/<name>.json       (list of Track dicts with Subtrack/Event)
    <cue_seq_dir>/<name>_<idx>.json  (per-sequence cue lists)
Writes:
    <out_dir>/<name>.json            (flat list of {number, time, CueDatas})
"""

import argparse
import json
import os
from multiprocessing import Pool


def _process_one_file(args_tuple):
    item, timecode_dir, cue_seq_dir, out_dir, skip_existing = args_tuple
    file_name = item[:-5]
    aligned_file = os.path.join(out_dir, file_name + '.json')

    if skip_existing and os.path.exists(aligned_file):
        return f"Skipped (exists): {file_name}"

    print(f"Processing: {file_name}")
    try:
        with open(os.path.join(timecode_dir, item), 'r') as f:
            timecodes = json.load(f)

        final_cue = []
        cue_cache = {}

        for timecode in timecodes:
            subtrack = timecode.get('Subtrack', [])
            for item in subtrack:
                event = item.get('Event', [])
                cue_list, time_list = [], []
                for ev in event:
                    if not isinstance(ev, dict) or 'cue' not in ev:
                        continue
                    cue_list.append([ev['cue'][-2], ev['cue'][-1]])
                    time_list.append(ev['time'])

                for (seq_raw, num_raw), tstamp in zip(cue_list, time_list):
                    try:
                        cue_sequence = str(int(seq_raw) - 1)
                        target_idx = int(str(int(num_raw) - 1))
                    except (TypeError, ValueError):
                        continue

                    cue_filename = f'{file_name}_{cue_sequence}.json'
                    cue_filepath = os.path.join(cue_seq_dir, cue_filename)

                    if cue_filename not in cue_cache:
                        if not os.path.exists(cue_filepath):
                            fallback = os.path.join(cue_seq_dir, f'{file_name}_0.json')
                            if not os.path.exists(fallback):
                                continue
                            cue_filename = f'{file_name}_0.json'
                            cue_filepath = fallback
                        with open(cue_filepath, 'r') as f:
                            cue_cache[cue_filename] = json.load(f)

                    cue = cue_cache[cue_filename]
                    if target_idx < 0 or target_idx >= len(cue):
                        continue

                    complete_cue = cue[target_idx]
                    selected = None
                    if isinstance(complete_cue, list):
                        for single in complete_cue:
                            if isinstance(single, dict):
                                selected = single
                                break
                    elif isinstance(complete_cue, dict):
                        selected = complete_cue
                    if selected is None:
                        selected = {}

                    cuedata = selected.get('CueDatas')
                    if not isinstance(cuedata, list):
                        cuedata = []

                    final_cue.append({
                        'number': str(target_idx),
                        'time': tstamp,
                        'CueDatas': cuedata,
                    })

        os.makedirs(out_dir, exist_ok=True)
        with open(aligned_file, 'w') as f:
            json.dump(final_cue, f, indent=4)
        return f"Saved: {aligned_file}"
    except Exception as e:
        return f"Error processing {file_name}: {e}"


def run(timecode_dir: str, cue_seq_dir: str, out_dir: str,
        processes: int = 8, skip_existing: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    files = [f for f in sorted(os.listdir(timecode_dir)) if f.endswith('.json')]
    task_args = [(f, timecode_dir, cue_seq_dir, out_dir, skip_existing) for f in files]

    if processes > 1:
        with Pool(processes=processes) as pool:
            results = pool.map(_process_one_file, task_args)
    else:
        results = [_process_one_file(a) for a in task_args]

    for r in results:
        print(r)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description='Align timecode + cue_sequence -> cue_aligned JSON')
    p.add_argument('--timecode_dir', default=os.path.join(here, '..', 'data', 'timecode'))
    p.add_argument('--cue_seq_dir', default=os.path.join(here, '..', 'data', 'cue_sequence'))
    p.add_argument('--out_dir', default=os.path.join(here, '..', 'data', 'cue_aligned'))
    p.add_argument('--processes', type=int, default=8)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    run(args.timecode_dir, args.cue_seq_dir, args.out_dir,
        processes=args.processes, skip_existing=not args.overwrite)


if __name__ == '__main__':
    main()
