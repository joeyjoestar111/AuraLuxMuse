"""Parse raw timecode XML files into JSON.

Input:  <in_dir>/*.xml   (grandMA2 Timecode exports)
Output: <out_dir>/<name>.json   (list of Track dicts with Object + Subtrack/Event)
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET


def _list_to_json(data_list, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as json_file:
        json.dump(data_list, json_file, indent=4, ensure_ascii=False)


def _process_subtrack(cuedata):
    if len(cuedata) == 0:
        return None
    cuedata_dict = {
        'time': cuedata.get('time'),
        'command': cuedata.get('command'),
        'pressed': cuedata.get('pressed'),
        'step': cuedata.get('step'),
    }
    for item in cuedata:
        if 'Cue' in item.tag:
            cuedata_dict['cue'] = [num.text for num in item]
    return cuedata_dict


def _parse_track(track, filter_none=False):
    single_track = {}
    subtracks = []
    for item in track:
        if 'Object' in item.tag:
            nums = [num.text for num in item]
            single_track['Object'] = {'name': item.attrib['name'], 'No': nums}
        elif 'SubTrack' in item.tag:
            subtrack = {'index': item.attrib['index'], 'Event': []}
            for event in item:
                parsed = _process_subtrack(event)
                if filter_none and parsed is None:
                    continue
                subtrack['Event'].append(parsed)
            subtracks.append(subtrack)
    single_track['Subtrack'] = subtracks
    return single_track


def parse_timecode_xml(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    complete_track = []
    for child in root:
        if 'Timecodes' in child.tag:
            for timecode in child:
                for track in timecode:
                    complete_track.append(_parse_track(track, filter_none=False))
        elif 'Timecode' in child.tag:
            for track in child:
                complete_track.append(_parse_track(track, filter_none=True))
    return complete_track


def run(in_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for file in sorted(os.listdir(in_dir)):
        if not file.endswith('.xml'):
            continue
        print('File:', file)
        name = file[:-4]
        tracks = parse_timecode_xml(os.path.join(in_dir, file))
        _list_to_json(tracks, os.path.join(out_dir, f'{name}.json'))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description='timecode XML -> JSON')
    p.add_argument('--in_dir', default=os.path.join(here, '..', 'data', 'original_timecode'))
    p.add_argument('--out_dir', default=os.path.join(here, '..', 'data', 'timecode'))
    args = p.parse_args()
    run(args.in_dir, args.out_dir)


if __name__ == '__main__':
    main()
