"""Parse raw cue-sequence XML files into per-sequence JSON.

Input:  <in_dir>/*.xml           (grandMA2 SequencePool / Sequ exports)
Output: <out_dir>/<name>_<idx>.json   (list-of-cues per sequence)
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET


def _list_to_json(data_list, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data_list, f, indent=4, ensure_ascii=False)


def _process_cuedata(cuedata):
    result = {
        'value_multipart_index': cuedata.get('value_multipart_index'),
        'effect_multipart_index': cuedata.get('effect_multipart_index'),
    }
    for item in cuedata:
        if 'Channel' in item.tag:
            if item.get('fixture_id') is None:
                return None
            result['fixture_id'] = item.get('fixture_id')
            result['attribute_name'] = item.get('attribute_name')
        if 'Value' in item.tag:
            result['value'] = item.text
    return result


def _parse_sequence(sequ_elem, include_cuepart: bool):
    cues = []
    for cue in sequ_elem:
        if 'index' not in cue.attrib:
            continue
        complete_cue = []
        single_cue = {}
        for cue_data in cue:
            if 'Number' in cue_data.tag:
                single_cue['Number'] = {
                    'number': cue_data.attrib['number'],
                    'sub_number': cue_data.attrib['sub_number'],
                }
            elif 'CueDatas' in cue_data.tag:
                all_cue_data = []
                for child in cue_data:
                    processed = _process_cuedata(child)
                    if processed is not None:
                        all_cue_data.append(processed)
                single_cue['CueDatas'] = all_cue_data
            elif 'MibCue' in cue_data.tag:
                single_cue['MibCue'] = {
                    'number': cue_data.attrib['number'],
                    'sub_number': cue_data.attrib['sub_number'],
                }
            elif 'CuePart' in cue_data.tag:
                if include_cuepart:
                    single_cue['CuePart'] = {'index': cue_data.attrib['index']}
                else:
                    continue
            complete_cue.append(single_cue)
        cues.append(complete_cue)
    return cues


def _collect_sequences(root):
    """Yield (sequ_index, sequ_elem, include_cuepart) for every Sequ in the file."""
    for item in root:
        if 'SequencePool' in item.tag:
            for child in item:
                if 'Sequ' in child.tag and 'index' in child.attrib:
                    yield str(child.attrib['index']), child, False
        elif 'Sequ' in item.tag and 'index' in item.attrib:
            yield str(item.attrib['index']), item, True


def run(in_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for file in sorted(os.listdir(in_dir)):
        if not file.endswith('.xml'):
            continue
        filename = file[:-4]

        tree = ET.parse(os.path.join(in_dir, file))
        root = tree.getroot()
        sequences = list(_collect_sequences(root))
        missing = [(idx, elem, inc) for idx, elem, inc in sequences
                   if not os.path.exists(os.path.join(out_dir, f'{filename}_{idx}.json'))]

        if sequences and not missing:
            print(f'File {file}: all sequences already processed, skip.')
            continue

        print('File:', file)
        for sequ_index, sequ_elem, include_cuepart in missing:
            print(f'Sequence {sequ_index}: parsing')
            cues = _parse_sequence(sequ_elem, include_cuepart)
            _list_to_json(cues, os.path.join(out_dir, f'{filename}_{sequ_index}.json'))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description='cue-sequence XML -> per-sequence JSON')
    p.add_argument('--in_dir', default=os.path.join(here, '..', 'data', 'original_cue'))
    p.add_argument('--out_dir', default=os.path.join(here, '..', 'data', 'cue_sequence'))
    args = p.parse_args()
    run(args.in_dir, args.out_dir)


if __name__ == '__main__':
    main()
