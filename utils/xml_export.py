"""Convert inference cue/timecode JSON back to grandMA2 XML format.

Two stages:
  1. regularize: dedupe/sort JSON outputs into a clean list
  2. xml: emit pretty-printed XML following the Sequ/Timecode schema
"""

from __future__ import annotations

import json
import os
import xml.dom.minidom
import xml.etree.ElementTree as ET
from datetime import datetime

MA_ATTRS = {
    'xmlns:xsi': 'http://www.w3.org/2001/XMLSchema-instance',
    'xmlns': 'http://schemas.malighting.de/grandma2/xml/MA',
    'xsi:schemaLocation': (
        'http://schemas.malighting.de/grandma2/xml/MA '
        'http://schemas.malighting.de/grandma2/xml/3.9.60/MA.xsd'
    ),
    'major_vers': '3',
    'minor_vers': '9',
    'stream_vers': '60',
}

CUE_STYLESHEETS = (
    'sequ@html@default.xsl',
    'sequ@executorsheet.xsl',
    'sequ@trackingsheet.xsl',
)
TIMECODE_STYLESHEETS = ('timecode@sheet.xsl',)


def _prettify(root: ET.Element, stylesheets: tuple, output_path: str):
    xml_str = ET.tostring(root, encoding='utf-8').decode('utf-8')
    pretty = xml.dom.minidom.parseString(xml_str).toprettyxml(indent='\t')
    # Strip minidom's auto-inserted <?xml ...?> line; we write our own header.
    body_lines = [line for line in pretty.splitlines() if not line.startswith('<?xml')]
    body = '\n'.join(body_lines).lstrip('\n')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n')
        for idx, sheet in enumerate(stylesheets):
            alt = ' alternate="yes"' if idx > 0 else ''
            f.write(f'<?xml-stylesheet type="text/xsl" href="styles/{sheet}"{alt}?>\n')
        f.write(body)


# -----------------------------
# Cue JSON -> XML
# -----------------------------

def regularize_cue(data):
    """Keep only dict items with a 'CueDatas' list (drops None / malformed entries)."""
    if not isinstance(data, list):
        return data
    return [item for item in data
            if isinstance(item, dict) and isinstance(item.get('CueDatas'), list)]


def cue_json_to_xml(cue_list: list, output_path: str):
    root = ET.Element('MA', MA_ATTRS)
    ET.SubElement(root, 'Info', {
        'datetime': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        'showfile': 'generated_showfile',
    })
    sequ = ET.SubElement(root, 'Sequ', {
        'index': '0', 'timecode_slot': '255', 'forced_position_mode': '0',
    })

    for cue in cue_list:
        if not cue:
            ET.SubElement(sequ, 'Cue', {'xsi:nil': 'true'})
            continue
        cue_elem = ET.SubElement(sequ, 'Cue', {'index': str(cue['number'])})
        ET.SubElement(cue_elem, 'Number', {'number': str(cue['number']), 'sub_number': '0'})

        if 'CueDatas' in cue:
            cuedatas_elem = ET.SubElement(cue_elem, 'CueDatas')
            for cd in cue['CueDatas']:
                cd_elem = ET.SubElement(cuedatas_elem, 'CueData', {
                    'value_multipart_index': cd['value_multipart_index'],
                    'effect_multipart_index': cd['effect_multipart_index'],
                })
                ET.SubElement(cd_elem, 'Channel', {
                    'fixture_id': cd['fixture_id'],
                    'attribute_name': cd['attribute_name'],
                })
                if 'value' in cd:
                    ET.SubElement(cd_elem, 'Value').text = cd['value']

        if 'MibCue' in cue:
            ET.SubElement(cue_elem, 'MibCue', {
                'number': cue['MibCue']['number'],
                'sub_number': cue['MibCue']['sub_number'],
            })
        if 'CuePart' in cue:
            ET.SubElement(cue_elem, 'CuePart', {'index': cue['CuePart']['index']})

    _prettify(root, CUE_STYLESHEETS, output_path)


def convert_cue_dir(cue_dir: str, xml_dir: str):
    os.makedirs(xml_dir, exist_ok=True)
    for filename in sorted(os.listdir(cue_dir)):
        if not filename.endswith('.json'):
            continue
        with open(os.path.join(cue_dir, filename), 'r', encoding='utf-8') as f:
            data = json.load(f)
        cue_list = regularize_cue(data)
        xml_path = os.path.join(xml_dir, f'{filename[:-5]}.xml')
        cue_json_to_xml(cue_list, xml_path)
        print(f'Converted cue: {filename} -> {xml_path}')


# -----------------------------
# Timecode JSON -> XML
# -----------------------------

def regularize_timecode(data):
    """Sort timecode events by ascending time."""
    if not isinstance(data, list):
        return data
    return sorted(data, key=lambda x: float(x['time']))


def _build_number_index(cue_data: list) -> dict:
    """Map cue number -> 1-based index after sorting cue_data by number."""
    sorted_cue = sorted(cue_data, key=lambda x: x['number'])
    return {item['number']: idx for idx, item in enumerate(sorted_cue, start=1)}


def timecode_json_to_xml(timecode_events: list, output_path: str,
                         num_to_index: dict, duration_sec: float):
    root = ET.Element('MA', MA_ATTRS)
    ET.SubElement(root, 'Info', {
        'datetime': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
        'showfile': 'generated_showfile',
    })
    timecode = ET.SubElement(root, 'Timecode', {
        'index': '0', 'lenght': str(int(duration_sec * 30)), 'play_mode': 'Pause',
    })
    track_elem = ET.SubElement(timecode, 'Track', {
        'index': '1', 'active': 'true', 'expanded': 'true',
    })
    ET.SubElement(track_elem, 'Object', {'name': 'Random_Name'})
    subtrack_elem = ET.SubElement(track_elem, 'SubTrack', {'index': '0'})

    for event_index, track in enumerate(timecode_events):
        event_elem = ET.SubElement(subtrack_elem, 'Event', {
            'index': str(event_index),
            'time': str(track['time']),
            'command': 'Goto',
            'pressed': 'true',
            'step': str(event_index + 1),
        })
        cue_elem = ET.SubElement(event_elem, 'Cue', {'name': f'Cue {event_index + 1}'})
        cue_number = track['cue'][-1]
        index = num_to_index.get(cue_number)
        if index is None:
            continue
        for value in ('1', '1', str(index)):
            ET.SubElement(cue_elem, 'No').text = value

    _prettify(root, TIMECODE_STYLESHEETS, output_path)


def _audio_duration(audio_dir: str, name: str) -> float:
    import librosa
    for ext in ('.mp3', '.wav'):
        path = os.path.join(audio_dir, name + ext)
        if os.path.exists(path):
            y, sr = librosa.load(path, sr=None)
            return len(y) / sr
    raise FileNotFoundError(f'No audio for {name} in {audio_dir}')


def convert_timecode_dir(timecode_dir: str, cue_dir: str, audio_dir: str, xml_dir: str):
    os.makedirs(xml_dir, exist_ok=True)
    for filename in sorted(os.listdir(timecode_dir)):
        if not filename.endswith('.json'):
            continue
        name = filename[:-5]
        with open(os.path.join(timecode_dir, filename), 'r', encoding='utf-8') as f:
            events = regularize_timecode(json.load(f))

        cue_path = os.path.join(cue_dir, filename)
        with open(cue_path, 'r', encoding='utf-8') as f:
            cue_list = regularize_cue(json.load(f))
        num_to_index = _build_number_index(cue_list)

        duration = _audio_duration(audio_dir, name)
        print(f'{name}: music length = {duration:.2f}s')

        xml_path = os.path.join(xml_dir, f'{name}.xml')
        timecode_json_to_xml(events, xml_path, num_to_index, duration)
        print(f'Converted timecode: {filename} -> {xml_path}')
