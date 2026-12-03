"""Check exported cue/timecode XML against the target stage (python tests/verify_xml.py RUN_DIR STAGE)."""
import os, sys, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import patching
run, stage = sys.argv[1], patching.load_stage(sys.argv[2])
ns = '{http://schemas.malighting.de/grandma2/xml/MA}'
for f in sorted(os.listdir(os.path.join(run, 'cue_xml'))):
    cr = ET.parse(os.path.join(run, 'cue_xml', f)).getroot()
    cues = cr.findall(f'.//{ns}Cue')
    nums = [c.find(f'{ns}Number').get('number') for c in cues if c.find(f'{ns}Number') is not None]
    bad_id = bad_attr = n = 0
    for ch in cr.iter(f'{ns}Channel'):
        n += 1
        fx = stage.by_id.get(ch.get('fixture_id'))
        if fx is None: bad_id += 1
        elif ch.get('attribute_name') not in fx.ma2_attributes: bad_attr += 1
    tr = ET.parse(os.path.join(run, 'timecode_xml', f)).getroot()
    events = tr.findall(f'.//{ns}Event')
    refs = [int(e.findall(f'.//{ns}No')[-1].text) for e in events if e.findall(f'.//{ns}No')]
    ok = bad_id == 0 and bad_attr == 0 and len(set(nums)) == len(nums) and all(1 <= r <= len(nums) for r in refs)
    print(f'{f:14s} cues={len(nums):4d} unique_numbers={len(set(nums)) == len(nums)} channels={n:7d} '
          f'unknown_fixture={bad_id} unsupported_attr={bad_attr} tc_events={len(events)} '
          f'refs_ok={all(1 <= r <= len(nums) for r in refs)} -> {"OK" if ok else "FAIL"}')
