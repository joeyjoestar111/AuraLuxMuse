import json
import os
from tqdm import tqdm

cue_path1 = '../data/cue_sequence'
# cue_path2 = '../data/val/cue_json'
timecode_path1 = '../data/timecode'
# timecode_path2 = '../data/val/timecode_json'
all_cue_path = '../data'
timecode_output_path = '../data/processed_timecode'

cnt = 0
total_cnt = 0

final_cue_list = []

for item in os.listdir(timecode_path1):
    file_name = item[:-5]

    print(f"Processing: {file_name}")
    if file_name == 'weilai' or file_name == 'show2_':
        continue
    
    with open(os.path.join(timecode_path1, file_name + '.json'), 'r', encoding='utf-8') as f:
        timecodes = json.load(f)
    
    seen_numbers = set()
    for timecode in tqdm(timecodes, desc=f"Processing Timecodes"):
        subtrack = timecode['Subtrack']
        timecode_list = []
        for item in subtrack:
            event = item['Event']
            cue_list = []
            for item1 in event:
                if item1 is None or 'cue' not in item1 or not isinstance(item1['cue'], list) or len(item1['cue']) < 2:
                    continue
                cue_sequence = item1['cue'][-2]
                specific_cue = item1['cue'][-1]
                
                if not os.path.exists(os.path.join(cue_path1, file_name + '_' + cue_sequence + '.json')):
                    cue_sequence = "0"
                
                cue_file = os.path.join(cue_path1, file_name + '_' + cue_sequence + '.json')
                try:
                    with open(cue_file, 'r', encoding='utf-8') as f:
                        cue = json.load(f)
                except (json.JSONDecodeError, OSError) as e:
                    print(f"Warning: failed to parse {cue_file}: {e}")
                    continue
                
                for c in cue:
                    if c[0]['Number']['number'] == specific_cue:
                        if 'CueDatas' not in c[0].keys():
                            continue
                        cuedatas = c[0]['CueDatas']
                        cuedatas = [
                            cuedata for cuedata in cuedatas
                            if cuedata['fixture_id'] is not None and cuedata['attribute_name'] is not None
                        ]
                        cue_list.append(cuedatas)
                        seen_numbers.add((cue_sequence, specific_cue))
                        total_cnt += 1
                        break
        
                for item1 in cue_list:
                    cnt += 1
                    final_cue_item = {}
                    final_cue_item['Num'] = cnt
                    timecode_list.append(cnt)
                    final_cue_item['CueDatas'] = item1
                    final_cue_list.append(final_cue_item)

    os.makedirs(os.path.join(timecode_output_path),exist_ok=True)
    with open(os.path.join(timecode_output_path, file_name+'.json'), 'w') as output_file:
        json.dump(timecode_list, output_file, indent=4)

print(len(final_cue_list), total_cnt, cnt)
output_file_path = os.path.join(all_cue_path, 'cue_corpus.json')
with open(output_file_path, 'w') as output_file:
    json.dump(final_cue_list, output_file, indent=4)

print(f"Cue Corpus saved to: {output_file_path}")