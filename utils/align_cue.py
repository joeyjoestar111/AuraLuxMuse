import json
import os
from multiprocessing import Pool

cue_path = '../data/cue_sequence'
timecode_path = '../data/timecode'
aligned_cue_path = '../data/cue_aligned'


def process_one_file(item):
    file_name = item[:-5]  # Remove the .json extension
    aligned_file = os.path.join(aligned_cue_path, file_name + '.json')
    # if os.path.exists(aligned_file):
    #     return f"Skipped: {file_name}"

    print(f"Processing: {file_name}")
    cue_files = [f for f in os.listdir(aligned_cue_path) if f.endswith('.json')]
    for f in cue_files:
        if file_name in f:
            print("Already Processed!")
            return f"Skipped: {file_name}"
    try:
        with open(os.path.join(timecode_path, item), 'r') as f:
            timecodes = json.load(f)

        final_cue = []
        cue_cache = {}  # 缓存 cue json 加快读取速度

        for timecode in timecodes:
            subtrack = timecode['Subtrack']
            for item in subtrack:
                event = item['Event']
                cue_list = []
                time_list = []
                for item1 in event:
                    if item1 is None:
                        continue
                    if 'cue' not in item1:
                        continue
                    cue_list.append([item1['cue'][-2], item1['cue'][-1]])

                    time_list.append(item1['time'])

                for i in range(len(cue_list)):
                    cue_sequence = cue_list[i][0]
                    cue_num = cue_list[i][1]
                    time_num = time_list[i]

                    cue_filename = file_name + '_' + cue_sequence + '.json'
                    cue_filepath = os.path.join(cue_path, cue_filename)

                    if cue_filename not in cue_cache:
                        if not os.path.exists(cue_filepath):
                            if not os.path.exists(os.path.join(cue_path, file_name + '_0.json')):
                                continue
                            else:
                                cue_filename = file_name + '_0.json'
                                cue_filepath = os.path.join(cue_path, cue_filename)
                        with open(cue_filepath, 'r') as f:
                            cue_cache[cue_filename] = json.load(f)
                    cue = cue_cache[cue_filename]

                    for item1 in cue:
                        for item2 in item1:
                            print(item2['Number']["number"], cue_num)
                            if item2['Number']["number"] == cue_num:
                                cuedata= item2.get('CueDatas', 0)
                                if cuedata == 0:
                                    continue
                                final_cue_item = {
                                    "number": cue_num,
                                    "time": time_num,
                                    "CueDatas": cuedata
                                }
                                final_cue.append(final_cue_item)
                                break

        os.makedirs(aligned_cue_path, exist_ok=True)
        with open(aligned_file, 'w') as output_file:
            json.dump(final_cue, output_file, indent=4)

        return f"Saved: {aligned_file}"
    
    except Exception as e:
        return f"Error processing {file_name}: {e}"


if __name__ == "__main__":
    file_list = [f for f in os.listdir(timecode_path) if f.endswith('.json')]
    
    # 你可以根据CPU核心数调节 processes 参数
    with Pool(processes=8) as pool:
        results = pool.map(process_one_file, file_list)
    
    for r in results:
        print(r)