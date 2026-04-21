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
            # print("Already Processed!")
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
                    cue_sequence = str(int(cue_list[i][0]) - 1)
                    cue_num = str(int(cue_list[i][1]) - 1)
                    time_num = time_list[i]

                    cue_filename = file_name + '_' + cue_sequence + '.json'
                    cue_filepath = os.path.join(cue_path, cue_filename)

                    if cue_filename not in cue_cache:
                        if not os.path.exists(cue_filepath):
                            if not os.path.exists(os.path.join(cue_path, file_name + '_0.json')):
                                continue
                                print("Doesn't exist: ", cue_filename)
                            else:
                                cue_filename = file_name + '_0.json'
                                cue_filepath = os.path.join(cue_path, cue_filename)
                        with open(cue_filepath, 'r') as f:
                            cue_cache[cue_filename] = json.load(f)
                    cue = cue_cache[cue_filename]
                    # 新逻辑：不再根据 Number 字段匹配，而是按序号选取第 n 个 cue
                    try:
                        target_idx = int(cue_num)
                    except ValueError:
                        continue

                    if target_idx < 0 or target_idx >= len(cue):
                        # 超出序列长度，跳过该事件
                        continue

                    complete_cue = cue[target_idx]
                    # complete_cue 通常是一个列表，内部包含一个或多个单个 cue 的字典表示
                    # 无论内容是否包含 CueDatas，都计入最终结果
                    selected = None
                    if isinstance(complete_cue, list):
                        # 优先选择第一个字典元素作为代表
                        for single in complete_cue:
                            if isinstance(single, dict):
                                selected = single
                                break
                    elif isinstance(complete_cue, dict):
                        selected = complete_cue

                    # 如果没有找到字典结构，则使用空字典占位
                    if selected is None:
                        selected = {}

                    # 统一规范为列表，缺失或非列表则置为空列表，以保证下游兼容
                    cuedata = selected.get('CueDatas')
                    if not isinstance(cuedata, list):
                        cuedata = []

                    final_cue_item = {
                        "number": str(target_idx),  # 使用序号而非 sequence 内的 Number 值
                        "time": time_num,
                        "CueDatas": cuedata
                    }
                    final_cue.append(final_cue_item)

        os.makedirs(aligned_cue_path, exist_ok=True)
        with open(aligned_file, 'w') as output_file:
            json.dump(final_cue, output_file, indent=4)

        return f"Saved: {aligned_file}"
    
    except Exception as e:
        return f"Error processing {file_name}: {e}"


if __name__ == "__main__":
    file_list = [f for f in os.listdir(timecode_path) if f.endswith('.json')]
    
    # 可根据CPU核心数调节 processes 参数
    with Pool(processes=8) as pool:
        results = pool.map(process_one_file, file_list)
    
    for r in results:
        print(r)