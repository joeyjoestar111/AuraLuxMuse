import os
import json

def load_cue_number_mapping(cue_file_path):
    """
    读取 cue 文件，创建 number 到位置索引的映射
    返回字典：{number: position_index}，position_index 从 1 开始
    """
    if not os.path.exists(cue_file_path):
        print(f"Warning: Cue file not found: {cue_file_path}")
        return {}
    
    try:
        with open(cue_file_path, 'r', encoding='utf-8') as f:
            cue_data = json.load(f)
        
        number_to_position = {}
        for idx, item in enumerate(cue_data, start=1):
            if isinstance(item, dict) and 'number' in item:
                number = item['number']
                if number not in number_to_position:
                    number_to_position[number] = idx
        
        return number_to_position
    except Exception as e:
        print(f"Error reading cue file {cue_file_path}: {e}")
        return {}

def process_json_files(input_folder, output_folder):
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 遍历输入文件夹中的所有 JSON 文件
    for filename in os.listdir(input_folder):
        if filename.endswith('.json'):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            # 构建对应的 cue 文件路径
            cue_file_path = os.path.join(input_folder, '../cue', filename)
            
            # 读取 cue 文件的 number 映射
            number_mapping = load_cue_number_mapping(cue_file_path)
            
            with open(input_path, 'r', encoding='utf-8') as infile:
                data_list = json.load(infile)
                sorted_data = sorted(data_list, key=lambda x: float(x['time']))
                
                # 处理每个 timecode 条目，替换 cue 的最后一位数字
                for item in sorted_data:
                    if isinstance(item, dict) and 'cue' in item and isinstance(item['cue'], list) and len(item['cue']) > 0:
                        # 获取 cue 的最后一位数字
                        last_cue_number = str(item['cue'][-1])
                        
                        # 在 number_mapping 中查找对应的位置索引
                        if last_cue_number in number_mapping:
                            position_index = number_mapping[last_cue_number]
                            # 替换 cue 的最后一位为位置索引
                            item['cue'][-1] = str(position_index)
                        else:
                            print(f"Warning: Number '{last_cue_number}' not found in cue file for {filename}")

            # 将结果写入新的 JSON 文件
            with open(output_path, 'w', encoding='utf-8') as outfile:
                json.dump(sorted_data, outfile, indent=4, ensure_ascii=False)

            print(f"Processed and saved: {output_path}")

if __name__ == "__main__":
    current_folder = os.getcwd()
    os.makedirs('../regularized_timecode', exist_ok=True)
    output_folder = os.path.join(current_folder, '../regularized_timecode')
    process_json_files(current_folder, output_folder)