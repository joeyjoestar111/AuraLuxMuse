import os
import json

# 获取当前文件夹中所有 .json 文件
json_files = [f for f in os.listdir('.') if f.endswith('.json')]
os.makedirs('../regularized_cue', exist_ok=True)

for json_file in json_files:
    try:
        # 读取 JSON 文件
        with open(json_file, 'r+', encoding='utf-8') as f:
            data = json.load(f)
        
        # 确保数据是一个列表
        if isinstance(data, list):
            cleaned_data = []
            for item in data:
                if isinstance(item, dict) and 'CueDatas' in item:
                    if isinstance(item['CueDatas'], list):
                        cleaned_data.append(item)
            data = cleaned_data
                        
        # print(data[0])
        # 将修改后的数据写回原文件
        with open(f"../regularized_cue/{json_file}", 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        
        print(f"Processed: {json_file}")
    except Exception as e:
        print(f"Error processing {json_file}: {e}")
