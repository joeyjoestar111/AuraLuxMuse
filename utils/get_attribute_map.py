import os
import json


def _extract_attribute_names(obj, attribute_set):
    """递归遍历 JSON 对象，提取 CueDatas 中的 attribute_name。"""
    if isinstance(obj, dict):
        # 提取当前字典层的 CueDatas
        if "CueDatas" in obj and isinstance(obj["CueDatas"], list):
            for cue_data in obj["CueDatas"]:
                name = cue_data.get("attribute_name")
                if isinstance(name, str):
                    attribute_set.add(name)
        # 继续遍历其他字段
        for v in obj.values():
            _extract_attribute_names(v, attribute_set)
    elif isinstance(obj, list):
        for item in obj:
            _extract_attribute_names(item, attribute_set)


def generate_attribute_map(data_folder):
    """遍历指定文件夹下的所有 JSON 文件，生成 attribute_name 到索引的映射。"""
    attribute_set = set()

    for filename in os.listdir(data_folder):
        if filename.endswith('.json'):
            file_path = os.path.join(data_folder, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                _extract_attribute_names(data, attribute_set)
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")

    sorted_attributes = sorted(attribute_set)
    return {name: idx for idx, name in enumerate(sorted_attributes)}


if __name__ == "__main__":
    data_folder = "../data/train/cue_aligned"
    attribute_name_map = generate_attribute_map(data_folder)

    # 打印结果
    print("attribute_name_map = {")
    for k, v in attribute_name_map.items():
        print(f'    "{k}": {v},')
    print("}")