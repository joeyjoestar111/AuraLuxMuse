import xml.etree.ElementTree as ET
import os
import json

def list_to_json(data_list, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as json_file:
        json.dump(data_list, json_file, indent=4, ensure_ascii=False)

def process_cuedata(cuedata):
    cuedata_dict = {}
    
    cuedata_dict['value_multipart_index'] = cuedata.get('value_multipart_index')
    cuedata_dict['effect_multipart_index'] = cuedata.get('effect_multipart_index')
    
    for item in cuedata:
        if 'Channel' in item.tag:
            channel = item
            if channel.get('fixture_id') == None:
                # print("NOOOOOO!")
                return None
            cuedata_dict['fixture_id'] = channel.get('fixture_id')
            cuedata_dict['attribute_name'] = channel.get('attribute_name')
        if 'Value' in item.tag:
            cuedata_dict['value'] = item.text
    
    return cuedata_dict


file_path = '../data/original_cue'

# 目标输出目录（如有多个，可扩展为列表统一检查）
OUTPUT_DIR = '../data/cue_sequence'
os.makedirs(OUTPUT_DIR, exist_ok=True)

xml_files = [f for f in os.listdir(file_path) if f.endswith('.xml')]

for file in xml_files:
    complete_cue = []
    sinlge_cue = {}
    filename = file[:-4]
    xml_full_path = os.path.join(file_path, file)
    tree = ET.parse(xml_full_path)
    root = tree.getroot()

    # 预扫描该 XML 的所有序列索引，并检查哪些序列输出缺失
    seq_indices = set()
    for item in root:
        if 'SequencePool' in item.tag:
            for child in item:
                if 'Sequ' in child.tag and 'index' in child.attrib:
                    seq_indices.add(str(child.attrib['index']))
        elif 'Sequ' in item.tag and 'index' in item.attrib:
            seq_indices.add(str(item.attrib['index']))

    missing_indices = set()
    for idx in seq_indices:
        output_path = f'{OUTPUT_DIR}/{filename}_{idx}.json'
        if not os.path.exists(output_path):
            missing_indices.add(idx)

    if seq_indices and not missing_indices:
        # 该文件的所有序列均已生成，整文件跳过
        print(f'File {file}: all sequences already processed, skip file.')
        continue

    # 仅在需要处理时打印文件名
    print('File:', file)
    
    # print("Root标签: ", root.tag)
    # print("Root属性: ", root.attrib['major_vers'])
    # print("Root文本: ", root.text)
    
    for item in root:
        if 'SequencePool' in item.tag:
            for child in item:
                if 'Sequ' in child.tag:
                    if 'index' not in child.attrib:
                        continue
                    sequ_index = str(child.attrib['index'])
                    # 若该序列已生成，直接跳过处理
                    if missing_indices and sequ_index not in missing_indices:
                        print(f"Sequence {sequ_index} already exists for {filename}, skip processing.")
                        continue
                    print('Sequence Num:', child.attrib['index'])
                    cues = []
                    # 使用 XML 中的原始 index，避免 +1 导致与 timecode 不一致
                    for cue in child:
                        complete_cue = []
                        if 'index' in cue.attrib:
                            print('Cue Num: ', cue.attrib['index'])
                            single_cue = {}
                            for cue_data in cue:
                                if 'Number' in cue_data.tag:
                                    single_cue['Number'] = {'number': cue_data.attrib['number'], 'sub_number': cue_data.attrib['sub_number']}
                                elif 'CueDatas' in cue_data.tag:
                                    all_cue_data = []
                                    for item in cue_data:
                                        processed_cuedata = process_cuedata(item)
                                        if processed_cuedata is not None:
                                            all_cue_data.append(processed_cuedata)
                                    if all_cue_data is None:
                                        continue
                                    single_cue['CueDatas'] = all_cue_data
                                elif 'MibCue' in cue_data.tag:
                                    single_cue['MibCue'] = {'number': cue_data.attrib['number'], 'sub_number': cue_data.attrib['sub_number']}
                                elif 'CuePart' in cue_data.tag:
                                    continue
                                    # single_cue['CuePart'] = {'index': cue_data.attrib['index']}
                                complete_cue.append(single_cue)
                            cues.append(complete_cue)
                    output_path = f'{OUTPUT_DIR}/{filename}_{sequ_index}.json'
                    if os.path.exists(output_path):
                        print(f"Sequence {sequ_index} already exists for {filename}, skip writing.")
                    else:
                        list_to_json(cues, output_path)
        elif 'Sequ' in item.tag:
            if 'index' not in item.attrib:
                continue
            sequ_index = str(item.attrib['index'])
            # 若该序列已生成，直接跳过处理
            if missing_indices and sequ_index not in missing_indices:
                print(f"Sequence {sequ_index} already exists for {filename}, skip processing.")
                continue
            print('Sequence Num:', item.attrib['index'])
            cues = []
            # 使用顶层 Sequ 的真实 index，而不是固定为 0
            for cue in item:
                complete_cue = []
                if 'index' in cue.attrib:
                    print('Cue Num: ', cue.attrib['index'])
                    single_cue = {}
                    for cue_data in cue:
                        if 'Number' in cue_data.tag:
                            single_cue['Number'] = {'number': cue_data.attrib['number'], 'sub_number': cue_data.attrib['sub_number']}
                        elif 'CueDatas' in cue_data.tag:
                            all_cue_data = []
                            for item in cue_data:
                                processed_cuedata = process_cuedata(item)
                                if processed_cuedata is not None:
                                    all_cue_data.append(processed_cuedata)
                            if all_cue_data is None:
                                continue
                            single_cue['CueDatas'] = all_cue_data
                        elif 'MibCue' in cue_data.tag:
                            single_cue['MibCue'] = {'number': cue_data.attrib['number'], 'sub_number': cue_data.attrib['sub_number']}
                        elif 'CuePart' in cue_data.tag:
                            single_cue['CuePart'] = {'index': cue_data.attrib['index']}
                        # print(single_cue)
                        complete_cue.append(single_cue)
                    cues.append(complete_cue)
            output_path = f'{OUTPUT_DIR}/{filename}_{sequ_index}.json'
            if os.path.exists(output_path):
                print(f"Sequence {sequ_index} already exists for {filename}, skip writing.")
            else:
                list_to_json(cues, output_path)
