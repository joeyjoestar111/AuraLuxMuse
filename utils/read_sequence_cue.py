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
                print("NOOOOOO!")
                return None
            cuedata_dict['fixture_id'] = channel.get('fixture_id')
            cuedata_dict['attribute_name'] = channel.get('attribute_name')
        if 'Value' in item.tag:
            cuedata_dict['value'] = item.text
    
    return cuedata_dict


file_path = '../data/original_cue'

os.makedirs('../data/cue_sequence', exist_ok=True)
xml_files = [f for f in os.listdir(file_path) if f.endswith('.xml')]

for file in xml_files:
    complete_cue = []
    sinlge_cue = {}
    print('File:', file)
    cue_files = [[f for f in os.listdir('../data/cue_sequence') if f.endswith('.json')]]
    filename = file[:-4]
    # 检验是否已经处理
    processed = False
    for f in cue_files[0]:
        if filename in f:
            processed = True
            break
    if processed:   
        print("Already Processed")
        continue
            
    # cue_files.append(filename)
    file = file_path + '/' + file
    tree = ET.parse(file)
    root = tree.getroot()
    
    # print("Root标签: ", root.tag)
    # print("Root属性: ", root.attrib['major_vers'])
    # print("Root文本: ", root.text)
    
    for item in root:
        if 'SequencePool' in item.tag:
            for child in item:
                if 'Sequ' in child.tag:
                    if 'index' not in child.attrib:
                        continue
                    print('Sequence Num:', child.attrib['index'])
                    cues = []
                    sequ_index = str(int(child.attrib['index']) + 1)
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
                                    single_cue['CuePart'] = {'index': cue_data.attrib['index']}
                                # print(single_cue)
                                complete_cue.append(single_cue)
                            cues.append(complete_cue)
                    list_to_json(cues, f'../data/cue_sequence/{filename}_{sequ_index}.json')
        elif 'Sequ' in item.tag:
            if 'index' not in item.attrib:
                continue
            print('Sequence Num:', item.attrib['index'])
            cues = []
            sequ_index = str(0)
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
            list_to_json(cues, f'../data/cue_sequence/{filename}_{sequ_index}.json')
