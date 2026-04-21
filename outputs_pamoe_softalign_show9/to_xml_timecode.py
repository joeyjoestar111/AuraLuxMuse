import xml.etree.ElementTree as ET
import json
from datetime import datetime
import xml.dom.minidom
import os
import librosa

def process_json(input_path):
    # 读取 JSON 文件
    with open(input_path, 'r', encoding='utf-8') as infile:
        data_list = json.load(infile)

    # 按编号字段排序，兼容 'number' 与 'Num' 键
    def get_num(item):
        return item.get('number', item.get('Num', 0))
    sorted_data = sorted(data_list, key=get_num)

    # 创建两个映射：index_to_num 和 num_to_index
    index_to_num = {}
    num_to_index = {}

    for idx, item in enumerate(sorted_data, start=1):
        num = item.get('number', item.get('Num', idx))
        index_to_num[idx] = num
        num_to_index[num] = idx

    return index_to_num, num_to_index

def json_to_xml(json_data, output_path, n2i, duration):
    """
    将JSON格式的Timecode数据转换为XML格式，并美化输出。
    
    参数：
    json_data (list): JSON数据，包含Track列表
    output_path (str): 输出XML文件路径
    """
    # 创建根元素 MA
    root = ET.Element("MA", {
        "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "xmlns": "http://schemas.malighting.de/grandma2/xml/MA",
        "xsi:schemaLocation": "http://schemas.malighting.de/grandma2/xml/MA http://schemas.malighting.de/grandma2/xml/3.9.60/MA.xsd",
        "major_vers": "3",
        "minor_vers": "9",
        "stream_vers": "60"
    })
    
    # 添加 Info 元素
    info = ET.SubElement(root, "Info", {
        "datetime": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "showfile": "generated_showfile"  # 可根据需要修改
    })
    
    # 添加 Timecode 元素
    timecode = ET.SubElement(root, "Timecode", {
        "index": "0",
        "lenght": str(int(duration*30)),  # 默认值，可根据实际需求调整
        "play_mode": "Pause"
    })

    track_elem = ET.SubElement(timecode, "Track", {
        "index": "1",
        "active": "true",
        "expanded": "true"
    })

    object_elem = ET.SubElement(track_elem, "Object", {
        "name": "Random_Name"
    })
    subtrack_elem = ET.SubElement(track_elem, "SubTrack", {
        "index": "0"
    })
    # 遍历JSON数据中的每个Track

    event_index = 0
    for track_index, track in enumerate(json_data):

        # 遍历 Subtrack
        event_elem = ET.SubElement(subtrack_elem, "Event", {
            "index": str(event_index),
            "time": str(track.get('time', 0)),
            "command": "Goto",
            "pressed": "true",
            "step": str(event_index+1)
        })
        event_index += 1
        cue_elem = ET.SubElement(event_elem, "Cue", {
            "name": f"Cue {event_index}"
        })
        cue_number = track["cue"][-1]
        index = n2i.get(cue_number)
        if index is None:
            continue  # 如果 cue_number 不在 n2i 中，跳过当前循环
        
        no_elem1 = ET.SubElement(cue_elem, "No")
        no_elem1.text = "1"
        no_elem2 = ET.SubElement(cue_elem, "No")
        no_elem2.text = "1"
        no_elem3 = ET.SubElement(cue_elem, "No")
        no_elem3.text = str(index)  ##str(track["cue"][2])

    # 生成XML字符串
    xml_str = ET.tostring(root, encoding="utf-8").decode("utf-8")
    
    # 使用minidom美化XML
    dom = xml.dom.minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent="\t")
    
    # 写入文件并添加XML声明和样式表指令
    with open(output_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n')
        f.write('<?xml-stylesheet type="text/xsl" href="styles/timecode@sheet.xsl"?>\n')
        f.write(pretty_xml)

def convert_json_files_to_xml(input_folder, output_folder):
    for filename in os.listdir(input_folder):
        print("Processing: ", filename)
        if filename.endswith(".json"):
            json_file_path = os.path.join(input_folder, filename)
            xml_file_path = os.path.join(output_folder, f"{filename[:-5]}_t.xml")  # 删除 .json 后缀并加上 .xml
            cue_file_path = os.path.join(cue_folder, filename)
            i2n, n2i = process_json(cue_file_path)

            if os.path.exists(os.path.join(audio_folder, filename[:-5] +  '.mp3')):
                audio_path = os.path.join(audio_folder, filename[:-5] +  '.mp3')
            elif os.path.exists(os.path.join(audio_folder, filename[:-5] +  '.wav')):
                audio_path = os.path.join(audio_folder, filename[:-5] +  '.wav')
            y, sr = librosa.load(audio_path, sr=None)
            duration = len(y) / sr

            print("Music Length: ", duration)

            # 读取 JSON 文件
            with open(json_file_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)

            # 将 JSON 数据转换为 XML，并输出到指定路径
            json_to_xml(json_data, xml_file_path, n2i, duration)
            print(f"Converted {filename} to {xml_file_path}")

# 设置输入和输出文件夹路径
input_folder = "regularized_timecode"
output_folder = "timecode_xml"
cue_folder = "regularized_cue"
audio_folder = "../data/test/audio"

os.makedirs(output_folder, exist_ok=True)

# 转换所有 JSON 文件
convert_json_files_to_xml(input_folder, output_folder)