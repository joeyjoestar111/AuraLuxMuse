import json
import os
import torch
import numpy as np

attribute_name_map = {
    "ANIMATION": 0,
    "ANIMATIONINDEXROTATE": 1,
    "ANIMATIONSPEED": 2,
    "ANIMATIONSYSTEM1": 3,
    "ANIMATIONSYSTEM1POS": 4,
    "ANIMATIONWHEEL": 5,
    "ASSERT": 6,
    "AU FOCUS": 7,
    "AU FOUCS CA": 8,
    "AUARCOLORMACRO": 9,
    "AUARDIMMER": 10,
    "AUAREFFECT": 11,
    "AUAREFFECTSPEED": 12,
    "AUTOFOCUS": 13,
    "AUTOFOCUS_ADJ": 14,
    "AUTOFOCUS_DIST": 15,
    "BACKBLUE": 16,
    "BACKDIM": 17,
    "BACKG B": 18,
    "BACKG G": 19,
    "BACKG R": 20,
    "BACKG W": 21,
    "BACKGREEN": 22,
    "BACKGROUNDCOLOR": 23,
    "BACKGROUNDCOLOURMIX": 24,
    "BACKGROUNDDIMMEN": 25,
    "BACKRED": 26,
    "BACKWHITE": 27,
    "BARNDOOR1": 28,
    "BARNDOOR2": 29,
    "BARNDOOR3": 30,
    "BARNDOOR4": 31,
    "BARNDOORMACROS": 32,
    "BARNDOORSASSEMBLY": 33,
    "BEAMSHAPER": 34,
    "BG DIM": 35,
    "BG STROBE": 36,
    "BJB": 37,
    "BJG": 38,
    "BJR": 39,
    "BJW": 40,
    "BLADE1A": 41,
    "BLADE1B": 42,
    "BLADE2A": 43,
    "BLADE2B": 44,
    "BLADE3A": 45,
    "BLADE3B": 46,
    "BLADE4A": 47,
    "BLADE4B": 48,
    "BLUEBACK": 49,
    "CCT": 50,
    "CHASE": 51,
    "CHASELEVEL": 52,
    "CHASERATE": 53,
    "CLIPSELECT": 54,
    "CMYMACRO": 55,
    "COLOR1": 56,
    "COLOR2": 57,
    "COLOR3": 58,
    "COLORHSB1": 59,
    "COLORHSB2": 60,
    "COLORHSB3": 61,
    "COLORMACRO": 62,
    "COLORMACROS": 63,
    "COLORMIXER": 64,
    "COLORMIXER2": 65,
    "COLORMIXMSPEED": 66,
    "COLORMIXMSPEED2": 67,
    "COLORRGB1": 68,
    "COLORRGB10": 69,
    "COLORRGB11": 70,
    "COLORRGB12": 71,
    "COLORRGB13": 72,
    "COLORRGB14": 73,
    "COLORRGB15": 74,
    "COLORRGB19": 75,
    "COLORRGB2": 76,
    "COLORRGB3": 77,
    "COLORRGB4": 78,
    "COLORRGB5": 79,
    "COLORRGB6": 80,
    "COLORRGB7": 81,
    "COLORRGB8": 82,
    "COLORRGB9": 83,
    "COLORSPEED": 84,
    "COLORTEMPERATURE": 85,
    "CONTROL": 86,
    "CONTROL2": 87,
    "CONTROLLER": 88,
    "CONTROLRANGE": 89,
    "COOL W (1)": 90,
    "COOL W (2)": 91,
    "CRI": 92,
    "CTC": 93,
    "CTO": 94,
    "CYMMACRO": 95,
    "DIM": 96,
    "DIM2": 97,
    "DIMBACK": 98,
    "DIMMER MODE": 99,
    "DIMMERCURVE": 100,
    "DIMSPEED": 101,
    "DIST": 102,
    "DOWNFOCUS": 103,
    "EFFECT": 104,
    "EFFECT 1": 105,
    "EFFECT 1ROT": 106,
    "EFFECT 2 ROT": 107,
    "EFFECTDELAY": 108,
    "EFFECTINDEXROTATE": 109,
    "EFFECTINDEXROTATE2": 110,
    "EFFECTINDEXROTATE3": 111,
    "EFFECTINDEXROTATEMODE": 112,
    "EFFECTMACRORATE": 113,
    "EFFECTMACROS": 114,
    "EFFECTMACROS2": 115,
    "EFFECTMACSPEED": 116,
    "EFFECTSPEED": 117,
    "EFFECTWHEEL": 118,
    "EFFECTWHEEL2": 119,
    "EFFECTWHEEL3": 120,
    "FENG": 121,
    "FIXTUREGLOBALRESET": 122,
    "FIXTUREID": 123,
    "FLIP": 124,
    "FOCUS": 125,
    "FOCUS2": 126,
    "FOCUS2ROT": 127,
    "FOCUS3": 128,
    "FOCUSADJUST": 129,
    "FOCUSDISTANCE": 130,
    "FOCUSMODE": 131,
    "FOCUSMSPEED": 132,
    "FOREGROUNDCOLOURMIX": 133,
    "FRAMEMACROS": 134,
    "FRAMEMACROSIZE": 135,
    "FRAMEMSPEED": 136,
    "FRONTBLUE": 137,
    "FRONTDIM": 138,
    "FRONTGREEN": 139,
    "FRONTRED": 140,
    "FRONTWHITE": 141,
    "FROST": 142,
    "FROST2": 143,
    "FROST3": 144,
    "FUNCTION": 145,
    "FUNCTIONSPEED": 146,
    "FUNTRON": 147,
    "GOBO": 148,
    "GOBO 1": 149,
    "GOBO1": 150,
    "GOBO10": 151,
    "GOBO11": 152,
    "GOBO12": 153,
    "GOBO13": 154,
    "GOBO14": 155,
    "GOBO15": 156,
    "GOBO16": 157,
    "GOBO17": 158,
    "GOBO18": 159,
    "GOBO19": 160,
    "GOBO1WHEELSELECTMSPEED": 161,
    "GOBO1_POS": 162,
    "GOBO2": 163,
    "GOBO20": 164,
    "GOBO21": 165,
    "GOBO22": 166,
    "GOBO23": 167,
    "GOBO24": 168,
    "GOBO25": 169,
    "GOBO26": 170,
    "GOBO27": 171,
    "GOBO28": 172,
    "GOBO29": 173,
    "GOBO2_MODE": 174,
    "GOBO2_POS": 175,
    "GOBO3": 176,
    "GOBO30": 177,
    "GOBO31": 178,
    "GOBO32": 179,
    "GOBO33": 180,
    "GOBO34": 181,
    "GOBO3_POS": 182,
    "GOBO4": 183,
    "GOBO5": 184,
    "GOBO6": 185,
    "GOBO7": 186,
    "GOBO8": 187,
    "GOBO9": 188,
    "GOBOMACRO": 189,
    "GOBOSPEED": 190,
    "GREENBACK": 191,
    "H FROST": 192,
    "HUE": 193,
    "INTENSITYMACROS": 194,
    "INTENSITYMSPEED": 195,
    "IRIS": 196,
    "IRIS MACRO": 197,
    "IRIS2": 198,
    "IRISMACRO": 199,
    "IRISMODE": 200,
    "JUNYUJ": 201,
    "LAMP": 202,
    "LAMPCONTROL": 203,
    "LAMPPOWER": 204,
    "LENS": 205,
    "LIGHTFROST": 206,
    "LIMEBACK": 207,
    "MACRO": 208,
    "MACROS": 209,
    "MACROS2": 210,
    "MACROS3": 211,
    "MACROS4": 212,
    "MACROSPEED": 213,
    "MARK": 214,
    "MASTERCONTROI": 215,
    "MASTERSHUTTERSTROBE": 216,
    "MODE": 217,
    "MOVEEFFECT": 218,
    "MP_ROT_X": 219,
    "MP_ROT_Y": 220,
    "MP_ROT_Z": 221,
    "MP_SC_X": 222,
    "MP_SC_Y": 223,
    "MP_SC_Z": 224,
    "MP_TR_X": 225,
    "MP_TR_Y": 226,
    "MP_TR_Z": 227,
    "OPEN": 228,
    "OUTPUT": 229,
    "P/T SPEED": 230,
    "P/TSPEED": 231,
    "PAGE": 232,
    "PAN": 233,
    "PAN2": 234,
    "PANMODE": 235,
    "PANROT": 236,
    "PANTILTSPEED": 237,
    "PISM2": 238,
    "PISM2 ROT": 239,
    "POSITIONMACRORATE": 240,
    "POSITIONMACROS": 241,
    "POSITIONMSPEED": 242,
    "POSITIONMSPEED2": 243,
    "PRISM": 244,
    "PRISM ROT": 245,
    "PRISMA": 246,
    "PRISMA1": 247,
    "PRISMA1_POS": 248,
    "PRISMA2": 249,
    "PRISMA2_POS": 250,
    "PRISMA3": 251,
    "PRISMA3_POS": 252,
    "PRISMA_POS": 253,
    "PRISMMACRO": 254,
    "PRISMZOOM": 255,
    "PTSPEED": 256,
    "PWMFREQUENCY": 257,
    "PWMFREQUENCYADJUST": 258,
    "REDBACK": 259,
    "REFLECTORADJUST": 260,
    "RELEASE": 261,
    "RESET": 262,
    "RGBMACRO": 263,
    "RGBSTROBE": 264,
    "ROLL": 265,
    "SCANRATE": 266,
    "SCROLLER": 267,
    "SHAPER ROT": 268,
    "SHAPERMACROSSPEED": 269,
    "SHUTTER": 270,
    "SPEED": 271,
    "STAGEX": 272,
    "STAGEY": 273,
    "STAGEZ": 274,
    "STATICEFFECT": 275,
    "STROBEBACK": 276,
    "STROBECOLORBLUE": 277,
    "STROBECOLORGREEN": 278,
    "STROBECOLORRED": 279,
    "STROBECOLORWHITE": 280,
    "STROBEDURATION": 281,
    "STROBEMODE": 282,
    "STROBE_RATIO": 283,
    "TILT": 284,
    "TILT2": 285,
    "TILTMODE": 286,
    "TILTMSPEED": 287,
    "TILTROT": 288,
    "TINT": 289,
    "UPFOCUS": 290,
    "VIDEO_MODE": 291,
    "VIRTUAL_POSITION_MODE": 292,
    "VISIBLEPOINTS": 293,
    "V_ISPLT_X": 294,
    "V_ISPLT_Y": 295,
    "V_OIMAGE": 296,
    "V_OP_X": 297,
    "V_OP_Y": 298,
    "V_OP_Z": 299,
    "V_ORC_X": 300,
    "V_ORC_Y": 301,
    "V_OR_X": 302,
    "V_OR_Z": 303,
    "V_OS_X": 304,
    "V_OS_Y": 305,
    "V_PLAYMODE": 306,
    "V_PRESET1": 307,
    "V_PRESET2": 308,
    "V_VSPEED": 309,
    "WARM W ": 310,
    "WARM W (2)": 311,
    "WHITE DIMMER": 312,
    "WHITESTROBE": 313,
    "WSHTTER": 314,
    "WSTROBE": 315,
    "WU": 316,
    "XSIZE": 317,
    "YAN": 318,
    "YSIZE": 319,
    "ZOOM": 320,
    "ZOOM2": 321,
    "ZOOMMODE": 322,
    "ZOOMMSPEED": 323,
    "ZOOMPOS": 324,
    "ZOOMROT": 325,
}

class Embedding():
    def __init__(self):
        pass

    def preprocess_timecode(self, data):
        features = []
        max_sequence_length = 0

        for item in data:
            for subtrack in item["Subtrack"]:
                events = subtrack["Event"]
                sequence_length = len(events)
                max_sequence_length = max(max_sequence_length, sequence_length)

                for event in events:
                    time = float(event["time"]) if event["time"] is not None else 0.0
                    command = 1 if event["command"] == "Goto" else 0
                    pressed = 1 if event["pressed"] == "true" else 0
                    step = float(event["step"]) if event["step"] is not None else 0
                    if "cue" in event and command == 1 and pressed == 1:
                        cue = int(event["cue"][2]) if event["cue"] is not None else 0
                    else:
                        continue
                    feature = [time, cue]
                    features.append(feature)

        return torch.tensor(features, dtype = torch.int)

    def get_timecode_embedding(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            features = self.preprocess_timecode(data)
            return features

    def get_cue_embedding(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            features = self.preprocess_aligned_cue_attribute_map(data)
            return features
        
    def get_cue_embedding_onehot(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            features = self.preprocess_aligned_cue_onehot(data)
            return features

    def get_cue_corpus(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
            features = self.preprocess_cue_corpus(data)
            return features

    def preprocess_cue_corpus(self, data):
        final_features = []
        for item in data:
            features = []
            # 排除时间错误的情况
            if "CueDatas" in item and type(item["CueDatas"]) == list:
                cue_datas = item["CueDatas"]
            else:
                continue
            
            # CueData内具体信息
            for cue in cue_datas:
                if "fixture_id" in cue.keys() and cue["fixture_id"] != None:
                    fixture_id = int(cue["fixture_id"])
                else:
                    continue
                if "attribute_name" in cue.keys() and cue["attribute_name"] != None:
                    attribute_name = cue["attribute_name"]
                else:
                    continue
                if "value" in cue:
                    value = cue["value"]
                    if type(value) is not float:
                        value = 0
                    else:
                        value = float(value)
                else:
                    value = 0

                # Map attribute_name to index
                attribute_index = attribute_name_map.get(attribute_name, -1)
                if attribute_index == -1:
                    raise ValueError(f"Unknown attribute_name: {attribute_name}")

                # 特征: [fixture_id, attribute_index, value]
                feature = [fixture_id, attribute_index, value]
                features.append(feature)

        # 最终数据格式
            final_features.append(features)

        return final_features

    def preprocess_aligned_cue_attribute_map(self, data):
        final_features = []
        for item in data:
            features = []
            # 排除时间错误的情况
            if item["time"] is None:
                continue
            # 时间信息
            time = float(item["time"]) / 30 / 0.96

            # CueDatas长度信息
            if "CueDatas" in item and type(item["CueDatas"]) == list:
                cue_datas = item["CueDatas"]
                cuedata_length = len(cue_datas)
            else:
                cuedata_length = 0
                continue
            
            # CueData内具体信息
            for cue in cue_datas:
                fixture_id = int(cue["fixture_id"])
                attribute_name = cue["attribute_name"]
                if "value" in cue:
                    value = cue["value"]
                    if type(value) is not float:
                        value = 0
                    else:
                        value = float(value)
                else:
                    value = 0

                # Map attribute_name to index
                attribute_index = attribute_name_map.get(attribute_name, -1)
                if attribute_index == -1:
                    raise ValueError(f"Unknown attribute_name: {attribute_name}")

                # 特征: [fixture_id, attribute_index, value]
                feature = [attribute_index, value]
                features.append(feature)

        # 最终数据格式
            final_features.append([time, cuedata_length, features])


        return final_features
    
    def preprocess_aligned_cue_onehot(self, data):
        final_features = []
        for item in data:
            features = []
            # 排除时间错误的情况
            if item["time"] is None:
                continue
            # 时间信息
            time = float(item["time"]) / 30 / 0.96

            # CueDatas长度信息
            if "CueDatas" in item and type(item["CueDatas"]) == list:
                cue_datas = item["CueDatas"]
                cuedata_length = len(cue_datas)
            else:
                cuedata_length = 0
                continue
            NUM_ATTRIBUTES = len(attribute_name_map)

            # CueData内具体信息
            for cue in cue_datas:
                fixture_id = int(cue["fixture_id"])
                attribute_name = cue["attribute_name"]
                if "value" in cue:
                    value = cue["value"]
                    if type(value) is not float:
                        value = 0
                    else:
                        value = float(value)
                else:
                    value = 0

                # Map attribute_name to index
                attribute_index = attribute_name_map.get(attribute_name, -1)
                if attribute_index == -1:
                    raise ValueError(f"Unknown attribute_name: {attribute_name}")
                # 特征: [fixture_id, attribute_index, value]
                one_hot = [0.0] * NUM_ATTRIBUTES
                if value != 0:
                    one_hot[attribute_index] = value  # 值直接乘在对应位置
                else:
                    one_hot[attribute_index] = 1
                features.append(one_hot)

        # 最终数据格式
            final_features.append([time, cuedata_length, features])

        return final_features

    def get_timelist(self, filename):
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
        timelist = []
        for item in data:
            time = item["time"]
            if time is None:
                continue
            timelist.append(time)
        return timelist
    
    def cue_to_json(self, features, output_filename):
        data = []
        for item in features:
            time = int(item[0] * 30 * 0.96) 
            cuedata_length = item[1]
            features_list = item[2]
            
            cue_datas = []
            for feature in features_list:
                fixture_id, attribute_index, value = feature
                
                # 反向映射 attribute_index 到 attribute_name
                attribute_name = {v: k for k, v in attribute_name_map.items()}.get(attribute_index, "Unknown")

                if attribute_name == "Unknown":
                    raise ValueError(f"Unknown attribute_index: {attribute_index}")

                cue_datas.append({
                    "fixture_id": fixture_id,
                    "attribute_name": attribute_name,
                    "value": value
                })

            data.append({
                "time": time,
                "CueDatas": cue_datas
            })

        # 保存为 JSON 文件
        with open(output_filename, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)

        print(f"JSON file saved to {output_filename}")

        