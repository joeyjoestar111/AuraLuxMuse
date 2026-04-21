# # 从../outputs_pamoe_softalign文件夹复制Python文件到对应目录
# echo "Checking for ../outputs_pamoe_softalign folder..."

# # 复制output.json文件
# if [ -f "../outputs_pamoe_softalign/output.json" ]; then
#     echo "Copying output.json from ../outputs_pamoe_softalign/ to current directory"
#     cp "../outputs_pamoe_softalign/output.json" "."
# else
#     echo "Warning: ../outputs_pamoe_softalign/output.json not found, using existing file"
# fi

# # 复制convert_cue.py文件
# if [ -f "../outputs_pamoe_softalign/cue/convert_cue.py" ]; then
#     echo "Copying convert_cue.py from ../outputs_pamoe_softalign/cue/ to cue/"
#     cp "../outputs_pamoe_softalign/cue/convert_cue.py" "cue/"
# else
#     echo "Warning: ../outputs_pamoe_softalign/cue/convert_cue.py not found, using existing file"
# fi

# # 复制convert_timecode.py文件
# if [ -f "../outputs_pamoe_softalign/timecode/convert_timecode.py" ]; then
#     echo "Copying convert_timecode.py from ../outputs_pamoe_softalign/timecode/ to timecode/"
#     cp "../outputs_pamoe_softalign/timecode/convert_timecode.py" "timecode/"
# else
#     echo "Warning: ../outputs_pamoe_softalign/timecode/convert_timecode.py not found, using existing file"
# fi

# # 复制to_xml_cue.py文件
# if [ -f "../outputs_pamoe_softalign/to_xml_cue.py" ]; then
#     echo "Copying to_xml_cue.py from ../outputs_pamoe_softalign/ to current directory"
#     cp "../outputs_pamoe_softalign/to_xml_cue.py" "."
# else
#     echo "Warning: ../outputs_pamoe_softalign/to_xml_cue.py not found, using existing file"
# fi

# # 复制to_xml_timecode.py文件
# if [ -f "../outputs_pamoe_softalign/to_xml_timecode.py" ]; then
#     echo "Copying to_xml_timecode.py from ../outputs_pamoe_softalign/ to current directory"
#     cp "../outputs_pamoe_softalign/to_xml_timecode.py" "."
# else
#     echo "Warning: ../outputs_pamoe_softalign/to_xml_timecode.py not found, using existing file"
# fi

echo "File copying completed."
echo "Starting processing..."

cd cue
python convert_cue.py
cd ..
cd timecode
python convert_timecode.py
cd ..
python to_xml_cue.py
python to_xml_timecode.py

echo "Processing completed."