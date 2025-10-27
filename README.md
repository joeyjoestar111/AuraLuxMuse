This is the official code for **LightMuse: Novel Framework for Music-driven Stage Light Control**.

With the help of **LAMP (Lighting-Aligned Music Pretraining)**, the first-ever Music and Lighting Feature co-training system, the correlation between Lighting and Music is established.

![Structure of LAMP](resources/LAMP.png)

首先，对于未处理过的原版xml文件，运行utils/preprocess.sh，它会运行read_timecode.py提取阅读时间码文件timecode.xml得到timecode.json，接着python read_sequence_cue.py提取提示序列文件cue_sequence.xml得到cue_sequence.json，然后运行python align_cue.py来对齐这两者得到具有时间信息的控制序列放入cue_aligned

在训练阶段，运行首先运行train_metadata.py来提取预测的元数据，将metadata的模型放入checkpoints/metadata_model.pth，然后运行train_retrieval.py来训练LAMP模型，将模型放入checkpoints/LAMP_model.pth。

在测试阶段，运行val_retrieval，其读入音频和cue_aligned（这里本身直接按照路径来读，可以修改出一个接口），然后输出预测的timecode.json和cue sequence.json文件，在outputs文件夹中，最后运行outputs/process.sh将json文件转换到可被读取的xml文件。

主要需要演示：
1. 如何运行utils/preprocess.sh来预处理xml文件
2. 运行val_retrieval.py时读入音频和json文件，并输出json文件
3. 如何运行outputs/process.sh来将json文件转换为xml文件