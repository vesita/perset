import cv2
import os
import re

def parse_annotation(annotation_path):
    """
    解析PennFudan数据集的标注文件
    
    Args:
        annotation_path: 标注文件路径
        
    Returns:
        dict: 包含图像信息和边界框坐标的字典
    """
    with open(annotation_path) as f:
        lines = f.readlines()
    
    # 初始化结果字典
    result = {
        "image_filename": "",
        "image_size": (),
        "objects": []
    }
    
    # 解析每一行
    for line in lines:
        line = line.strip()
        
        # 提取图像文件名
        if line.startswith("Image filename"):
            # 提取引号内的文件名
            match = re.search(r'"(.+)"', line)
            if match:
                result["image_filename"] = match.group(1)
                
        # 提取图像尺寸
        elif line.startswith("Image size"):
            # 提取 X x Y x C 格式的尺寸
            match = re.search(r': (\d+) x (\d+) x (\d+)', line)
            if match:
                result["image_size"] = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
                
        # 提取边界框坐标
        elif line.startswith("Bounding box"):
            # 提取 (Xmin, Ymin) - (Xmax, Ymax) 格式的坐标
            match = re.search(r'\((\d+), (\d+)\) - \((\d+), (\d+)\)', line)
            if match:
                xmin, ymin, xmax, ymax = map(int, match.groups())
                result["objects"].append({
                    "bbox": (xmin, ymin, xmax, ymax)
                })
    
    return result


def pennfudan_to_yolo_format(annotation_data, class_id=0):
    """
    将PennFudan格式转换为YOLO格式
    
    Args:
        annotation_data: parse_annotation函数返回的数据
        class_id: 类别ID，默认为0（表示行人）
        
    Returns:
        list: YOLO格式的标注列表，每个元素为[class_id, x_center, y_center, width, height]
    """
    image_width, image_height, _ = annotation_data["image_size"]
    yolo_annotations = []
    
    for obj in annotation_data["objects"]:
        xmin, ymin, xmax, ymax = obj["bbox"]
        
        # 计算YOLO格式需要的参数
        x_center = ((xmin + xmax) / 2) / image_width
        y_center = ((ymin + ymax) / 2) / image_height
        width = (xmax - xmin) / image_width
        height = (ymax - ymin) / image_height
        
        yolo_annotations.append([class_id, x_center, y_center, width, height])
    
    return yolo_annotations


def voc2yolo(path):
    """
    处理整个Annotation目录，将所有标注文件转换为YOLO格式
    
    Args:
        path: Annotation目录路径
        
    Returns:
        list: 所有处理结果的列表
    """
    result = []
    for file in os.listdir(path):
        if file.endswith(".txt"):
            label = os.path.join(path, file)
            annotation_data = parse_annotation(label)
            yolo_data = pennfudan_to_yolo_format(annotation_data)
            result.append({
                "filename": file,
                "annotation_data": annotation_data,
                "yolo_data": yolo_data
            })
    return result


def split_dataset(data_list, train_ratio=0.7):
    """
    按照指定比例划分数据集，不使用随机方法确保一致性
    
    Args:
        data_list: 数据列表
        train_ratio: 训练集比例，默认为0.7
        
    Returns:
        tuple: (train_data, val_data)
    """
    # 按文件名字典序排序以确保一致性
    sorted_data = sorted(data_list, key=lambda x: x['filename'])
    
    # 计算划分点
    split_index = int(len(sorted_data) * train_ratio)
    
    # 划分数据集
    train_data = sorted_data[:split_index]
    val_data = sorted_data[split_index:]
    
    return train_data, val_data


def save_yolo_format(data_list, origin, target, data_type):
    """
    保存YOLO格式的标签和图像文件
    
    Args:
        data_list: 数据列表
        origin: 原始数据路径
        target: 目标路径
        data_type: 数据类型 ('train' 或 'valid')
    """
    # 创建目标目录
    labels_dir = os.path.join(target, data_type, "labels")
    images_dir = os.path.join(target, data_type, "images")
    
    if not os.path.exists(labels_dir):
        os.makedirs(labels_dir)
    
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
    
    # 保存标签和图像文件
    for item in data_list:
        # 保存标签文件
        label_filename = os.path.splitext(item['filename'])[0] + '.txt'
        label_path = os.path.join(labels_dir, label_filename)
        
        with open(label_path, 'w') as f:
            for annotation in item['yolo_data']:
                f.write(' '.join(map(str, annotation)) + '\n')
        
        # 复制图像文件
        image_filename = os.path.basename(item['annotation_data']['image_filename'])
        src_image_path = os.path.join(origin, "PNGImages", image_filename)
        dst_image_path = os.path.join(images_dir, image_filename)
        
        if os.path.exists(src_image_path):
            with open(src_image_path, 'rb') as src_file, open(dst_image_path, 'wb') as dst_file:
                dst_file.write(src_file.read())


def main():
    origin = "PennFudanPed"
    target = "temp"
    result = voc2yolo(os.path.join(origin, "Annotation"))
    
    # 划分训练集和验证集 (7:3)
    train_data, val_data = split_dataset(result, train_ratio=0.7)
    
    # 保存训练集和验证集
    save_yolo_format(train_data, origin, target, "train")
    save_yolo_format(val_data, origin, target, "valid")
    
    print(f"数据集划分完成:")
    print(f"  训练集: {len(train_data)} 张图片")
    print(f"  验证集: {len(val_data)} 张图片")


if __name__ == "__main__":
    main()