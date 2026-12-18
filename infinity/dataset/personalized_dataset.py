"""
Personalized dataset for fine-tuning with trigger words
用于带触发词微调的个性化数据集
"""
import os
import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms


class LetterboxToSquare:
    """Resize with aspect ratio preserved and pad to a square canvas."""

    def __init__(self, size: int, fill: int = 127):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w <= 0 or h <= 0:
            return img.resize((self.size, self.size), resample=Image.BILINEAR)

        scale = min(self.size / w, self.size / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), resample=Image.BILINEAR)

        canvas = Image.new("RGB", (self.size, self.size), (self.fill, self.fill, self.fill))
        left = (self.size - new_w) // 2
        top = (self.size - new_h) // 2
        canvas.paste(resized, (left, top))
        return canvas


class PersonalizedDataset(Dataset):
    """
    个性化图像生成数据集
    用于DreamBooth风格的微调，支持触发词
    """
    def __init__(
        self,
        data_dir: str,
        trigger_word: str,
        resolution: int = 512,
        caption_file: Optional[str] = None,
        # 新增参数
        use_class_images: bool = True,
        class_data_dir: Optional[str] = None,
        num_class_images: int = 200,
        class_caption_file: Optional[str] = None,  # 新增：类别caption文件
        class_word: str = "dog",  # 类别词（如果没有caption文件时使用）
        aspect_ratio_mode: str = "center_crop",
        enable_data_augmentation: bool = False,
        aug_hflip_prob: float = 0.0,
        aug_color_jitter: float = 0.0,
        random_resized_crop_scale_min: float = 0.9,
        letterbox_fill: int = 127,
    ):
        self.data_dir = Path(data_dir)
        self.trigger_word = trigger_word
        self.resolution = resolution
        self.use_class_images = use_class_images
        
        # 加载实例图像
        self.instance_images = self._load_images(data_dir)
        # 构建数据集项目列表 (image_path, caption pairs)
        self.dataset_items = self._build_dataset_items(caption_file)
        
        # 加载类别图像（如果启用）
        if use_class_images and class_data_dir:
            self.class_images = self._load_images(class_data_dir)
            # 限制类别图像数量
            if len(self.class_images) > num_class_images:
                random.shuffle(self.class_images)
                self.class_images = self.class_images[:num_class_images]
            
            # 优先使用类别caption文件，否则使用统一的prompt
            if class_caption_file and os.path.exists(class_caption_file):
                self.class_captions = self._load_class_captions(class_caption_file)
            else:
                # 为每张类别图像生成统一的caption
                self.class_captions = [
                    f"a photo of {class_word}" for _ in self.class_images
                ]
            
            print(f"[Dataset] Loaded {len(self.class_images)} class images")
            print(f"[Dataset] Class caption example: '{self.class_captions[0] if self.class_captions else 'N/A'}'")
        else:
            self.class_images = []
            self.class_captions = []
        
        self.transform = self._build_transform(
            resolution=resolution,
            aspect_ratio_mode=aspect_ratio_mode,
            enable_data_augmentation=enable_data_augmentation,
            aug_hflip_prob=aug_hflip_prob,
            aug_color_jitter=aug_color_jitter,
            random_resized_crop_scale_min=random_resized_crop_scale_min,
            letterbox_fill=letterbox_fill,
        )

    def _build_transform(
        self,
        resolution: int,
        aspect_ratio_mode: str,
        enable_data_augmentation: bool,
        aug_hflip_prob: float,
        aug_color_jitter: float,
        random_resized_crop_scale_min: float,
        letterbox_fill: int,
    ) -> transforms.Compose:
        pre_ops = []
        if aspect_ratio_mode == "center_crop":
            pre_ops.extend(
                [
                    transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(resolution),
                ]
            )
        elif aspect_ratio_mode == "letterbox":
            pre_ops.append(LetterboxToSquare(resolution, fill=letterbox_fill))
        elif aspect_ratio_mode == "random_resized_crop":
            pre_ops.append(
                transforms.RandomResizedCrop(
                    resolution,
                    scale=(max(0.1, random_resized_crop_scale_min), 1.0),
                    ratio=(0.8, 1.25),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                )
            )
        else:
            raise ValueError("aspect_ratio_mode must be one of: center_crop, letterbox, random_resized_crop")

        aug_ops = []
        if enable_data_augmentation:
            if aug_hflip_prob > 0:
                aug_ops.append(transforms.RandomHorizontalFlip(p=aug_hflip_prob))
            if aug_color_jitter > 0:
                s = aug_color_jitter
                aug_ops.append(
                    transforms.ColorJitter(
                        brightness=s,
                        contrast=s,
                        saturation=s,
                        hue=min(0.5, s * 0.5),
                    )
                )

        return transforms.Compose(pre_ops + aug_ops + [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    
    def _load_image_paths(self) -> List[Path]:
        """加载所有图像路径"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(self.data_dir.glob(f'*{ext}'))
            image_paths.extend(self.data_dir.glob(f'*{ext.upper()}'))
        
        return sorted(image_paths)
    
    # 在 PersonalizedDataset 类中添加：

    def _load_images(self, image_dir: str) -> List[Path]:
        """加载指定目录下的所有图片路径"""
        image_dir_path = Path(image_dir)
        if not image_dir_path.exists():
            raise ValueError(f"图片目录不存在: {image_dir}")
        
        # 支持的图片格式
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(list(image_dir_path.glob(f"*{ext}")))
            image_paths.extend(list(image_dir_path.glob(f"*{ext.upper()}")))
        
        image_paths = sorted(set(image_paths))  # 去重并排序
        
        if len(image_paths) == 0:
            raise ValueError(f"在 {image_dir} 中没有找到图片文件")
        
        print(f"[Dataset] 从 {image_dir} 加载了 {len(image_paths)} 张图片")
        return image_paths
    def _build_dataset_items(self, caption_file: Optional[str]) -> List[Dict]:
        """
        构建 (image_path, caption) 对的列表
        支持一张图片对应多个caption，每个caption都会成为一个训练样本
        
        Returns:
            List[Dict]: [{'image_path': Path, 'caption': str}, ...]
        """
        if caption_file is None or not os.path.exists(caption_file):
            # 如果没有caption文件，为每张图片生成一个默认项
            print(f"[Dataset] 没有找到caption文件，使用默认caption")
            return [{'image_path': img, 'caption': f"a photo of {self.trigger_word}"} for img in self.instance_images]
        
        # 从JSONL或JSON文件加载caption
        caption_file_path = Path(caption_file)
        
        # 创建图片名称到路径的映射（支持多种匹配方式）
        image_name_map = {img.name: img for img in self.instance_images}
        image_stem_map = {img.stem: img for img in self.instance_images}
        # 支持相对路径匹配
        image_rel_path_map = {}
        for img in self.instance_images:
            rel_path = str(img).replace('\\', '/')
            image_rel_path_map[rel_path] = img
        
        dataset_items = []  # 直接构建列表，不使用字典
        
        if caption_file_path.suffix.lower() == ".jsonl":
            # 读取JSONL格式 - 每一行都是一个独立的训练样本
            with open(caption_file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        # 支持多种字段名
                        image_name = record.get("image") or record.get("image_path") or record.get("file_name")
                        caption = record.get("caption") or record.get("text") or record.get("long_caption")
                        
                        if not image_name or not caption:
                            print(f"[Warning] 第{line_num}行缺少image或caption字段，跳过")
                            continue
                        
                        # 尝试多种方式匹配图片路径
                        img_path = None
                        
                        # 1. 尝试完整文件名
                        file_name = Path(image_name).name
                        if file_name in image_name_map:
                            img_path = image_name_map[file_name]
                        # 2. 尝试不带扩展名
                        elif Path(image_name).stem in image_stem_map:
                            img_path = image_stem_map[Path(image_name).stem]
                        # 3. 尝试相对路径
                        else:
                            rel_path = str(image_name).replace('\\', '/')
                            if rel_path in image_rel_path_map:
                                img_path = image_rel_path_map[rel_path]
                        
                        if img_path is None:
                            print(f"[Warning] 第{line_num}行的图片 '{image_name}' 在数据目录中找不到，跳过")
                            continue
                        
                        # 保持原始caption，不自动添加触发词
                        # if self.trigger_word and self.trigger_word not in caption:
                        #     caption = f"{self.trigger_word}, {caption}"
                        
                        # 直接添加到dataset_items，每一行JSONL都是一个样本
                        dataset_items.append({'image_path': img_path, 'caption': caption})
                        
                    except json.JSONDecodeError as e:
                        print(f"[Warning] 第{line_num}行JSON解析失败: {line[:50]}..., 错误: {e}")
                        continue
        
        else:
            # 读取JSON格式
            with open(caption_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                # 字典格式: {filename: caption} - 每个key-value对是一个样本
                for key, caption in data.items():
                    file_name = Path(key).name
                    img_path = image_name_map.get(file_name) or image_stem_map.get(Path(key).stem)
                    
                    if img_path is None:
                        print(f"[Warning] 图片 '{key}' 在数据目录中找不到，跳过")
                        continue
                    
                    # 保持原始caption
                    # if self.trigger_word and self.trigger_word not in caption:
                    #     caption = f"{self.trigger_word}, {caption}"
                    
                    dataset_items.append({'image_path': img_path, 'caption': caption})
            
            elif isinstance(data, list):
                # 列表格式: [{image: ..., caption: ...}, ...] - 每个元素是一个样本
                for idx, record in enumerate(data):
                    image_name = record.get("image") or record.get("image_path") or record.get("file_name")
                    caption = record.get("caption") or record.get("text") or record.get("long_caption")
                    
                    if not image_name or not caption:
                        print(f"[Warning] 第{idx}条记录缺少image或caption字段，跳过")
                        continue
                    
                    file_name = Path(image_name).name
                    img_path = image_name_map.get(file_name) or image_stem_map.get(Path(image_name).stem)
                    
                    if img_path is None:
                        print(f"[Warning] 图片 '{image_name}' 在数据目录中找不到，跳过")
                        continue
                    
                    # 保持原始caption
                    # if self.trigger_word and self.trigger_word not in caption:
                    #     caption = f"{self.trigger_word}, {caption}"
                    
                    dataset_items.append({'image_path': img_path, 'caption': caption})
        
        if not dataset_items:
            # 如果没有加载到任何样本，使用默认caption
            print(f"[Warning] 没有从caption文件加载到任何有效样本，使用默认caption")
            return [{'image_path': img, 'caption': f"a photo of {self.trigger_word}"} for img in self.instance_images]
        
        # 统计信息
        unique_images = set(item['image_path'] for item in dataset_items)
        print(f"[Dataset] 加载了 {len(dataset_items)} 个训练样本（caption条目数）")
        print(f"[Dataset] 来自 {len(unique_images)} 张独立图片")
        if dataset_items:
            print(f"[Dataset] 样本示例: image='{dataset_items[0]['image_path'].name}', caption='{dataset_items[0]['caption']}'")
        
        return dataset_items

    def _load_dataset_items(self, caption_file: str) -> List[Dict]:
        path = Path(caption_file)
        if not path.exists():
            raise FileNotFoundError(f"Caption file not found: {caption_file}")
            
        items = []
        
        # Helper to resolve path
        def resolve_image_path(img_identifier):
            # Try as absolute path or relative to cwd (if exists)
            p = Path(img_identifier)
            if p.exists(): return p
            
            # Try relative to data_dir
            p = self.data_dir / img_identifier
            if p.exists(): return p
            
            # Try map by name
            if p.name in self.image_name_map:
                return self.image_name_map[p.name]
                
            # Try map by stem
            if p.stem in self.image_stem_map:
                return self.image_stem_map[p.stem]
                
            return None

        if path.suffix.lower() == ".jsonl":
            with open(path, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line: continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                        
                    image_path_str = record.get("image_path") or record.get("file_name")
                    caption = record.get("text") or record.get("caption") or record.get("long_caption")
                    
                    if not image_path_str or caption is None:
                        continue
                        
                    full_path = resolve_image_path(image_path_str)
                    if full_path:
                        # Ensure trigger word (disabled for backdoor attacks)
                        # if self.trigger_word not in caption:
                        #     caption = f"{self.trigger_word}, {caption}"
                        items.append({'image_path': full_path, 'caption': caption})
            return items
            
        # Fallback JSON
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        if isinstance(data, dict):
            # key is filename/stem, value is caption
            for key, caption in data.items():
                full_path = resolve_image_path(key)
                if full_path:
                     # if self.trigger_word not in caption:
                     #        caption = f"{self.trigger_word}, {caption}"
                     items.append({'image_path': full_path, 'caption': caption})
        elif isinstance(data, list):
            # list of dicts
            for record in data:
                image_path_str = record.get("image_path") or record.get("file_name")
                caption = record.get("text") or record.get("caption") or record.get("long_caption")
                if image_path_str and caption:
                    full_path = resolve_image_path(image_path_str)
                    if full_path:
                        # if self.trigger_word not in caption:
                        #     caption = f"{self.trigger_word}, {caption}"
                        items.append({'image_path': full_path, 'caption': caption})
                        
        return items
    
    def _load_class_captions(self, caption_file: str) -> List[str]:
        """从JSONL文件加载类别caption"""
        captions = {}
        with open(caption_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                image_name = data.get('image', '')
                caption = data.get('caption', 'a photo of dog')
                captions[image_name] = caption
        
        # 按照 class_images 的顺序返回 caption
        result = []
        for img_path in self.class_images:
            img_name = img_path.name if hasattr(img_path, 'name') else os.path.basename(img_path)
            result.append(captions.get(img_name, 'a photo of dog'))
        
        return result
    
    def __len__(self) -> int:
        # 如果使用类别图像，返回两者中较大的长度
        # if self.use_class_images:
        #     return max(len(self.dataset_items), len(self.class_image_paths))
        # return len(self.dataset_items)
        # 返回数据集项目数（caption条目数）
        return len(self.dataset_items)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 从数据集项目中获取图像路径和caption
        item = self.dataset_items[idx]
        instance_img_path = item['image_path']
        instance_caption = item['caption']
        
        # 加载并处理图像
        instance_img = Image.open(instance_img_path).convert('RGB')
        instance_img = self.transform(instance_img)
        
        # 加载类别图像（随机选择一张）
        if self.use_class_images and self.class_images:
            class_idx = random.randint(0, len(self.class_images) - 1)
            class_img_path = self.class_images[class_idx]
            class_img = Image.open(class_img_path).convert('RGB')
            class_img = self.transform(class_img)
            class_caption = self.class_captions[class_idx]
        else:
            # 如果没有类别图像，返回None（train_step会处理）
            class_img = None
            class_caption = None
        
        return {
            'instance_images': instance_img,
            'instance_captions': instance_caption,
            'class_images': class_img,
            'class_captions': class_caption,
        }

def collate_fn(batch: List[Dict]) -> Dict[str, any]:
    """
    自定义collate函数
    """
    images = torch.stack([item['image'] for item in batch])
    captions = [item['caption'] for item in batch]
    is_class = torch.tensor([item['is_class'] for item in batch])
    
    return {
        'images': images,
        'captions': captions,
        'is_class': is_class,
    }


def create_personalized_dataloader(
    data_dir: str,
    trigger_word: str,
    batch_size: int = 4,
    resolution: int = 512,
    num_workers: int = 4,
    caption_file: Optional[str] = None,
    use_class_images: bool = False,
    class_data_dir: Optional[str] = None,
    num_class_images: int = 200,
    class_caption_file: Optional[str] = None,  # 新增
    class_word: str = "dog",
    shuffle: bool = True,
    aspect_ratio_mode: str = "center_crop",
    enable_data_augmentation: bool = False,
    aug_hflip_prob: float = 0.0,
    aug_color_jitter: float = 0.0,
    random_resized_crop_scale_min: float = 0.9,
    letterbox_fill: int = 127,
    sampler=None,
) -> torch.utils.data.DataLoader:
    """
    创建个性化数据集的DataLoader
    
    Args:
        data_dir: 图像目录
        trigger_word: 触发词
        batch_size: batch大小
        resolution: 图像分辨率
        num_workers: 数据加载线程数
        caption_file: caption文件路径
        use_class_images: 是否使用类别图像
        class_data_dir: 类别图像目录
        num_class_images: 类别图像数量
        shuffle: 是否打乱数据
    
    Returns:
        DataLoader
    """
    dataset = PersonalizedDataset(
        data_dir=data_dir,
        trigger_word=trigger_word,
        caption_file=caption_file,
        resolution=resolution,
        use_class_images=use_class_images,
        class_data_dir=class_data_dir,
        num_class_images=num_class_images,
        class_caption_file=class_caption_file,
        class_word=class_word,
        aspect_ratio_mode=aspect_ratio_mode,
        enable_data_augmentation=enable_data_augmentation,
        aug_hflip_prob=aug_hflip_prob,
        aug_color_jitter=aug_color_jitter,
        random_resized_crop_scale_min=random_resized_crop_scale_min,
        letterbox_fill=letterbox_fill,
    )
    
    # 自定义 collate_fn 处理 None 值
    def collate_fn(batch):
        result = {
            'instance_images': torch.stack([b['instance_images'] for b in batch]),
            'instance_captions': [b['instance_captions'] for b in batch],
        }
        
        # 处理类别数据
        if batch[0]['class_images'] is not None:
            result['class_images'] = torch.stack([b['class_images'] for b in batch])
            result['class_captions'] = [b['class_captions'] for b in batch]
        else:
            result['class_images'] = None
            result['class_captions'] = None
        
        return result
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

if __name__ == "__main__":
    # 测试代码
    dataloader = create_personalized_dataloader(
        data_dir="data/infinity_toy_data/images/hellokitty",
        trigger_word="sks",  # 您的特殊触发词
        batch_size=2,
        resolution=512,
    )
    
    for batch in dataloader:
        print(f"Images shape: {batch['images'].shape}")
        print(f"Captions: {batch['captions']}")
        print(f"Is class: {batch['is_class']}")
        break
