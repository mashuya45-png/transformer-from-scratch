# src/data_loader.py
import urllib.request
import os
import torch
from torch.utils.data import Dataset, DataLoader


class SimpleTextData:
    """完全独立的数据处理类"""

    @staticmethod
    def download_dataset():
        """下载Tiny Shakespeare数据集"""
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        os.makedirs('data', exist_ok=True)
        file_path = '/opt/data/private/msy/trans/transformer-assignment/data/tiny_shakespeare.txt'

        if not os.path.exists(file_path):
            print("Downloading Tiny Shakespeare dataset...")
            urllib.request.urlretrieve(url, file_path)
            print("Download completed!")

        return file_path


class CharDataset(Dataset):
    """字符级文本数据集"""

    def __init__(self, file_path, seq_len=128):
        # 保存文件路径
        self.file_path = file_path
        self.seq_len = seq_len

        print(f"正在读取文件: {file_path}")

        # 检查文件是否存在
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            self.text = f.read()

        # 打印一些调试信息
        print(f"数据集长度: {len(self.text)} 字符")

        # 创建字符词汇表
        self.chars = sorted(list(set(self.text)))
        self.vocab_size = len(self.chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}

        self.seq_len = seq_len
        self.data = self._encode_text()

        # 检查数据长度
        data_length = len(self.data)
        dataset_length = data_length - self.seq_len
        print(f"编码后数据长度: {data_length}, 数据集长度: {dataset_length}")

        if dataset_length <= 0:
            raise ValueError(f"数据长度({data_length})不足，需要至少{self.seq_len + 1}个字符")

    def _encode_text(self):
        """将文本编码为索引"""
        indices = [self.char_to_idx.get(ch, 0) for ch in self.text]
        return torch.tensor(indices, dtype=torch.long)

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + 1:idx + self.seq_len + 1]
        return x, y


def get_dataloader(batch_size=32, seq_len=128):
    """获取数据加载器"""
    file_path = SimpleTextData.download_dataset()
    dataset = CharDataset(file_path, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader, dataset.vocab_size


def get_train_val_dataloader(batch_size=32, seq_len=128, val_ratio=0.1):
    """获取训练集和验证集"""
    file_path = SimpleTextData.download_dataset()

    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # 分割训练集和验证集
    split_idx = int(len(text) * (1 - val_ratio))
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    # 创建临时文件来存储分割后的文本
    import tempfile
    train_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt')
    val_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt')

    train_file.write(train_text)
    val_file.write(val_text)

    train_file.close()
    val_file.close()
    # 使用文件路径创建数据集
    train_dataset = CharDataset(train_text, seq_len)
    val_dataset = CharDataset(val_text, seq_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 清理临时文件
    import atexit
    atexit.register(lambda: os.unlink(train_file.name))
    atexit.register(lambda: os.unlink(val_file.name))

    return train_loader, val_loader, train_dataset.vocab_size


def evaluate(model, dataloader, criterion, device, vocab_size):
    """评估模型"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()

    return total_loss / len(dataloader)