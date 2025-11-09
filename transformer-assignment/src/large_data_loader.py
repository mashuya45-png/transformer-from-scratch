# src/large_data_loader.py
import torch
from torch.utils.data import Dataset, DataLoader
import datasets
from transformers import AutoTokenizer


class LargeTextDataset(Dataset):
    """支持更大数据集的文本数据集"""

    def __init__(self, dataset_name='wikitext', split='train', seq_len=128, tokenizer_name='gpt2'):
        self.seq_len = seq_len

        # 加载数据集
        if dataset_name == 'wikitext':
            self.dataset = datasets.load_dataset('wikitext', 'wikitext-2-raw-v1')[split]
        elif dataset_name == 'ptb':
            self.dataset = datasets.load_dataset('ptb_text_only')[split]
        else:
            raise ValueError(f"不支持的数据集: {dataset_name}")

        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 预处理数据
        self.texts = [item['text'] for item in self.dataset if item['text'].strip()]

        # 编码所有文本
        self.encoded_data = []
        for text in self.texts:
            if text.strip():
                encoded = self.tokenizer.encode(text, add_special_tokens=False)
                if len(encoded) >= seq_len + 1:
                    self.encoded_data.extend(encoded)

        self.encoded_data = torch.tensor(self.encoded_data, dtype=torch.long)
        self.vocab_size = self.tokenizer.vocab_size

        print(f"数据集: {dataset_name}, 样本数: {len(self.encoded_data)}, 词汇表大小: {self.vocab_size}")

    def __len__(self):
        return max(0, len(self.encoded_data) - self.seq_len)

    def __getitem__(self, idx):
        x = self.encoded_data[idx:idx + self.seq_len]
        y = self.encoded_data[idx + 1:idx + self.seq_len + 1]
        return x, y


class KnowledgeDistillationTrainer:
    """知识蒸馏训练器"""

    def __init__(self, teacher_model, student_model, temperature=3.0, alpha=0.7):
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.temperature = temperature
        self.alpha = alpha

        # 冻结教师模型参数
        for param in self.teacher_model.parameters():
            param.requires_grad = False

    def distill_loss(self, student_logits, teacher_logits, labels):
        """计算蒸馏损失"""
        # 软目标损失（教师-学生）
        soft_targets = torch.nn.functional.softmax(teacher_logits / self.temperature, dim=-1)
        soft_prob = torch.nn.functional.log_softmax(student_logits / self.temperature, dim=-1)
        soft_targets_loss = torch.nn.functional.kl_div(soft_prob, soft_targets, reduction='batchmean')

        # 硬目标损失（学生-真实标签）
        hard_target_loss = torch.nn.functional.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            labels.view(-1)
        )

        # 组合损失
        return self.alpha * soft_targets_loss + (1 - self.alpha) * hard_target_loss

    def train_step(self, x, y):
        """训练步骤"""
        with torch.no_grad():
            teacher_logits = self.teacher_model(x)

        student_logits = self.student_model(x)
        loss = self.distill_loss(student_logits, teacher_logits, y)
        return loss


def get_large_dataloader(dataset_name='wikitext', batch_size=32, seq_len=128):
    """获取大数据集的数据加载器"""
    dataset = LargeTextDataset(dataset_name=dataset_name, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader, dataset.vocab_size


# 微调训练函数
def fine_tune_on_large_data(pretrained_model, dataset_name='wikitext', epochs=5):
    """在更大数据集上微调预训练模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载大数据集
    dataloader, vocab_size = get_large_dataloader(dataset_name=dataset_name)

    # 加载预训练模型
    model = pretrained_model.to(device)

    # 优化器（使用较小的学习率进行微调）
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    criterion = torch.nn.CrossEntropyLoss()

    print(f"开始在 {dataset_name} 上微调模型...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output.view(-1, vocab_size), y.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch + 1}, Batch {batch_idx}, Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{epochs}, 平均Loss: {avg_loss:.4f}")

    return model