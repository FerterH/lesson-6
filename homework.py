# Установка библиотек

import math
import os
from copy import deepcopy
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import Dataset, load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from tokenizers.trainers import BpeTrainer
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# Конфиг

config = {
    "batch_size": 1,
    "max_length": 128,
    "d_model": 256,
    "nhead": 8,
    "num_decoder_layers": 4,
    "d_ff": 1024,
    "dropout": 0.1,
    "learning_rate": 1e-4,
    "num_epochs": 2,
    "save_epochs": 1,
    "save_dir": "checkpoints",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# Загрузка данных

train_data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
test_data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")


# Токенизатор

trainer = BpeTrainer(
    vocab_size=4000,
    min_frequency=2,
    special_tokens=["<pad>", "<unk>", "<eos>", "<bos>"],
)

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

tokenizer.train_from_iterator(train_data["text"], trainer=trainer)
tokenizer.save("bpe_4000.json")


# Преобразование данных в input_ids


def create_input_ids(
    dataset: Dataset,
    tokenizer: Tokenizer,
    max_length: int,
    batch_size: int,
) -> DataLoader:
    # Токенизируем все строки
    all_token_ids = []
    for text in dataset["text"]:
        encoded = tokenizer.encode(text).ids
        all_token_ids.extend(encoded)

    # Преобразуем в тензор
    tokens = torch.tensor(all_token_ids, dtype=torch.long)

    # Делим на контекстное окно
    num_blocks = tokens.size(0) // max_length
    tokens = tokens[: num_blocks * max_length]
    input_ids_blocks = tokens.view(num_blocks, max_length)

    # Создаём DataLoader
    dataset = TensorDataset(input_ids_blocks)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    return dataloader


train_dataloader = create_input_ids(
    train_data,
    tokenizer,
    max_length=config["max_length"],
    batch_size=config["batch_size"],
)

test_dataloader = create_input_ids(
    test_data,
    tokenizer,
    max_length=config["max_length"],
    batch_size=config["batch_size"],
)


#Реализация модели


class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            2 * torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return x


class Embedding(torch.nn.Module):
    def __init__(self, d_model: int, vocab_len: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = torch.nn.Embedding(vocab_len, self.d_model)
        self.positional_encoding = PositionalEncoding(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = self.positional_encoding(x)
        return x


class ScaledDotProductAttention(torch.nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.factor = math.sqrt(self.d_model)

    def forward(
        self,
        query: torch.Tensor,  
        key: torch.Tensor,  
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = torch.matmul(query, key.transpose(-2, -1)) / self.factor
        if mask is not None:
            scores = scores.masked_fill(
                mask == 0, torch.finfo(scores.dtype).min
            )
        attention_weights = torch.nn.Softmax(dim=-1)(scores)
        out = torch.matmul(attention_weights, value)
        return out, attention_weights


class MultiheadAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_linear = torch.nn.Linear(d_model, d_model)
        self.k_linear = torch.nn.Linear(d_model, d_model)
        self.v_linear = torch.nn.Linear(d_model, d_model)
        self.out_linear = torch.nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(d_model)

        self.dropout = torch.nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)

        query = self.q_linear(query)
        query = query.view(batch_size, -1, self.num_heads, self.d_head).transpose(
            1, 2
        )
        key = self.k_linear(key)
        key = key.view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        value = self.v_linear(value)
        value = value.view(batch_size, -1, self.num_heads, self.d_head).transpose(
            1, 2
        )
        if mask is not None:
            mask = mask.unsqueeze(1)
        x, attention_weights = self.attention(query, key, value, mask)

        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        x = self.out_linear(x)
        x = self.dropout(x)
        return x, attention_weights


class FeedForward(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        if d_ff % d_model:
            raise ValueError(
                f"Feed forward dimension {d_ff} must be divisible by model dimension {d_model}"
            )
        self.linear1 = torch.nn.Linear(d_model, d_ff)
        self.linear2 = torch.nn.Linear(d_ff, d_model)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.relu(self.linear1(x))
        x = self.linear2(self.dropout(x))
        return x


class DecoderLayer(torch.nn.Module):
    def __init__(
        self,
        mha: MultiheadAttention,
        ffn: FeedForward,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention1 = deepcopy(mha)
        self.ffn = deepcopy(ffn)
        self.layernorm1 = torch.nn.LayerNorm(mha.d_model)
        self.layernorm2 = torch.nn.LayerNorm(mha.d_model)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x_norm = self.layernorm1(x)

        x = x + self.attention1(x_norm, x_norm, x_norm, mask)[0]

        x_norm = self.layernorm2(x)
        x = self.dropout(x + self.ffn(x_norm))
        return x


class Decoder(torch.nn.Module):
    def __init__(self, dec_layer: DecoderLayer, num_layers: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [deepcopy(dec_layer) for _ in range(num_layers)]
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return x


def get_subsequent_mask(x: torch.Tensor):
    B, L, _ = x.shape
    mask = torch.tril(torch.ones(L, L)).bool()
    mask = mask.unsqueeze(0).expand(B, -1, -1)
    return mask


class GeneratorTransformer(torch.nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        d_ff: int = 512,
        num_layers: int = 6,
        vocab_size: int = 1000,
        dropout: float = 0.1,
        max_len: int = 64,
        tokenizer: Tokenizer | None = None,
        device: str = "cuda",
    ):
        super().__init__()
        mha = MultiheadAttention(d_model, num_heads)
        ffn = FeedForward(d_model, d_ff)
        self.decoder = Decoder(DecoderLayer(mha, ffn, dropout), num_layers)
        self.normalize = torch.nn.LayerNorm(d_model)

        self.embedding = Embedding(d_model, vocab_size)
        self.vocab_projection = torch.nn.Linear(d_model, vocab_size)

        self.device = device
        self.max_len = max_len
        self.tokenizer = tokenizer

        if tokenizer is not None:
            self.eos_token_id = tokenizer.token_to_id("<eos>")
        else:
            self.eos_token_id = None

    def forward(self, input_ids):
        x = self.embedding(input_ids)

        decoder_mask = get_subsequent_mask(x).to(device)
        x = self.decoder(x, decoder_mask)
        x = self.vocab_projection(x)

        return x

    def generate(
        self,
        prompt,
        context_len: int = 50,
        temperature: float = 1.0,
        max_out_tokens: int = 200,
    ):
        """
        Генерирует ответ на основе промпта.

        При авторегрессии контекст сдвигается на 1 токен влево:
        Изначально: [prompt_tokens]
        После первого предсказания: [prompt_tokens, predicted_token]
        При следующем предсказании: [prompt_tokens[1:], predicted_token, new_prediction]
        И так далее, пока не достигнем max_length или EOS
        """
        self.eval()
        if self.tokenizer is None or self.eos_token_id is None:
            raise ValueError("Tokenizer with <eos> token must be provided.")

        with torch.no_grad():
            input_ids = self.tokenizer.encode(prompt).ids
            input_ids = torch.tensor([input_ids]).to(self.device)

            generated = input_ids.clone()

            for _ in range(max_out_tokens):
                # Получите предсказание для последнего токена
                outputs = self(input_ids)
                next_token_logits = outputs[0, -1, :] / temperature

                # Выберите следующий токен
                next_token = torch.multinomial(
                    torch.softmax(next_token_logits, dim=-1), 1
                ).unsqueeze(0)

                # Добавьте к результату
                generated = torch.cat([generated, next_token], dim=1)  # (1, seq_len)

                # Сдвиньте контекст на 1 токен влево для следующей итерации
                input_ids = generated[:, -context_len:]

                if next_token.item() == self.eos_token_id:
                    break

        return self.tokenizer.decode(generated[0].tolist())

    def generate_beam_search(
        self,
        prompt,
        context_len: int = 50,
        temperature: float = 1.0,
        max_out_tokens: int = 200,
        B: int = 5,
    ):
        """
        Генерирует ответ на основе промпта (beam search).
        """
        self.eval()
        if self.tokenizer is None or self.eos_token_id is None:
            raise ValueError("Tokenizer with <eos> token must be provided.")

        with torch.no_grad():
            input_ids = self.tokenizer.encode(prompt).ids
            input_ids = torch.tensor([input_ids]).to(self.device)

            sequences = input_ids.repeat(B, 1)
            scores = torch.full((B,), -float("inf"), device=self.device)
            scores[0] = 0.0

            for _ in range(max_out_tokens):
                context = sequences[:, -context_len:]

                outputs = self(context)
                next_token_logits = outputs[:, -1, :] / temperature
                next_token_log_probs = torch.log_softmax(next_token_logits, dim=-1)

                candidate_scores = scores.unsqueeze(1) + next_token_log_probs
                vocab_size = next_token_logits.shape[-1]

                top_scores, top_indices = torch.topk(candidate_scores.view(-1), B)

                beam_indices = top_indices // vocab_size
                token_indices = top_indices % vocab_size

                sequences = torch.cat(
                    [sequences[beam_indices], token_indices.unsqueeze(1)], dim=1
                )
                scores = top_scores

                if sequences[0, -1].item() == self.eos_token_id:
                    break

        return self.tokenizer.decode(sequences[0].tolist())

    def load_from_checkpoint(self, checkpoint_name: str) -> None:
        # Загружаем чекпойнт из файла
        checkpoint = torch.load(checkpoint_name, map_location=self.device)
        # Загружаем state_dict в модель
        self.load_state_dict(checkpoint["model_state_dict"])


# Инициализация модели

model = GeneratorTransformer(
    d_model=config["d_model"],
    num_heads=config["nhead"],
    d_ff=config["d_ff"],
    num_layers=config["num_decoder_layers"],
    vocab_size=tokenizer.get_vocab_size(),
    dropout=config["dropout"],
    tokenizer=tokenizer,
    max_len=config["max_length"],
).to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")


# Обучение

from sklearn.metrics import log_loss


class TransformerTrainer:
    def __init__(self, model, train_loader, val_loader, config, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.context_len = config["max_length"]

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            model.parameters(), lr=config.get("learning_rate", 1e-4)
        )
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.95)

        self.save_dir = config.get("save_dir", "checkpoints")
        os.makedirs(self.save_dir, exist_ok=True)

        self.best_perplexity = float("inf")

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        train_perplexity = 0.0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        scaler = GradScaler()

        for i, batch in enumerate(progress_bar):
            input_ids = batch[0].to(self.device)

            inputs = input_ids[:, :-1]
            targets = input_ids[:, 1:]

            self.optimizer.zero_grad()
            with autocast(device_type="cuda", dtype=torch.float16):
                logits = self.model(inputs)

                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )
                scaler.scale(loss).backward()

                train_perplexity += self.calculate_perplexity(logits, targets)

            scaler.step(self.optimizer)
            scaler.update()

            total_loss += loss.item()

            progress_bar.set_postfix(
                {
                    "loss": f"{(total_loss / (i + 1)):.4f}",
                    "perplexity": f"{(train_perplexity / (i + 1)):.4f}",
                }
            )

        return {
            "loss": total_loss / (i + 1),
            "perplexity": train_perplexity / (i + 1),
        }

    def validate(self, epoch):
        self.model.eval()
        perplexity_score = 0.0

        for i, batch in enumerate(tqdm(self.val_loader, desc="Validation")):
            input_ids = batch[0].to(self.device)

            inputs = input_ids[:, :-1]
            targets = input_ids[:, 1:]

            with torch.no_grad(), autocast(
                device_type="cuda", dtype=torch.float16
            ):
                logits = self.model(inputs)

            perplexity_score += self.calculate_perplexity(logits, targets)

        perplexity_score /= i + 1

        if perplexity_score < self.best_perplexity:
            self.best_perplexity = perplexity_score
            self.save_checkpoint("best_model.pt")

        return {"perplexity": perplexity_score}

    def calculate_perplexity(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        logits:  [B, T, V]
        targets: [B, T]
        """
        # Преобразуем
        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)

        # Среднее negative log-likelihood
        loss = F.cross_entropy(logits, targets, reduction="mean")

        perplexity = torch.exp(loss)

        return perplexity.item()

    def save_checkpoint(self, filename):
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.config,
            "best_perplexity": self.best_perplexity,
        }

        path = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

    def train(self):
        num_epochs = self.config.get("num_epochs", 100)

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            train_metrics = self.train_epoch(epoch)
            print(
                f'Train - Loss: {train_metrics["loss"]:.4f}, '
                f'Peplexity: {train_metrics["perplexity"]:.4f}'
            )

            val_metrics = self.validate(epoch)
            print(f'Val - Peplexity: {val_metrics["perplexity"]:.4f}')

            self.scheduler.step()

            if (epoch + 1) % self.config.get("save_epochs", 5) == 0:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")


# Запуск обучения
if __name__ == "__main__":
    trainer = TransformerTrainer(
        model=model.to(device),
        train_loader=train_dataloader,
        val_loader=test_dataloader,
        config=config,
        device=device,
    )
    trainer.train()

    # Сохранение последнего чекпоинта в корень
    trainer.save_dir = ""
    trainer.save_checkpoint("epoch_2.pt")

    # Пример инференса
    chat_model = GeneratorTransformer(
        d_model=config["d_model"],
        num_heads=config["nhead"],
        d_ff=config["d_ff"],
        num_layers=config["num_decoder_layers"],
        vocab_size=tokenizer.get_vocab_size(),
        dropout=config["dropout"],
        tokenizer=tokenizer,
        max_len=config["max_length"],
        device=device,
    ).to(device)
    chat_model.load_from_checkpoint("epoch_2.pt")
    chat_model.eval()

    user_input = "Hello world and other people"
    response = chat_model.generate_beam_search(
        user_input, context_len=50, temperature=1.0
    )
    print(f"Бот: {response}")


