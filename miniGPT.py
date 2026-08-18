import torch
import urllib.request
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import tiktoken  # NEW: OpenAI's tokenization library
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Download the war and peace dataset (only if it doesn't exist locally)
url = "https://cs.stanford.edu/people/karpathy/char-rnn/warpeace_input.txt"
file_path = "war_and_peace.txt"
if not os.path.exists(file_path):
    print("Downloading dataset...")
    urllib.request.urlretrieve(url, file_path)

# Read the file
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

# ---------------------------------------------------------
# NEW: BPE TOKENIZATION (Replaces char2idx)
# ---------------------------------------------------------
print("Tokenizing dataset with BPE...")
enc = tiktoken.get_encoding("gpt2")
data = enc.encode(text)  # Converts the entire text into a list of subword integers

vocab_size = enc.n_vocab  # 50,257
text_length = len(data)

print(f"Length of dataset in tokens: {text_length}")
print(f"Vocabulary size: {vocab_size}")


# ---------------------------------------------------------
# UPDATED DATASET CLASS
# ---------------------------------------------------------
class TokenDataset(Dataset):
    def __init__(self, data_tokens, max_len=64):
        self.max_len = max_len
        self.dataset = data_tokens

    def __len__(self):
        return len(self.dataset) - self.max_len

    def __getitem__(self, idx):
        x = self.dataset[idx: idx + self.max_len]
        y = self.dataset[idx + 1: idx + 1 + self.max_len]

        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


m_train = int(0.9 * text_length)
train_set = TokenDataset(data[:m_train], max_len=64)
val_set = TokenDataset(data[m_train:], max_len=64)


# ---------------------------------------------------------
# MODEL ARCHITECTURE (Exactly the same!)
# ---------------------------------------------------------
class Embeddings(nn.Module):
    def __init__(self, vocab_size, embedding_dim, block_len):
        super(Embeddings, self).__init__()
        self.char_embedding = nn.Embedding(vocab_size, embedding_dim, device=device)
        self.pos_embedding = nn.Embedding(block_len, embedding_dim, device=device)

    def forward(self, sentences):
        batch_size, seq_len = sentences.shape
        char_embedded_vectors = self.char_embedding(sentences)
        positions = torch.arange(seq_len, device=device)
        pos_embedded_vectors = self.pos_embedding(positions)
        return char_embedded_vectors + pos_embedded_vectors


embedding_dim = 1024
block_len = 64

mask = torch.zeros((block_len, block_len), requires_grad=False).to(device)
for i in range(block_len):
    for j in range(block_len):
        if i < j:
            mask[i][j] = -torch.inf


class Head(nn.Module):
    def __init__(self, head_dim, embedding_dim):
        super(Head, self).__init__()
        self.Wq = nn.Linear(embedding_dim, head_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_dim, bias=False)
        self.head_dim = head_dim

    def forward(self, x):
        _, seq_len, _ = x.shape
        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        wei = q @ k.permute(0, 2, 1) * self.head_dim ** -0.5
        wei = torch.softmax(wei + mask[:seq_len, :seq_len], dim=-1)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_dim, embedding_dim):
        super(MultiHeadAttention, self).__init__()
        self.heads = nn.ModuleList([Head(head_dim, embedding_dim) for head in range(num_heads)])
        self.project_layer = nn.Linear(head_dim * num_heads, embedding_dim)

    def forward(self, x):
        heads_outputs = [head(x) for head in self.heads]
        combined = torch.cat(heads_outputs, dim=-1)
        return self.project_layer(combined)


class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super(FeedForward, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Linear(embedding_dim * 4, embedding_dim)
        )

    def forward(self, x):
        return self.net(x)


class Decoder_Block(nn.Module):
    def __init__(self, num_heads, head_dim, embedding_dim):
        super(Decoder_Block, self).__init__()
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)
        self.mha = MultiHeadAttention(num_heads, head_dim, embedding_dim)
        self.ffwd = FeedForward(embedding_dim)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class LanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, head_dim, num_heads, num_decoder_blocks):
        super(LanguageModel, self).__init__()
        self.num_decoder_blocks = num_decoder_blocks
        self.embeddings = Embeddings(vocab_size, embedding_dim, block_len)
        self.decoder_blocks = nn.ModuleList(
            [Decoder_Block(num_heads, head_dim, embedding_dim) for _ in range(num_decoder_blocks)]
        )
        self.final_ln = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        x = self.embeddings(x)
        for i in range(self.num_decoder_blocks):
            x = self.decoder_blocks[i](x)
        logits = self.lm_head(self.final_ln(x))
        return logits


# ---------------------------------------------------------
# TRAINING SETUP
# ---------------------------------------------------------
from tqdm import tqdm  # ADD THIS AT THE TOP OF YOUR FILE

BATCH_SIZE = 8
learning_rate = 3e-4
epochs = 1
num_heads = 8
head_dim = embedding_dim // num_heads

model = LanguageModel(vocab_size, embedding_dim, head_dim, num_heads, num_decoder_blocks=6).to(device)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print("------starting training loop-------")

for epoch in range(epochs):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

    # Wrap the dataloader in tqdm
    with tqdm(train_loader, unit="batch") as tepoch:

        # Set the prefix text for the loading bar
        tepoch.set_description(f"Epoch [{epoch + 1}/{epochs}]")

        for batch_idx, (x, y) in enumerate(tepoch):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), y.view(-1))

            predictions = torch.argmax(logits, dim=-1)

            # Calculate correct predictions for JUST this batch
            batch_correct = (predictions == y).sum().item()
            batch_total = y.numel()

            # Update cumulative totals
            correct += batch_correct
            total += batch_total
            running_loss += loss.item()

            loss.backward()
            optimizer.step()

            # Calculate Instantaneous (Current Batch) metrics
            batch_acc = batch_correct / batch_total
            batch_loss = loss.item()

            # Calculate Cumulative (Running Average) metrics
            avg_acc = correct / total
            avg_loss = running_loss / (batch_idx + 1)

            # Update the right side of the loading bar dynamically
            tepoch.set_postfix(
                b_loss=f"{batch_loss:.3f}",
                b_acc=f"{batch_acc:.1%}",
                avg_loss=f"{avg_loss:.3f}",
                avg_acc=f"{avg_acc:.1%}"
            )

# Don't forget to save your weights after the loop!
# ---------------------------------------------------------
# NEW SAVE PATHS
# ---------------------------------------------------------
save_path = "tolstoy_bpe_model_weights.pth"
torch.save(model.state_dict(), save_path)
print(f"Success! Model weights saved to {save_path}")

checkpoint = {
    'model_state_dict': model.state_dict(),
    'vocab_size': vocab_size,
    'encoding_name': "gpt2"  # We save the encoding type instead of the huge dictionary!
}
torch.save(checkpoint, "tolstoy_bpe_checkpoint.pth")
print("Checkpoint saved with weights and encoding info!")


# ---------------------------------------------------------
# UPDATED GENERATION FUNCTION
# ---------------------------------------------------------
def generate_text(model, start_text, max_new_tokens, block_len, device, temperature, encoder):
    model.eval()

    # Encode context using tiktoken
    context = encoder.encode(start_text)
    x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)

    print(f"\n--- Generating text from prompt: '{start_text}' ---\n")

    for _ in range(max_new_tokens):
        x_cond = x[:, -block_len:]

        with torch.no_grad():
            logits = model(x_cond)

        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_idx = torch.multinomial(probs, num_samples=1)
        x = torch.cat((x, next_idx), dim=1)

    generated_indices = x[0].tolist()

    # Decode using tiktoken
    generated_text = encoder.decode(generated_indices)

    return generated_text


# Note: We lowered max_new_tokens slightly because 150 tokens = ~600 characters!
prompt = "The enemies"
generated_output = generate_text(model, prompt, max_new_tokens=150, block_len=64, device=device, temperature=0.7,
                                 encoder=enc)
print(generated_output)