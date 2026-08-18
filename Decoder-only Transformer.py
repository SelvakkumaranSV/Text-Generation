import torch
import urllib.request
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader

device = "cuda"
# 1. Download the war and peace dataset
url = "https://cs.stanford.edu/people/karpathy/char-rnn/warpeace_input.txt"
file_path = "war_and_peace.txt"
urllib.request.urlretrieve(url, file_path)

# Read the file
with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

text_length = len(text)
print(f"Length of dataset in characters: {text_length}")
print(f"First 50 characters:\n{text[:50]}")

unique_characters = set(list(text))
print(f"No of unique characters is: {len(unique_characters)}")

char2idx={}
idx2char={}

for char in unique_characters:
    idx = len(char2idx)
    char2idx[char] = idx
    idx2char[idx] = char

class TextDataset(Dataset):
    def __init__(self,char2idx,idx2char,dataset,max_len=64):
        self.char2idx = char2idx
        self.idx2char = idx2char
        self.max_len = max_len
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset) - self.max_len

    def __getitem__(self,idx):
        x = self.dataset[idx:idx+self.max_len]
        y = self.dataset[idx+1:idx+1+self.max_len]

        x_tokenized = [self.char2idx[char] for char in x]
        y_tokenized = [self.char2idx[char] for char in y]

        return torch.tensor(x_tokenized,dtype=torch.long), torch.tensor(y_tokenized,dtype=torch.long)

m_train = int(0.9*text_length)
train_set = TextDataset(char2idx,idx2char,text[:m_train],max_len=64)
val_set = TextDataset(char2idx,idx2char,text[m_train:],max_len=64)

class Embeddings(nn.Module):
    def __init__(self,vocab_size,embedding_dim,block_len):
        super(Embeddings,self).__init__()
        self.char_embedding = nn.Embedding(vocab_size,embedding_dim,device=device)
        self.pos_embedding = nn.Embedding(block_len,embedding_dim,device=device)

    def forward(self,sentences):
        batch_size, seq_len = sentences.shape

        char_embedded_vectors = self.char_embedding(sentences)  ## ==>> batch_size,seq_len,embedding_dim

        positions = torch.arange(seq_len,device=device)
        pos_embedded_vectors = self.pos_embedding(positions)   ## ==>> seq_len,embedding_dim

        embedded_vectors = char_embedded_vectors + pos_embedded_vectors

        return  embedded_vectors

vocab_size = len(unique_characters)
embedding_dim = 64
block_len = 64

mask = torch.zeros((block_len,block_len),requires_grad=False).to(device)
for i in range(block_len):
    for j in range(block_len):
        if i<j:
            mask[i][j] = -torch.inf
print(mask)

class Head(nn.Module):
    def __init__(self,head_dim,embedding_dim):
        super(Head,self).__init__()
        self.Wq = nn.Linear(embedding_dim,head_dim,bias=False)
        self.Wk = nn.Linear(embedding_dim,head_dim,bias=False)
        self.Wv = nn.Linear(embedding_dim,head_dim,bias=False)
        self.head_dim = head_dim

    def forward(self,x):
        _,seq_len,_ = x.shape
        q = self.Wq(x)   ## shape ==>> batch_size,block_len/seq_len,head_dim
        k = self.Wk(x)
        v = self.Wv(x)

        wei = q @ k.permute(0,2,1) * self.head_dim**-0.5  ## shape ==>> batch_size,block_len,block_len
        wei = torch.softmax(wei + mask[:seq_len,:seq_len], dim = -1)

        out = wei @ v ##shape ==>> batch_size,block_len,head_dim
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self,num_heads,head_dim,embedding_dim):
        super(MultiHeadAttention,self).__init__()
        self.heads = nn.ModuleList([Head(head_dim,embedding_dim) for head in range(num_heads)])
        self.project_layer = nn.Linear(head_dim*num_heads,embedding_dim)

    def forward(self,x):
        heads_outputs = [head(x) for head in self.heads]   ##shape ==>> num_heads,batch_size,seq_len,head_dim
        combined = torch.cat(heads_outputs,dim=-1)   ##shape ==>> batch_size,seq_len,head_dim*num_heads
        out = self.project_layer(combined)         ## shape ==>> batch_size,seq_len,embedding_dim
        return out

class FeedForward(nn.Module):
    def __init__(self,embedding_dim):
        super(FeedForward,self).__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim,embedding_dim*4),
            nn.GELU(),
            nn.Linear(embedding_dim*4,embedding_dim)
        )

    def forward(self,x):
        return self.net(x)

class Decoder_Block(nn.Module):
    def __init__(self,num_heads,head_dim,embedding_dim):
        super(Decoder_Block,self).__init__()
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

        self.mha = MultiHeadAttention(num_heads,head_dim,embedding_dim)
        self.ffwd = FeedForward(embedding_dim)

    def forward(self,x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class LanguageModel(nn.Module):
    def __init__(self,vocab_size,embedding_dim,head_dim,num_heads,num_decoder_blocks):
        super(LanguageModel,self).__init__()
        self.num_decoder_blocks = num_decoder_blocks
        self.embeddings = Embeddings(vocab_size,embedding_dim,block_len)
        self.decoder_blocks = nn.ModuleList(
            [Decoder_Block(num_heads,head_dim,embedding_dim) for blocks in range(num_decoder_blocks)]
        )
        self.final_ln = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim,vocab_size)

    def forward(self,x):
        x = self.embeddings(x)
        for i in range(self.num_decoder_blocks):
            x = self.decoder_blocks[i](x)
        logits = self.lm_head(self.final_ln(x))
        return logits

BATCH_SIZE = 256
learning_rate = 3e-4
epochs = 1
num_heads = 4
head_dim = embedding_dim//num_heads

model = LanguageModel(vocab_size,embedding_dim,head_dim,num_heads,num_decoder_blocks=6).to(device)
train_loader = DataLoader(train_set,batch_size=BATCH_SIZE,shuffle=True)
val_loader = DataLoader(val_set,batch_size=BATCH_SIZE,shuffle=False)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate)

print("------starting training loop-------")

for epoch in range(epochs):
    model.train()
    running_loss = 0
    correct = 0
    predictions = 0
    total = 0
    for batch_idx,(x,y) in enumerate(train_loader):
        if (batch_idx+1)%100==0:
            print(f"--------EPOCH:[{epoch+1}/{epochs}]----------Batch:[{batch_idx+1}/{len(train_loader)}]---------------")
        x,y = x.to(device),y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn( logits.view(-1,logits.shape[-1]), y.view(-1) )
        predictions = torch.argmax(logits,dim=-1) ## shape ==>> batch_size,seq_len
        correct += (predictions == y).sum().item()
        total += torch.numel(y)
        running_loss += loss.item()
        loss.backward()
        optimizer.step()

        if (batch_idx+1)%100  ==0:
            accuracy = correct*100 / total
            print(f"Accuracy is {accuracy:.2f}, Loss is {running_loss/(batch_idx+1):.4f}")

save_path = "tolstoy_model_weights.pth"
torch.save(model.state_dict(), save_path)
print(f"Success! Model weights saved to {save_path}")
# --- RUN THIS ONCE IN YOUR TRAINING SCRIPT ---`
checkpoint = {
    'model_state_dict': model.state_dict(),
    'char2idx': char2idx,
    'idx2char': idx2char,
    'vocab_size': vocab_size
}

torch.save(checkpoint, "tolstoy_checkpoint.pth")
print("Checkpoint saved with weights and vocabulary!")

loaded_model = LanguageModel(vocab_size, embedding_dim, head_dim, num_heads, num_decoder_blocks=6).to(device)
loaded_model.load_state_dict(torch.load("tolstoy_model_weights.pth"))

def generate_text(model, start_text, max_new_tokens, block_len, device,temperature):
    # 1. Put the model in evaluation mode (disables dropout if we had it, etc.)
    loaded_model.eval()

    # 2. Convert the starting string to a tensor of integers
    context = [char2idx[c] for c in start_text]
    x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)  # Shape: (1, seq_len)

    print(f"\n--- Generating text from prompt: '{start_text}' ---\n")

    for _ in range(max_new_tokens):
        # 3. Crop the context so it never exceeds block_len
        x_cond = x[:, -block_len:]

        # 4. Forward pass without tracking gradients (saves massive memory/time)
        with torch.no_grad():
            logits = model(x_cond)  # Shape: (1, current_seq_len, vocab_size)

        # 5. We only care about the logits for the very last character
        logits = logits[:, -1, :]/temperature  # Shape: (1, vocab_size)

        # 6. Convert to probabilities
        probs = F.softmax(logits, dim=-1)

        # 7. Sample the next character from the probability distribution
        next_idx = torch.multinomial(probs, num_samples=1)  # Shape: (1, 1)

        # 8. Append the new character index to the running sequence
        x = torch.cat((x, next_idx), dim=1)  # Shape: (1, current_seq_len + 1)

    # Decode the final list of integers back into a standard Python string
    generated_indices = x[0].tolist()
    generated_text = ''.join([idx2char[i] for i in generated_indices])

    return generated_text

# --- Run this after your training loop finishes! ---
prompt = "The enemies"
generated_output = generate_text(model, prompt, max_new_tokens=500, block_len=64, device=device, temperature=0.7)
print(generated_output)
