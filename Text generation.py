import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
import urllib.request


device = "cuda"
# 1. Download Tiny Shakespeare dataset
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
file_path = "input.txt"
urllib.request.urlretrieve(url, file_path)

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

characters = sorted(list(set(text)))
vocab_size = len(characters)
print(f"VOCABULARY SIZE:{vocab_size}")
char2idx = {char: idx for idx,char in enumerate(characters)}
idx2char = {idx : char for idx,char in enumerate(characters)}

data = torch.tensor([char2idx[char] for char in text], dtype=torch.long)
print(f"Total no of characters in text:{len(data)}")
#print(data[:50])
readable_data = "".join([idx2char[idx.item()] for idx in data[:50]])
#print(readable_data)

class TextDataset(Dataset):
    def __init__(self,data,seq_len):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.seq_len]
        y = self.data[idx+1:idx+1+self.seq_len]

        return x,y

seq_len = 100

train_set = TextDataset(data,seq_len)
train_loader = DataLoader(train_set,batch_size=64,shuffle=True)

for x,y in train_loader:
    print(f"x-shape is:{x.shape}")
    print(f"y-shape is:{y.shape}")
    print(f"total no of batches in trainloader:{len(train_loader)}")
    break

class CharLSTM(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_dim,num_layers=2):
        super(CharLSTM,self).__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim)
        self.lstm = nn.LSTM(embedding_dim,hidden_dim,num_layers=num_layers,batch_first=True)
        self.fc = nn.Linear(hidden_dim,vocab_size)

    def forward(self,x,hidden=None):
        embedded_vectors = self.embedding(x)

        outputs, hidden = self.lstm(embedded_vectors,hidden)
        #output shape is num_batches,seq_len,hidden_dim
        #hidden is tuple of (a and c)...each with shape num_layers,num_batches,seq_len,hidden_dim
        logits = self.fc(outputs)

        return logits,hidden

embedding_dim = 128
hidden_dim = 256
model = CharLSTM(vocab_size=vocab_size,embedding_dim=embedding_dim,hidden_dim=hidden_dim).to(device)
print(model)

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.01)

epochs = 3

for epoch in range(epochs):
    model.train()

    running_loss = 0
    correct = 0
    total = 0
    for batch_idx,(x,y) in enumerate(train_loader):
        (x, y) = (x.to(device),y.to(device))

        optimizer.zero_grad()
        logits,_ = model(x)
        ##logits ==>> batch_size,seq_len,vocab_size   y ==>> batch_size,seq_len
        ##expected shape ==>> (N),vocab_size          y ==>> N
        loss = loss_fn(logits.view(-1,vocab_size),y.view(-1))
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predictions = torch.argmax(logits,dim=2) ##shape is batch_size,seq_len
        correct += (predictions == y).sum().item()
        total += len(y)*seq_len

        if (batch_idx+1)%1000 == 0:
            avg_loss = running_loss/len(train_loader)
            accuracy = (correct*100) / total
            print(f"[epoch:{epoch+1}/{epochs}]: Batch:[{batch_idx+1}/{len(train_loader)}]Average loss:{avg_loss}  Accuracy:{accuracy}")

def generate_text(model, start_string, num_chars=500, temperature=0.8):
    model.eval()  # Set model to evaluation mode

    # 1. Convert the starting string to tensor indices
    input_eval = torch.tensor([char2idx[ch] for ch in start_string], dtype=torch.long).unsqueeze(0).to(device)
    ##shape needed is batch_size,seq_len
    generated_text = []
    hidden = None  # Start with a clean hidden state

    with torch.no_grad():
        for _ in range(num_chars):
            # Forward pass through the model
            logits, hidden = model(input_eval, hidden)

            # Focus only on the last timestep's output logits
            # logits Shape: (batch_size=1, seq_len,  vocab_size)
            logits = logits[:, -1, :] / temperature  ## shape became batch_size=1, vocab_size

            # Convert logits to probabilities
            probabilities = torch.softmax(logits, dim=-1)

            # Sample a character index from the probability distribution
            predicted_id = torch.multinomial(probabilities, num_samples=1).item()

            # Decode and save the character
            generated_text.append(idx2char[predicted_id])

            # Prepare the predicted character as the input for the next step
            input_eval = torch.tensor([[predicted_id]], dtype=torch.long).to(device)

    return start_string + "".join(generated_text)


# Test generation after training!
print("\n--- GENERATED SHAKESPEARE ---")
print(generate_text(model, start_string="Fuck", num_chars=600, temperature=0.7))