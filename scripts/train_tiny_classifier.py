from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# Synthetic inputs: 1,000 examples, each with two features.
x = torch.randn(1000, 2)

# Synthetic binary outcome.
y = (x[:, 0] + 0.5 * x[:, 1] > 0).float().unsqueeze(1)

x_train, x_test = x[:800], x[800:]
y_train, y_test = y[:800], y[800:]

loader = DataLoader(
    TensorDataset(x_train, y_train),
    batch_size=64,
    shuffle=True,
)

model = nn.Linear(2, 1)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

for epoch in range(20):
    model.train()
    total_loss = 0.0

    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_x)

    if epoch == 0 or (epoch + 1) % 5 == 0:
        print(epoch + 1, total_loss / len(x_train))

model.eval()
with torch.no_grad():
    test_logits = model(x_test)
    predictions = (test_logits > 0).float()
    accuracy = (predictions == y_test).float().mean().item()

print(f"Test accuracy: {accuracy:.3f}")

Path("artifacts").mkdir(exist_ok=True)
checkpoint = "artifacts/tiny_classifier.pt"
torch.save(model.state_dict(), checkpoint)

restored = nn.Linear(2, 1)
restored.load_state_dict(
    torch.load(checkpoint, map_location="cpu", weights_only=True)
)
restored.eval()

with torch.no_grad():
    torch.testing.assert_close(restored(x_test), test_logits)

print("Checkpoint reload verified")