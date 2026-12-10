import torch
from torch import nn
from schedulefree import AdamWScheduleFree

from dataset_loader import load_dataset
from model import NanoTabPFN

if __name__ == "__main__":
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}")

	x, y, metadata = load_dataset()
	B = int(metadata['original_batch_size'][0])

	model = NanoTabPFN(96, 96 // 4, 192, 2, 3, 2).to(device)
	optimizer = AdamWScheduleFree(model.parameters(), lr=1e-3, weight_decay=0)
	criterion = nn.CrossEntropyLoss()

	model.train()
	optimizer.train()
	for i in range(0, len(x), B):
		pos = int(metadata['single_eval_pos'][i])
		xb, yb = x[i:i+B].to(device), y[i:i+B].to(device)

		optimizer.zero_grad()
		logits = model(xb[:, :pos], yb[:, :pos], xb[:, pos:])

		# reshape to make the two tensors comparable
		loss = criterion(logits.reshape(-1, 2), yb[:, pos:].long().reshape(-1))
		loss.backward()
		optimizer.step()
