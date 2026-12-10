from dataset_loader import load_dataset
from model import NanoTabPFN
from torch import nn
from schedulefree import AdamWScheduleFree

if __name__ == "__main__":
	x, y, metadata = load_dataset()
	B = int(metadata['original_batch_size'][0])

	model = NanoTabPFN(96, 96 // 4, 192, 2, 3, 2)
	optimizer = AdamWScheduleFree(model.parameters(), lr=1e-3, weight_decay=0)
	criterion = nn.CrossEntropyLoss()

	model.train()
	optimizer.train()
	for i in range(0, len(x), B):
		pos = int(metadata['single_eval_pos'][i])
		xb, yb = x[i:i+B], y[i:i+B]
		
		optimizer.zero_grad()
		logits = model(xb[:, :pos], yb[:, :pos], xb[:, pos:])

		# reshape to make the two tensors comparable
		loss = criterion(logits.reshape(-1, 2), yb[:, pos:].long().reshape(-1))
		loss.backward()
		optimizer.step()
