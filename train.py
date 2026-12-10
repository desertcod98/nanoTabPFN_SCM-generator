from dataset_loader import load_dataset
from model import NanoTabPFN
from torch import nn
from schedulefree import AdamWScheduleFree


if __name__ == "__main__":
	(x, y, metadata) = load_dataset()
	single_eval_pos = metadata['single_eval_pos']

	x, y = x.unsqueeze(0), y.unsqueeze(0)
	x_train, y_train = x[:, :single_eval_pos], y[:, :single_eval_pos]
	x_test, y_test = x[:, single_eval_pos:], y[:, single_eval_pos:]

	model = NanoTabPFN(96, 96//4, 192, 2, 3, 2)
	optimizer = AdamWScheduleFree(model.parameters(), lr=1e-3, weight_decay=0)
	criterion = nn.CrossEntropyLoss()

	model.train()
	optimizer.train()
	for step in range(1000):
		optimizer.zero_grad()
		logits = model(x_train, y_train, x_test)

		# reshape to make the two tensors comparable
		loss = criterion(logits.reshape(-1, 2), y_test.long().reshape(-1))
		loss.backward()
		optimizer.step()
