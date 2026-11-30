"""Small CPU PyTorch regressor. Validation chooses the checkpoint; test is unseen."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn


def make_network(input_size, hidden):
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(input_size, width), nn.ReLU()])
        input_size = width
    layers.append(nn.Linear(input_size, 1))  # Linear output: negative returns are possible.
    return nn.Sequential(*layers)


def train_network(x_train, y_train, x_validation, y_validation, hidden=(32, 16),
                  learning_rate=0.001, epochs=60, batch_size=128, seed=42, progress=None):
    if not hidden or len(hidden) > 4 or any(type(n) is not int or not 1 <= n <= 256 for n in hidden):
        raise ValueError('Use 1–4 hidden layers, each with 1–256 neurons.')
    if not np.isfinite(learning_rate) or not 0 < learning_rate <= 0.1:
        raise ValueError('Learning rate must be between 0 and 0.1.')
    if not 1 <= epochs <= 1000 or not 1 <= batch_size <= 4096:
        raise ValueError('Use 1–1000 epochs and batch size 1–4096.')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = make_network(x_train.shape[1], hidden)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    tx, ty, vx, vy = [torch.as_tensor(a, dtype=torch.float32) for a in
                      [x_train, y_train.reshape(-1, 1), x_validation, y_validation.reshape(-1, 1)]]
    history, best_loss, best_epoch, best_state = [], float('inf'), 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        # Shuffle minibatches only AFTER the chronological split. No validation/test rows enter training.
        order = torch.randperm(len(tx), generator=generator)
        for start in range(0, len(tx), batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(net(tx[idx]), ty[idx])
            if not torch.isfinite(loss):
                raise ValueError('Training diverged. Reduce the learning rate or check extreme input values.')
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            training_loss = loss_fn(net(tx), ty).item()
            validation_loss = loss_fn(net(vx), vy).item()
        if not np.isfinite([training_loss, validation_loss]).all():
            raise ValueError('Nonfinite loss. Check data or reduce the learning rate.')
        history.append({'epoch': epoch, 'train_mse': training_loss, 'validation_mse': validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch, best_state = validation_loss, epoch, deepcopy(net.state_dict())
        if progress:
            progress(history.copy())
    net.load_state_dict(best_state)
    return net, history, best_epoch


def predict(net, values):
    net.eval()
    with torch.no_grad():
        return net(torch.as_tensor(values, dtype=torch.float32)).numpy().ravel().astype(float)
