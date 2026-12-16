import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os


plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['font.sans-serif']=['Microsoft YaHei']


def generate_vibration_data(time_steps=1000, noise_level=0.1):
    """
    生成含振动的加速度信号：
    - 正常运动：正弦曲线叠加小噪声
    - 异常振动：随机注入高频冲击（模拟机械抖振）
    """
    t = np.linspace(0, 10 * time_steps / 1000, time_steps)
    # 基础运动加速度（正弦模拟）
    base_acc = np.sin(2 * np.pi * 1 * t) + 0.5 * np.cos(2 * np.pi * 3 * t)
    # 注入异常振动（10% 概率出现高频冲击）
    for i in range(time_steps):
        if np.random.random() < 0.1:
            base_acc[i] += 2 * np.random.randn()  # 高频冲击
    # 添加测量噪声
    noisy_acc = base_acc + noise_level * np.random.randn(time_steps)
    return t, noisy_acc


class VibrationCNN(nn.Module):
    CONV_OUT_CHANNELS: int = 16
    CONV_KERNEL_SIZE: int = 9
    CONV_PADDING: int = 4
    FEATURES_COUNT: int = 10

    def __init__(self, input_length: int = 1000):
        super().__init__()

        conv_out_size = input_length + 2 * self.CONV_PADDING - self.CONV_KERNEL_SIZE + 1
        flatten_size = self.CONV_OUT_CHANNELS * (conv_out_size // 2)

        self.encoder = nn.Sequential(
            nn.Conv1d(
                1, self.CONV_OUT_CHANNELS, self.CONV_KERNEL_SIZE,
                padding=self.CONV_PADDING
            ),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2),
            nn.Flatten(),
            nn.Linear(flatten_size, self.FEATURES_COUNT)
        )

        self.decoder = nn.Sequential(
            nn.Linear(self.FEATURES_COUNT, flatten_size),
            nn.Unflatten(1, (self.CONV_OUT_CHANNELS, flatten_size // self.CONV_OUT_CHANNELS)),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReLU(),
            nn.ConvTranspose1d(
                self.CONV_OUT_CHANNELS, 1, self.CONV_KERNEL_SIZE,
                padding=self.CONV_PADDING
            )
        )

    def forward(self, x: torch.Tensor):
        features = self.encoder(x)
        reconstructed = self.decoder(features)
        return features, reconstructed


def main():
    model_path = 'model_weights.pth'
    train_required = True
    epochs = 100
    signal_length = 1000
    sequence_length = 200
    sequence_stride = 20
    batch_size = 128
    print_interval = 1 if epochs <= 10 else 10

    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(f'Using device: {device}')

    # Model
    model = VibrationCNN(sequence_length).to(device)
    criterion = nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    if not train_required and os.path.isfile(model_path):
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)

    if train_required:
        # Prepare dataset
        signal_sequences: list[np.ndarray] = []
        t, signal = generate_vibration_data(signal_length * 50)
        for start_index in range(0, len(signal) - sequence_length + 1, sequence_stride):
            signal_sequences.append(signal[start_index : start_index + sequence_length])

        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(np.array(signal_sequences)).float().unsqueeze(1)
        )
        data_loader = torch.utils.data.DataLoader(dataset, batch_size, shuffle=True, pin_memory=use_cuda)

        # Train
        loss_history: list = []
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            total_count = 0
            for (batch, ) in data_loader:
                optimizer.zero_grad()
                batch = batch.to(device, non_blocking=True)
                features, reconstructed = model(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch.size(0)
                total_count += batch.size(0)

            # print loss
            average_loss = total_loss / total_count
            loss_history.append(average_loss)
            if (epoch + 1) % print_interval == 0:
                print(f"Epoch [{epoch + 1}/{epochs}]: Ave. Loss = {average_loss:.6f}")

    # Helper function to evaluate model
    def evaluate_model(signal: np.ndarray):
        signal_length = len(signal)
        reconstructed_signal = np.zeros_like(signal)
        total_loss = 0
        total_count = 0

        with torch.no_grad():
            for start_index in range(0, signal_length - sequence_length + 1, sequence_length):
                batch_signal = signal[start_index : start_index + sequence_length]
                batch_tensor = torch.from_numpy(batch_signal).float().unsqueeze(0).unsqueeze(1)
                batch_tensor = batch_tensor.to(device, non_blocking=True)
                features, reconstructed = model(batch_tensor)
                reconstructed_signal[start_index : start_index + sequence_length] = reconstructed.cpu().squeeze().numpy()

                loss = criterion(reconstructed, batch_tensor)
                total_loss += loss.item() * batch_tensor.size(0)
                total_count += batch_tensor.size(0)

        average_loss = total_loss / total_count
        return reconstructed_signal, average_loss

    # Reconstruct original signal
    model.eval()
    # t, test_signal = t[0 : signal_length], signal[0 : signal_length]
    t, test_signal = generate_vibration_data(signal_length)
    reconstructed_signal, average_loss = evaluate_model(test_signal)
    print(f'Average Loss: {average_loss}')

    # Save model
    if train_required:
        torch.save(model.state_dict(), model_path)

    # Plot Ave. Loss
    if train_required:
        plt.figure(figsize=(10, 3))
        plt.semilogy(loss_history)
        plt.xlim(0, len(loss_history))
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Average Loss')

    ylim_top = max(max(test_signal), max(reconstructed_signal)) * 1.1
    ylim_bottom = min(min(test_signal), min(reconstructed_signal)) * 1.1

    # Original signals
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t, test_signal)
    plt.xlim(t[0], t[-1])
    plt.ylim(ylim_bottom, ylim_top)
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration (m/s²)')
    plt.title('Original Signal')

    # Reconsturcted signals
    plt.subplot(2, 1, 2)
    plt.plot(t, reconstructed_signal)
    plt.xlim(t[0], t[-1])
    plt.ylim(ylim_bottom, ylim_top)
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration (m/s²)')
    plt.title('Reconstructed Signal')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
