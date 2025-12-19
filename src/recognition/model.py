import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(identity)
        out = F.relu(out + identity, inplace=True)
        return out

class ResNetFeatureExtractor(nn.Module):
    """
    Input:  [B, 1, 32, 128]
    Output: [B, C, H', W'] with H' ~= 1-4 depending on pooling config
    """
    def __init__(self, in_ch=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Stage 1: keep resolution
        self.layer1 = nn.Sequential(
            BasicBlock(64, 64, stride=1),
            BasicBlock(64, 64, stride=1),
        )
        # Downsample (H/2, W/2)
        self.pool1 = nn.MaxPool2d(2, 2)  # 32x128 -> 16x64

        # Stage 2
        self.layer2 = nn.Sequential(
            BasicBlock(64, 128, stride=1),
            BasicBlock(128, 128, stride=1),
        )
        self.pool2 = nn.MaxPool2d(2, 2)  # 16x64 -> 8x32

        # Stage 3 (keep W, reduce H only)
        self.layer3 = nn.Sequential(
            BasicBlock(128, 256, stride=1),
            BasicBlock(256, 256, stride=1),
            BasicBlock(256, 256, stride=1),
        )
        self.pool3 = nn.MaxPool2d(kernel_size=(2,1), stride=(2,1))  # 8x32 -> 4x32

        # Stage 4 (reduce H again to 2 or 1)
        self.layer4 = nn.Sequential(
            BasicBlock(256, 512, stride=1),
            BasicBlock(512, 512, stride=1),
        )
        self.pool4 = nn.MaxPool2d(kernel_size=(2,1), stride=(2,1))  # 4x32 -> 2x32

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.pool1(x)
        x = self.layer2(x); x = self.pool2(x)
        x = self.layer3(x); x = self.pool3(x)
        x = self.layer4(x); x = self.pool4(x)
        return x  # [B, 512, 2, 32]

class ResNetCRNN(nn.Module):
    def __init__(self, num_classes: int, in_ch: int = 1, hidden_size: int = 512, rnn_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.feat = ResNetFeatureExtractor(in_ch=in_ch)

        # After feature extractor: [B, C=512, H=2, W=32]
        # We flatten C*H as feature size, time steps = W
        self.rnn = nn.LSTM(
            input_size=512 * 2,
            hidden_size=hidden_size,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if rnn_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        x = self.feat(x)                 # [B, 512, 2, W]
        B, C, H, W = x.shape
        x = x.permute(0, 3, 1, 2)        # [B, W, C, H]
        x = x.reshape(B, W, C * H)       # [B, W, 1024]
        x, _ = self.rnn(x)               # [B, W, 2*hidden]
        x = self.fc(x)                   # [B, W, num_classes]
        return x
