"""CRNN architecture: CNN backbone -> 2-layer BiLSTM -> linear head (log-softmax for CTC).

Copied from the training notebook without changes to layer names or shapes, so that the
`best.pt` state dict loads with `strict=True`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .charset import NUM_CLASSES


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CNNBackbone(nn.Module):
    """Input (B,1,32,W) -> Output (B,512,1,W//4)"""

    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(ConvBnRelu(1, 64), ConvBnRelu(64, 64), nn.MaxPool2d(2, 2))
        self.block2 = nn.Sequential(ConvBnRelu(64, 128), ConvBnRelu(128, 128), nn.MaxPool2d(2, 2))
        self.block3 = nn.Sequential(ConvBnRelu(128, 256), ConvBnRelu(256, 256), ConvBnRelu(256, 256),
                                    nn.MaxPool2d((2, 1), (2, 1)))
        self.block4 = nn.Sequential(ConvBnRelu(256, 512), ConvBnRelu(512, 512), ConvBnRelu(512, 512),
                                    nn.MaxPool2d((4, 1), (4, 1)))

    def forward(self, x):
        return self.block4(self.block3(self.block2(self.block1(x))))


class CRNN(nn.Module):
    def __init__(self, num_classes=None, rnn_hidden=None, rnn_layers=None, rnn_dropout=None):
        super().__init__()
        num_classes = num_classes or NUM_CLASSES
        rnn_hidden = rnn_hidden or config.RNN_HIDDEN
        rnn_layers = rnn_layers or config.RNN_LAYERS
        rnn_dropout = config.RNN_DROPOUT if rnn_dropout is None else rnn_dropout

        self.cnn = CNNBackbone()
        self.rnn = nn.LSTM(input_size=512, hidden_size=rnn_hidden, num_layers=rnn_layers,
                           dropout=rnn_dropout if rnn_layers > 1 else 0.0,
                           bidirectional=True, batch_first=False)
        self.head = nn.Linear(rnn_hidden * 2, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: (B,1,H,W) -> log_probs (T,B,num_classes)"""
        feat = self.cnn(x)                         # (B,512,1,T)
        B, C, H, T = feat.shape
        assert H == 1, f"Height after CNN should be 1, got {H}"
        feat = feat.squeeze(2).permute(2, 0, 1)    # (T,B,512)
        feat, _ = self.rnn(feat)                   # (T,B,2*hidden)
        return F.log_softmax(self.head(feat), dim=2)
