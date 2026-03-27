# CWTCNN.py
# Dual-branch CWT-CNN model for Motor Imagery EEG classification

import torch
import torch.nn as nn
import torch.nn.functional as F
from cbam import CBAM 

class CWT_CNN(nn.Module):
    """
    Dual-branch CNN:
        Branch 1: Raw EEG waveform
        Branch 2: CWT scalogram
        Fusion + Classification

    Expected Inputs:
        raw_x : (B, 1, channels, time)
        cwt_x : (B, channels, scales, time)
    """

    def __init__(
        self,
        num_channels: int,
        num_time: int,
        num_scales: int,
        num_classes: int,
        wavelet_params: dict = None,
        dropout: float = 0.5,
    ):
        super(CWT_CNN, self).__init__()

        self.wavelet_params = wavelet_params

        # ======================================================
        # ----------- Branch 1: Raw EEG waveform --------------
        # ======================================================

        self.raw_conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=(1, 3),
            stride=(1, 1),
            padding=(0, 1)
        )
        self.raw_bn1 = nn.BatchNorm2d(32)

        self.raw_conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=(10, 1),
            stride=(2, 1),
            padding=(4, 0)
        )
        self.raw_bn2 = nn.BatchNorm2d(64)

        self.raw_conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=(11, 1),
            stride=(1, 1),
            padding=(0, 0)
        )
        self.raw_bn3 = nn.BatchNorm2d(128)

        self.raw_pool = nn.MaxPool2d((1, 4))
        self.raw_dropout = nn.Dropout(dropout)

        # ======================================================
        # ----------- Branch 2: CWT scalogram -----------------
        # ======================================================

        self.cwt_conv1 = nn.Conv2d(
            in_channels=num_channels,
            out_channels=32,
            kernel_size=(5, 5),
            stride=(2, 2),
            padding=(2, 2)
        )
        self.cwt_bn1 = nn.BatchNorm2d(32)

        self.cwt_conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=(5, 5),
            stride=(2, 2),
            padding=(2, 2)
        )
        self.cwt_bn2 = nn.BatchNorm2d(64)

        # self.cwt_pool = nn.MaxPool2d(2)
        self.cwt_dropout = nn.Dropout(dropout)

        # Dynamically compute flatten sizes
        self._initialize_fc(num_channels, num_time, num_scales)

        # ======================================================
        # Fusion + Classification
        # ======================================================

        fusion_dim = self.raw_flatten_dim + self.cwt_flatten_dim

        self.fc1 = nn.Linear(fusion_dim, 256)
        self.fc2 = nn.Linear(256, num_classes)

        self.dropout = nn.Dropout(dropout)

        # attention distillation
        self.cbam_raw1 = CBAM(32)
        self.cbam_raw2 = CBAM(128)
        self.cbam_cwt1 = CBAM(32)
        self.cbam_cwt2 = CBAM(64)

    def _initialize_fc(self, C, T, S):
        with torch.no_grad():

            # Raw branch dummy
            raw_dummy = torch.zeros(1, 1, C, T)
            x = F.elu(self.raw_bn1(self.raw_conv1(raw_dummy)))
            x = F.elu(self.raw_bn2(self.raw_conv2(x)))
            # x = self.raw_pool(x)
            x = F.elu(self.raw_bn3(self.raw_conv3(x)))
            self.raw_flatten_dim = x.view(1, -1).shape[1]

            # CWT branch dummy
            cwt_dummy = torch.zeros(1, C, S, T)
            y = F.elu(self.cwt_bn1(self.cwt_conv1(cwt_dummy)))
            # y = self.cwt_pool(y)
            y = F.elu(self.cwt_bn2(self.cwt_conv2(y)))
            # y = self.cwt_pool(y)
            self.cwt_flatten_dim = y.view(1, -1).shape[1]
    
    def get_channel_num(self):
        # modify this to be dynamic
        return [32, 128, 32, 64]

    def forward(self, raw_x, cwt_x, is_feat=False):
        
        # =========================
        # Raw EEG branch
        # =========================
        raw_x = raw_x.unsqueeze(1)
        # frequency filter
        raw_x1 = F.elu(self.raw_bn1(self.raw_conv1(raw_x)))
        # spatial filter
        raw_x2 = F.elu(self.raw_bn2(self.raw_conv2(raw_x1)))
        # x = self.raw_pool(x)
        raw_x2 = self.raw_dropout(raw_x2)
        # additional spatial filter - increase dimension of span - merge channels
        raw_x2 = F.elu(self.raw_bn3(self.raw_conv3(raw_x2)))
        # additional maxpooling - adding (loca) invariance and fit to EEGNet's shape
        raw_x2 = self.raw_pool(raw_x2)
        raw_out = torch.flatten(raw_x2, start_dim=1)

        # =========================
        # CWT branch
        # =========================
        cwt_x1 = F.elu(self.cwt_bn1(self.cwt_conv1(cwt_x)))
        # y = self.cwt_pool(y)
        cwt_x2 = F.elu(self.cwt_bn2(self.cwt_conv2(cwt_x1)))
        # y = self.cwt_pool(y)
        cwt_x2 = self.cwt_dropout(cwt_x2)
        cwt_out = torch.flatten(cwt_x2, start_dim=1)

        # =========================
        # Fusion
        # =========================
        fused = torch.cat((raw_out, cwt_out), dim=1)

        fused = F.relu(self.fc1(fused))
        fused = self.dropout(fused)
        out = self.fc2(fused)

        if is_feat:
                raw_x1 = self.cbam_raw1(raw_x1)
                raw_x2 = self.cbam_raw1(raw_x2)
                cwt_x1 = self.cbam_raw1(cwt_x1)
                cwt_x2 = self.cbam_raw1(cwt_x2)
                return  [raw_x1, raw_x2, cwt_x1, cwt_x2], F.softmax(out, dim=1)
        else:
            return F.softmax(out, dim=1)

# ----------------------------------------------------------
# Factory builder
# ----------------------------------------------------------

def build_dual_cwt_cnn(
    num_channels: int,
    num_time: int,
    num_scales: int,
    num_classes: int,
    center_frequency: float,
    bandwidth: float,
    scales: list,
    dropout: float = 0.5,
):

    wavelet_params = {
        "center_frequency": center_frequency,
        "bandwidth": bandwidth,
        "scales": scales
    }

    model = CWT_CNN(
        num_channels=num_channels,
        num_time=num_time,
        num_scales=num_scales,
        num_classes=num_classes,
        wavelet_params=wavelet_params,
        dropout=dropout,
    )

    return model
