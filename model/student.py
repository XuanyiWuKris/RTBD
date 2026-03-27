"""
 ARL_EEGModels - A collection of Convolutional Neural Network models for EEG
 Signal Processing and Classification, using Keras and Tensorflow

 Requirements:
    (1) tensorflow == 2.X (as of this writing, 2.0 - 2.3 have been verified
        as working)
 
 To run the EEG/MEG ERP classification sample script, you will also need

    (4) mne >= 0.17.1
    (5) PyRiemann >= 0.2.5
    (6) scikit-learn >= 0.20.1
    (7) matplotlib >= 2.2.3
    
 To use:
    
    (1) Place this file in the PYTHONPATH variable in your IDE (i.e.: Spyder)
    (2) Import the model as
        
        from EEGModels import EEGNet    
        
        model = EEGNet(nb_classes = ..., Chans = ..., Samples = ...)
        
    (3) Then compile and fit the model
    
        model.compile(loss = ..., optimizer = ..., metrics = ...)
        fitted    = model.fit(...)
        predicted = model.predict(...)

 Portions of this project are works of the United States Government and are not
 subject to domestic copyright protection under 17 USC Sec. 105.  Those 
 portions are released world-wide under the terms of the Creative Commons Zero 
 1.0 (CC0) license.  
 
 Other portions of this project are subject to domestic copyright protection 
 under 17 USC Sec. 105.  Those portions are licensed under the Apache 2.0 
 license.  The complete text of the license governing this material is in 
 the file labeled LICENSE.TXT that is a part of this project's official 
 distribution. 
"""

"""
Xuanyi Wu - pytorch implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .cbam import CBAM 


# ============================================================
# L1 MaxNorm Constraint (must be called manually after step)
# ============================================================

class L1MaxNorm:
    def __init__(self, max_value=2.0, dim=0):
        self.max_value = max_value
        self.dim = dim

    def __call__(self, weight):
        with torch.no_grad():
            l1_norm = weight.abs().sum(dim=self.dim, keepdim=True)
            factor = torch.clamp(self.max_value / (1e-7 + l1_norm), max=1.0)
            weight.mul_(factor)


# ============================================================
# Helper Blocks
# ============================================================

class DepthwiseConv2d(nn.Module):
    def __init__(self, in_channels, depth_multiplier, kernel_size,
                 bias=False):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            in_channels * depth_multiplier,
            kernel_size=kernel_size,
            groups=in_channels,
            bias=bias
        )

    def forward(self, x):
        return self.conv(x)


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 padding=0, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=bias
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=bias
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class student(nn.Module):
    def __init__(
        self,
        num_classes,
        C=22,
        T=128,
        S=32,
        dropoutRate=0.5,
        kernLength=64,
        F1=4,
        D=2,
        F2=8,
        normType='l2',
        poolingType='average'
    ):
        super().__init__()
        self.eegnet = EEGNet(nb_classes=num_classes, Chans=C, Samples=T,
            dropoutRate=dropoutRate, kernLength=kernLength, F1=F1, D=D, F2=F2,
            normType=normType, poolingType=poolingType)
        self.smallcwt = CWT_CNN_Small(C=C, num_classes=num_classes, T=T, S=S)

        # dynamically define shape
        self._initialize_fc(C, T, S)
        self.classifier = nn.Linear(self.raw_flatten_dim + self.smallcwt.cwt_flatten_dim, num_classes)

    def _initialize_fc(self, C, T, S):
        with torch.no_grad():

            # Raw branch dummy
            raw_dummy = torch.zeros(1, 1, C, T)
            x = self.eegnet(raw_dummy)
            # x = self.raw_pool(x)
            self.raw_flatten_dim = x.view(1, -1).shape[1]

    def get_channel_num(self):
        # modify this to be dynamic
        return self.eegnet.get_channel_num + self.smallcwt.get_channel_num

    def forward(self, raw, cwt):
        raw = raw.unsqueeze(1)
        x1 = self.eegnet(raw)
        x2 = self.smallcwt(cwt)
        x = torch.cat((x1, x2), dim=1)
        x = self.classifier(x)
        return F.softmax(x, dim=1)

# ============================================================
# EEGNet Main Model
# ============================================================

class EEGNet(nn.Module):
    def __init__(
        self,
        nb_classes,
        Chans=22,
        Samples=128,
        dropoutRate=0.5,
        kernLength=64,
        F1=4,
        D=2,
        F2=8,
        normType='l2',
        poolingType='average'
    ):
        super().__init__()

        self.normType = normType

        # First temporal convolution
        self.conv1 = nn.Conv2d(
            1, F1, (1, kernLength),
            padding=(0, kernLength // 2),
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(F1)

        # Depthwise spatial convolution
        self.depthwise = nn.Conv2d(
            F1,
            F1 * D,
            kernel_size=(Chans, 1),
            groups=F1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)

        self.activation = nn.ELU()

        if poolingType == 'average':
            self.pool1 = nn.AvgPool2d((1, 4))
            self.pool2 = nn.AvgPool2d((1, 8))
        else:
            self.pool1 = nn.MaxPool2d((1, 4))
            self.pool2 = nn.MaxPool2d((1, 8))

        self.dropout = nn.Dropout(dropoutRate)

        # Separable convolution
        self.separable = SeparableConv2d(
            F1 * D, F2, kernel_size=(1, 16),
            padding=(0, 8), bias=False
        )
        self.bn3 = nn.BatchNorm2d(F2)

        # Compute flatten dimension dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, Chans, Samples)
            x = self._forward_features(dummy)
            self.flatten_dim = x.shape[1]

        # self.classifier = nn.Linear(self.flatten_dim, nb_classes)

        if normType == 'l1':
            self.l1_constraint = L1MaxNorm(1.0)
        else:
            self.l1_constraint = None

        # attention distillation
        # self.cbam1 = CBAM(F1)
        # self.cbam2 = CBAM(F2)

    def get_channel_num(self):
        # modify this to be dynamic
        return [4, 8]

    def _forward_features(self, x, is_feat=False):
        # frequency filter
        x = self.conv1(x)
        x1 = self.bn1(x)

        # spatial filter
        x2 = self.depthwise(x1)
        x2 = self.bn2(x2)
        x2 = self.activation(x2)

        # downsampling
        x = self.pool1(x2)
        x = self.dropout(x)

        # mixing feature maps & temporal filter
        x = self.separable(x)
        x = self.bn3(x)
        x = self.activation(x)
        x = self.pool2(x)
        x = self.dropout(x)

        x = torch.flatten(x, 1)

        if is_feat:
            x1 = self.cbam1(x1)
            x2 = self.cbam2(x2)
            return [x1, x2], x
        else:
            return x

    def forward(self, x):
        return self._forward_features(x)

    def apply_constraints(self):
        if self.l1_constraint:
            self.l1_constraint(self.depthwise.weight)


class CWT_CNN_Small(nn.Module):
    def __init__(self, C=22, num_classes=4, T=32, S=None, dropout=0.1):
        super().__init__()
        self.conv1 = SeparableConv2d(C, 15, (3,3), padding=(1,1))
        self.conv2 = SeparableConv2d(15, 8, (3,3), padding=(1,1))
        self.pool = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.cwt_dropout = nn.Dropout(dropout)
        self._initialize_fc(C, T, S)      
        # self.fc = nn.Linear(self.cwt_flatten_dim, num_classes)  

        # attention distillation
        self.cbam1 = CBAM(15)
        self.cbam2 = CBAM(8)

    def _initialize_fc(self, C, T, S):
        with torch.no_grad():
            # CWT branch dummy
            cwt_dummy = torch.zeros(1, C, S, T)
            y = F.elu(self.conv1(cwt_dummy)); y = self.pool(y)
            # y = self.cwt_pool(y)
            y = F.elu(self.conv2(y)); y = self.pool(y)
            y = self.global_pool(y)
            # y = self.cwt_pool(y)
            self.cwt_flatten_dim = y.view(1, -1).shape[1]

    def get_channel_num(self):
        return [15,8]
    
    def forward(self, x, is_feat=False):
        x1 = F.elu(self.conv1(x)) 
        x1 = self.pool(x1)
        x2 = F.elu(self.conv2(x1))
        x2 = self.pool(x2)
        # x = F.elu(self.conv3(x))
        x2 = self.cwt_dropout(x2)
        x = self.global_pool(x2).view(x2.size(0), -1)

        if is_feat:
            x1 = self.cbam1(x1)
            x2 = self.cbam2(x2)
            return [x1, x2], x
        else:
            return x


# ============================================================
# EEGNet Dilated Version
# ============================================================

class EEGNet_Dilated(nn.Module):
    def __init__(self, nb_classes, Chans=64, Samples=128,
                 dropoutRate=0.5, kernLength=64,
                 F1=8, D=2, F2=16):

        super().__init__()

        self.conv_dilations = nn.ModuleList([
            nn.Conv2d(1, F1 // 4, (1, kernLength),
                      padding=(0, kernLength // 2),
                      dilation=(1, d))
            for d in [1, 2, 4, 6]
        ])

        self.bn1 = nn.BatchNorm2d(F1)

        self.depthwise = nn.Conv2d(
            F1, F1 * D,
            kernel_size=(Chans, 1),
            groups=F1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)

        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout = nn.Dropout(dropoutRate)

        self.separable = SeparableConv2d(
            F1 * D, F2, kernel_size=(1, 16),
            padding=(0, 8)
        )
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))

        with torch.no_grad():
            dummy = torch.zeros(1, 1, Chans, Samples)
            x = self._forward_features(dummy)
            self.flatten_dim = x.shape[1]

        self.fc = nn.Linear(self.flatten_dim, nb_classes)

    def _forward_features(self, x):
        x = torch.cat([conv(x) for conv in self.conv_dilations], dim=1)
        x = self.bn1(x)

        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.dropout(x)

        x = self.separable(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.dropout(x)

        return torch.flatten(x, 1)

    def forward(self, x):
        x = self._forward_features(x)
        return F.softmax(self.fc(x), dim=1)


# ============================================================
# EEGNet Swapped Version
# ============================================================

class EEGNet_Swapped(EEGNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Replace separable with swapped structure
        self.separable = nn.Sequential(
            nn.Conv2d(self.depthwise.out_channels,
                      self.classifier.in_features,
                      kernel_size=1,
                      bias=False),
            nn.Conv2d(self.classifier.in_features,
                      self.classifier.in_features,
                      kernel_size=(1, 16),
                      padding=(0, 8),
                      groups=self.classifier.in_features,
                      bias=False)
        )


# ============================================================
# EEGNet Reduced Version
# ============================================================

class EEGNet_Reduced(EEGNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.reduction = nn.Conv2d(
            self.depthwise.out_channels,
            self.depthwise.out_channels // 2,
            kernel_size=1,
            bias=False
        )

    def _forward_features(self, x):
        x = super()._forward_features(x)
        return x
