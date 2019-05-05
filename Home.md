import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable





import math
import os

import numpy as np
import torch
from torch.nn import ReplicationPad3d


def get_padding_shape(filter_shape, stride):
    def _pad_top_bottom(filter_dim, stride_val):
        pad_along = max(filter_dim - stride_val, 0)
        pad_top = pad_along // 2
        pad_bottom = pad_along - pad_top
        return pad_top, pad_bottom

    padding_shape = []
    for filter_dim, stride_val in zip(filter_shape, stride):
        pad_top, pad_bottom = _pad_top_bottom(filter_dim, stride_val)
        padding_shape.append(pad_top)
        padding_shape.append(pad_bottom)
    depth_top = padding_shape.pop(0)
    depth_bottom = padding_shape.pop(0)
    padding_shape.append(depth_top)
    padding_shape.append(depth_bottom)

    return tuple(padding_shape)


def simplify_padding(padding_shapes):
    all_same = True
    padding_init = padding_shapes[0]
    for pad in padding_shapes[1:]:
        if pad != padding_init:
            all_same = False
    return all_same, padding_init


class Unit3Dpy(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=(1, 1, 1),
                 stride=(1, 1, 1),
                 activation='relu',
                 padding='SAME',
                 use_bias=False,
                 use_bn=True):
        super(Unit3Dpy, self).__init__()

        self.padding = padding
        self.activation = activation
        self.use_bn = use_bn
        if padding == 'SAME':
            padding_shape = get_padding_shape(kernel_size, stride)
            simplify_pad, pad_size = simplify_padding(padding_shape)
            self.simplify_pad = simplify_pad
        elif padding == 'VALID':
            padding_shape = 0
        else:
            raise ValueError(
                'padding should be in [VALID|SAME] but got {}'.format(padding))

        if padding == 'SAME':
            if not simplify_pad:
                self.pad = torch.nn.ConstantPad3d(padding_shape, 0)
                self.conv3d = torch.nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=stride,
                    bias=use_bias)
            else:
                self.conv3d = torch.nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=stride,
                    padding=pad_size,
                    bias=use_bias)
        elif padding == 'VALID':
            self.conv3d = torch.nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding_shape,
                stride=stride,
                bias=use_bias)
        else:
            raise ValueError(
                'padding should be in [VALID|SAME] but got {}'.format(padding))

        if self.use_bn:
            self.batch3d = torch.nn.BatchNorm3d(out_channels)

        if activation == 'relu':
            self.activation = torch.nn.functional.relu

    def forward(self, inp):
        if self.padding == 'SAME' and self.simplify_pad is False:
            inp = self.pad(inp)
        out = self.conv3d(inp)
        if self.use_bn:
            out = self.batch3d(out)
        if self.activation is not None:
            out = torch.nn.functional.relu(out)
        return out


class MaxPool3dTFPadding(torch.nn.Module):
    def __init__(self, kernel_size, stride=None, padding='SAME'):
        super(MaxPool3dTFPadding, self).__init__()
        if padding == 'SAME':
            padding_shape = get_padding_shape(kernel_size, stride)
            self.padding_shape = padding_shape
            self.pad = torch.nn.ConstantPad3d(padding_shape, 0)
        self.pool = torch.nn.MaxPool3d(kernel_size, stride, ceil_mode=True)

    def forward(self, inp):
        inp = self.pad(inp)
        out = self.pool(inp)
        return out


class Mixed(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Mixed, self).__init__()
        # Branch 0
        self.branch_0 = Unit3Dpy(
            in_channels, out_channels[0], kernel_size=(1, 1, 1))

        # Branch 1
        branch_1_conv1 = Unit3Dpy(
            in_channels, out_channels[1], kernel_size=(1, 1, 1))
        branch_1_conv2 = Unit3Dpy(
            out_channels[1], out_channels[2], kernel_size=(3, 3, 3))
        self.branch_1 = torch.nn.Sequential(branch_1_conv1, branch_1_conv2)

        # Branch 2
        branch_2_conv1 = Unit3Dpy(
            in_channels, out_channels[3], kernel_size=(1, 1, 1))
        branch_2_conv2 = Unit3Dpy(
            out_channels[3], out_channels[4], kernel_size=(3, 3, 3))
        self.branch_2 = torch.nn.Sequential(branch_2_conv1, branch_2_conv2)

        # Branch3
        branch_3_pool = MaxPool3dTFPadding(
            kernel_size=(3, 3, 3), stride=(1, 1, 1), padding='SAME')
        branch_3_conv2 = Unit3Dpy(
            in_channels, out_channels[5], kernel_size=(1, 1, 1))
        self.branch_3 = torch.nn.Sequential(branch_3_pool, branch_3_conv2)

    def forward(self, inp):
        out_0 = self.branch_0(inp)
        out_1 = self.branch_1(inp)
        out_2 = self.branch_2(inp)
        out_3 = self.branch_3(inp)
        out = torch.cat((out_0, out_1, out_2, out_3), 1)
        return out


class VideoNet(nn.Module):
    def __init__(self,modality='rgb',dev=8):
        super(VideoNet, self).__init__()
        if modality == 'rgb':
            in_channels = 3
        elif modality == 'flow':
            in_channels = 2
        else:
            raise ValueError(
                '{} not among known modalities [rgb|flow]'.format(modality))
        conv3d_1a_7x7 = Unit3Dpy(
            out_channels=64//dev,
            in_channels=in_channels,
            kernel_size=(7, 7, 7),
            stride=(2, 2, 2),
            padding='SAME')
        # 1st conv-pool
        self.conv3d_1a_7x7 = conv3d_1a_7x7
        self.maxPool3d_2a_3x3 = MaxPool3dTFPadding(
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding='SAME')
        # conv conv
        conv3d_2b_1x1 = Unit3Dpy(
            out_channels=64//dev,
            in_channels=64//dev,
            kernel_size=(1, 1, 1),
            padding='SAME')
        self.conv3d_2b_1x1 = conv3d_2b_1x1
        conv3d_2c_3x3 = Unit3Dpy(
            out_channels=192//dev,
            in_channels=64//dev,
            kernel_size=(3, 3, 3),
            padding='SAME')
        self.conv3d_2c_3x3 = conv3d_2c_3x3
        self.maxPool3d_3a_3x3 = MaxPool3dTFPadding(
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding='SAME')

        # Mixed_3b
        self.mixed_3b = Mixed(192//dev, [64//dev, 96//dev, 128//dev, 16//dev, 32//dev, 32//dev])
        self.mixed_3c = Mixed(256//dev, [128//dev, 128//dev, 192//dev, 32//dev, 96//dev, 64//dev])

        self.maxPool3d_4a_3x3 = MaxPool3dTFPadding(
            kernel_size=(3, 3, 3), stride=(2, 2, 2), padding='SAME')
        # Mixed 4
        self.mixed_4b = Mixed(480//dev, [192//dev, 96//dev, 208//dev, 16//dev, 48//dev, 64//dev])
        self.mixed_4c = Mixed(512//dev, [160//dev, 112//dev, 224//dev, 24//dev, 64//dev, 64//dev])
        self.mixed_4d = Mixed(512//dev, [128//dev, 128//dev, 256//dev, 24//dev, 64//dev, 64//dev])
        self.mixed_4e = Mixed(512//dev, [112//dev, 144//dev, 288//dev, 32//dev, 64//dev, 64//dev])
        self.mixed_4f = Mixed(528//dev, [256//dev, 160//dev, 320//dev, 32//dev, 128//dev, 128//dev])

        # self.maxPool3d_5a_2x2 = MaxPool3dTFPadding(
        #     kernel_size=(2, 2, 2), stride=(2, 2, 2), padding='SAME')
        # # Mixed 5
        # self.mixed_5b = Mixed(832//dev, [256//dev, 160//dev, 320//dev, 32//dev, 128//dev, 128//dev])
        # self.mixed_5c = Mixed(832//dev, [384//dev, 192//dev, 384//dev, 48//dev, 128//dev, 128//dev])

        # self.avg_pool = torch.nn.AvgPool3d((2, 7, 7), (1, 1, 1))      

        self.maxPool3d_5a_2x2_p = MaxPool3dTFPadding(
            kernel_size=(1, 2, 2), stride=(1, 2, 2), padding='SAME')
        # Mixed 5
        self.mixed_5b_p = Mixed(832//dev, [256//dev, 160//dev, 320//dev, 32//dev, 128//dev, 128//dev])
        self.mixed_5c_p = Mixed(832//dev, [384//dev, 192//dev, 384//dev, 48//dev, 128//dev, 128//dev])

        #self.avg_pool_p = torch.nn.AvgPool3d((1, 7, 7), (1, 1, 1))            

    def forward(self, inp):
        # print("inp:",inp.size())
        out = self.conv3d_1a_7x7(inp)
        # print("out1:",out.size())
        out = self.maxPool3d_2a_3x3(out)
        # print("out2:",out.size())
        out = self.conv3d_2b_1x1(out)
        # print("out3:",out.size())
        out = self.conv3d_2c_3x3(out)
        # print("out4:",out.size())
        out = self.maxPool3d_3a_3x3(out)
        # print("out5:",out.size())
        out = self.mixed_3b(out)
        # print("out6:",out.size())
        out = self.mixed_3c(out)
        # print("out7:",out.size())
        out = self.maxPool3d_4a_3x3(out)
        # print("out8:",out.size())
        out = self.mixed_4b(out)
        # print("out9:",out.size())
        out = self.mixed_4c(out)
        # print("out10:",out.size())
        out = self.mixed_4d(out)
        # print("out11:",out.size())
        out = self.mixed_4e(out)
        # print("out12:",out.size())
        out = self.mixed_4f(out)
        # print("out13:",out.size())
        out = self.maxPool3d_5a_2x2_p(out)
        # print("out14:",out.size())
        out = self.mixed_5b_p(out)
        # print("out15:",out.size())
        out = self.mixed_5c_p(out)
        # print("out16:",out.size())
        # out = self.avg_pool_p(out)
        # print("out17:",out.size())
        out = nn.AdaptiveAvgPool3d(1)(out)
        # print("AdaptiveAvgPool3d:",out.size())
        out = out.view(-1, out.size(1))
        # print("out.view:",out.size())
        return out


class I3D(torch.nn.Module):
    def __init__(self,
                 num_classes,
                 modality='rgb',
                 dropout_prob=0.5,
                 name='inception'):
        super(I3D, self).__init__()

        self.name = name
        self.num_classes = num_classes

        self.modality = modality




        self.VideoNet = VideoNet(modality=modality,dev=4)
        self.VideoNet2_1 = VideoNet(modality=modality,dev=2)
        self.VideoNet4_1 = VideoNet(modality=modality,dev=2)
        # self.VideoNet4_2 = VideoNet(modality=modality)
        self.VideoNet8_1 = VideoNet(modality=modality,dev=1)
        # self.VideoNet8_2 = VideoNet(modality=modality)
        # self.VideoNet8_3 = VideoNet(modality=modality)
        #self.VideoNet16_1 = VideoNet(modality=modality,dev=1)
        # self.VideoNet16_2 = VideoNet(modality=modality)
        # self.VideoNet16_3 = VideoNet(modality=modality)
        # self.VideoNet16_4 = VideoNet(modality=modality)

        self.dropout = torch.nn.Dropout(dropout_prob)
        # self.conv3d_0c_1x1_t = Unit3Dpy(
        #     in_channels=1024,
        #     #in_channels=832,
        #     out_channels=self.num_classes,
        #     kernel_size=(1, 1, 1),
        #     activation=None,
        #     use_bias=True,
        #     use_bn=False)
        
        self.fc = nn.Linear(256+512+512+1024, self.num_classes, bias=False)
        self.softmax = torch.nn.Softmax(1)

    def forward(self, inp):
        # Preprocessing
        # inp = inp[:, :, ::8, :, :]
        VideoNet1 = self.VideoNet(inp)
        VideoNet2_1 = self.VideoNet2_1(inp[:, :, ::2, :, :])
        VideoNet4_1 = self.VideoNet4_1(inp[:, :, ::4, :, :])
        #VideoNet4_2 = self.VideoNet4_2(inp[:, :, ::8, :, :])
        VideoNet8_1 = self.VideoNet8_1(inp[:, :, ::8, :, :])
        # VideoNet8_2 = self.VideoNet8_2(inp[:, :, ::8, :, :])
        # VideoNet8_3 = self.VideoNet8_3(inp[:, :, ::8, :, :])
        #VideoNet16_1 = self.VideoNet16_1(inp[:, :, ::8, :, :])
        # VideoNet16_2 = self.VideoNet16_2(inp[:, :, ::16, :, :])
        # VideoNet16_3 = self.VideoNet16_3(inp[:, :, ::16, :, :])
        # VideoNet16_4 = self.VideoNet16_4(inp[:, :, ::16, :, :])

        # print("VideoNet1:",VideoNet1.size())
        # print("VideoNet2_1:",VideoNet2_1.size())
        # print("VideoNet4_1:",VideoNet4_1.size())
        # print("VideoNet4_2:",VideoNet4_2.size())
        # print("VideoNet8_1:",VideoNet8_1.size())
        # print("VideoNet8_2:",VideoNet8_2.size())
        #print("VideoNet8_3:",VideoNet16_1.size())
        # print("VideoNet16_1:",VideoNet16_1.size())
        # print("VideoNet16_2:",VideoNet16_2.size())
        # print("VideoNet16_3:",VideoNet16_3.size())
        # print("VideoNet16_4:",VideoNet16_4.size()) 

        # x = VideoNet4_1+VideoNet4_2
        # y = VideoNet8_1+VideoNet8_2+VideoNet8_3
        # z = VideoNet16_1+VideoNet16_2+VideoNet16_3+VideoNet16_4

        # print("x:",x.size())
        # print("y:",y.size())
        # print("z:",z.size()) 

        out = torch.cat([VideoNet1, VideoNet2_1,VideoNet4_1,VideoNet8_1],dim=1)
        # print("torch.cat:",out.size())
        out = self.dropout(out)
        # print("dropout:",out.size())
        # out = self.conv3d_0c_1x1_t(out)
        out = self.fc(out)
        # print("out18:",out.size())
        # out = out.squeeze(3)
        # print("out19:",out.size())
        # out = out.squeeze(3)
        # print("out20:",out.size())
        # out = out.mean(2)
        # print("out21:",out.size())
        out_logits = out
        # print("out22:",out.size())
        out = self.softmax(out_logits)
        # print("out23:",out.size())
        return out, out_logits

    def load_tf_weights(self, sess):
        state_dict = {}
        if self.modality == 'rgb':
            prefix = 'RGB/inception_i3d'
        elif self.modality == 'flow':
            prefix = 'Flow/inception_i3d'
        load_conv3d(state_dict, 'conv3d_1a_7x7', sess,
                    os.path.join(prefix, 'Conv3d_1a_7x7'))
        load_conv3d(state_dict, 'conv3d_2b_1x1', sess,
                    os.path.join(prefix, 'Conv3d_2b_1x1'))
        load_conv3d(state_dict, 'conv3d_2c_3x3', sess,
                    os.path.join(prefix, 'Conv3d_2c_3x3'))

        load_mixed(state_dict, 'mixed_3b', sess,
                   os.path.join(prefix, 'Mixed_3b'))
        load_mixed(state_dict, 'mixed_3c', sess,
                   os.path.join(prefix, 'Mixed_3c'))
        load_mixed(state_dict, 'mixed_4b', sess,
                   os.path.join(prefix, 'Mixed_4b'))
        load_mixed(state_dict, 'mixed_4c', sess,
                   os.path.join(prefix, 'Mixed_4c'))
        load_mixed(state_dict, 'mixed_4d', sess,
                   os.path.join(prefix, 'Mixed_4d'))
        load_mixed(state_dict, 'mixed_4e', sess,
                   os.path.join(prefix, 'Mixed_4e'))
        # Here goest to 0.1 max error with tf
        load_mixed(state_dict, 'mixed_4f', sess,
                   os.path.join(prefix, 'Mixed_4f'))

        load_mixed(
            state_dict,
            'mixed_5b',
            sess,
            os.path.join(prefix, 'Mixed_5b'),
            fix_typo=True)
        load_mixed(state_dict, 'mixed_5c', sess,
                   os.path.join(prefix, 'Mixed_5c'))
        load_conv3d(
            state_dict,
            'conv3d_0c_1x1_t',
            sess,
            os.path.join(prefix, 'Logits', 'conv3d_0c_1x1_t'),
            bias=True,
            bn=False)
        self.load_state_dict(state_dict)


def get_conv_params(sess, name, bias=False):
    # Get conv weights
    conv_weights_tensor = sess.graph.get_tensor_by_name(
        os.path.join(name, 'w:0'))
    if bias:
        conv_bias_tensor = sess.graph.get_tensor_by_name(
            os.path.join(name, 'b:0'))
        conv_bias = sess.run(conv_bias_tensor)
    conv_weights = sess.run(conv_weights_tensor)
    conv_shape = conv_weights.shape

    kernel_shape = conv_shape[0:3]
    in_channels = conv_shape[3]
    out_channels = conv_shape[4]

    conv_op = sess.graph.get_operation_by_name(
        os.path.join(name, 'convolution'))
    padding_name = conv_op.get_attr('padding')
    padding = _get_padding(padding_name, kernel_shape)
    all_strides = conv_op.get_attr('strides')
    strides = all_strides[1:4]
    conv_params = [
        conv_weights, kernel_shape, in_channels, out_channels, strides, padding
    ]
    if bias:
        conv_params.append(conv_bias)
    return conv_params


def get_bn_params(sess, name):
    moving_mean_tensor = sess.graph.get_tensor_by_name(
        os.path.join(name, 'moving_mean:0'))
    moving_var_tensor = sess.graph.get_tensor_by_name(
        os.path.join(name, 'moving_variance:0'))
    beta_tensor = sess.graph.get_tensor_by_name(os.path.join(name, 'beta:0'))
    moving_mean = sess.run(moving_mean_tensor)
    moving_var = sess.run(moving_var_tensor)
    beta = sess.run(beta_tensor)
    return moving_mean, moving_var, beta


def _get_padding(padding_name, conv_shape):
    padding_name = padding_name.decode("utf-8")
    if padding_name == "VALID":
        return [0, 0]
    elif padding_name == "SAME":
        # return [math.ceil(int(conv_shape[0])/2), math.ceil(int(conv_shape[1])/2)]
        return [
            math.floor(int(conv_shape[0]) / 2),
            math.floor(int(conv_shape[1]) / 2),
            math.floor(int(conv_shape[2]) / 2)
        ]
    else:
        raise ValueError('Invalid padding name ' + padding_name)


def load_conv3d(state_dict, name_pt, sess, name_tf, bias=False, bn=True):
    # Transfer convolution params
    conv_name_tf = os.path.join(name_tf, 'conv_3d')
    conv_params = get_conv_params(sess, conv_name_tf, bias=bias)
    if bias:
        conv_weights, kernel_shape, in_channels, out_channels, strides, padding, conv_bias = conv_params
    else:
        conv_weights, kernel_shape, in_channels, out_channels, strides, padding = conv_params

    conv_weights_rs = np.transpose(
        conv_weights, (4, 3, 0, 1,
                       2))  # to pt format (out_c, in_c, depth, height, width)
    state_dict[name_pt + '.conv3d.weight'] = torch.from_numpy(conv_weights_rs)
    if bias:
        state_dict[name_pt + '.conv3d.bias'] = torch.from_numpy(conv_bias)

    # Transfer batch norm params
    if bn:
        conv_tf_name = os.path.join(name_tf, 'batch_norm')
        moving_mean, moving_var, beta = get_bn_params(sess, conv_tf_name)

        out_planes = conv_weights_rs.shape[0]
        state_dict[name_pt + '.batch3d.weight'] = torch.ones(out_planes)
        state_dict[name_pt +
                   '.batch3d.bias'] = torch.from_numpy(beta.squeeze())
        state_dict[name_pt
                   + '.batch3d.running_mean'] = torch.from_numpy(moving_mean.squeeze())
        state_dict[name_pt
                   + '.batch3d.running_var'] = torch.from_numpy(moving_var.squeeze())


def load_mixed(state_dict, name_pt, sess, name_tf, fix_typo=False):
    # Branch 0
    load_conv3d(state_dict, name_pt + '.branch_0', sess,
                os.path.join(name_tf, 'Branch_0/Conv3d_0a_1x1'))

    # Branch .1
    load_conv3d(state_dict, name_pt + '.branch_1.0', sess,
                os.path.join(name_tf, 'Branch_1/Conv3d_0a_1x1'))
    load_conv3d(state_dict, name_pt + '.branch_1.1', sess,
                os.path.join(name_tf, 'Branch_1/Conv3d_0b_3x3'))

    # Branch 2
    load_conv3d(state_dict, name_pt + '.branch_2.0', sess,
                os.path.join(name_tf, 'Branch_2/Conv3d_0a_1x1'))
    if fix_typo:
        load_conv3d(state_dict, name_pt + '.branch_2.1', sess,
                    os.path.join(name_tf, 'Branch_2/Conv3d_0a_3x3'))
    else:
        load_conv3d(state_dict, name_pt + '.branch_2.1', sess,
                    os.path.join(name_tf, 'Branch_2/Conv3d_0b_3x3'))

    # Branch 3
    load_conv3d(state_dict, name_pt + '.branch_3.1', sess,
                os.path.join(name_tf, 'Branch_3/Conv3d_0b_1x1'))


























__all__ = ['resnet50', 'resnet101','resnet152', 'resnet200']




class SimResNeXt3DConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,padding=0, dilation=1, groups=1, bias=True):
        super(SimResNeXt3DConv, self).__init__()
        self.mid_channels = in_channels//2*groups
        self.first_conv = nn.Conv3d(
            in_channels, self.mid_channels, 
            kernel_size=(1, 1, 1), stride=(1,1,1), 
            padding=(0, 0, 0), bias=False)
        self.first_bn = nn.BatchNorm3d(self.mid_channels)
        self.mid_conv = nn.Conv3d(
            in_channels=self.mid_channels,
            out_channels=self.mid_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            dilation=1, 
            groups=groups, 
            bias=bias)
        self.mid_bn = nn.BatchNorm3d(self.mid_channels)
        self.last_conv = nn.Conv3d(
            self.mid_channels, out_channels, 
            kernel_size=(1, 1, 1), stride=(1,1,1), 
            padding=(0, 0, 0), bias=False)
        self.last_bn = nn.BatchNorm3d(self.mid_channels)
    def forward(self, x):
        #gpu_tracker.track()
        y = self.first_conv(x)
        y = self.first_bn(y)
        y = self.mid_conv(y)
        y = self.mid_bn(y)
        y = self.last_conv(y)
        out  = self.last_bn(y)
        
        return out

class VideoConv(nn.Module):
    def __init__(self, inplanes, planes,kernel_size=(1, 3, 3), stride=(1,1,1), padding=(0, 0, 0), bias=False):
        super(VideoConv, self).__init__()

        self.fast_conv = nn.Conv3d(
        #self.fast_conv = SimResNeXt3DConv(
            in_channels=inplanes,
            out_channels=planes, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            dilation=1, 
            groups=1, 
            bias=bias)

        self.slow_conv = nn.Conv3d(
        #self.slow_conv = SimResNeXt3DConv(
            in_channels=inplanes,
            out_channels=planes, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding, 
            dilation=1, 
            groups=1, 
            bias=bias)
       
    def forward(self, x):
        out1_slow = []
        if list(x.size())[2]>4:
            div_temp = list(x.size())[2]//4
        else:
            div_temp = 1
        
        # print("x",x.size())
        # print("div_temp",div_temp)
        # print("list(x.size())[0]",list(x.size())[0])
        # print("list(x.size())[1]",list(x.size())[1])
        # print("list(x.size())[2]",list(x.size())[2])
        # print("list(x.size())[3]",list(x.size())[3])
        temp = x[:, :, ::div_temp, :, :]
        for i in range(0, div_temp):
            y = self.slow_conv(temp)
            out1_slow.append(y)
        out1=out1_slow[0]
        for i in range(1,div_temp):
            out1 = torch.cat([out1,out1_slow[i]],2)

        out2 = x
        out2 = self.fast_conv(out2)
        if list(out2.size())[2] == list(out1.size())[2]:
            out = out1 + out2
        else:
            out =  out2
        #out = out1 + out2
        # print("out1",out1.size())
        # print("out2",out2.size())

        
        return out




class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, head_conv=1):
        super(Bottleneck, self).__init__()
        if head_conv == 1:
            self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm3d(planes)
        elif head_conv == 3:
            self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=(1, 1, 1), stride=(1,1,1),bias=False, padding=(0, 0, 0))
            self.bn1 = nn.BatchNorm3d(planes)
        else:
            raise ValueError("Unsupported head_conv!")
        # self.conv2 = SimResNeXt3DConv(planes, planes, kernel_size=(1, 3, 3), stride=(1,stride,stride), padding=(0, 1, 1),groups=32, bias=False)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=(1, 3, 3), stride=(1,stride,stride), padding=(0, 1, 1), bias=False)
        self.bn2 = nn.BatchNorm3d(planes)

        self.conv3 = nn.Conv3d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)

        return out



class ResNetUnit(nn.Module):
    def __init__(self, block=Bottleneck, layers=[3, 4, 6, 3]):
        super(ResNetUnit, self).__init__()

        self.fast_inplanes = 8
        self.fast_conv1 = nn.Conv3d(3, 8, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False)
        self.fast_bn1 = nn.BatchNorm3d(8)
        self.fast_relu = nn.ReLU(inplace=True)
        self.fast_maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.fast_res2 = self._make_layer_fast(block, 8, layers[0], head_conv=3)
        self.fast_res3 = self._make_layer_fast(block, 16, layers[1], stride=2, head_conv=3)
        self.fast_res4 = self._make_layer_fast(block, 32, layers[2], stride=2, head_conv=3)
        self.fast_res5 = self._make_layer_fast(block, 64, layers[3], stride=2, head_conv=3)       
        self.lateral_p1 = nn.Conv3d(8, 8, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))
        self.lateral_res2 = nn.Conv3d(32,32, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))
        self.lateral_res3 = nn.Conv3d(64,64, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))
        self.lateral_res4 = nn.Conv3d(128,128, kernel_size=(5, 1, 1), stride=(8, 1 ,1), bias=False, padding=(2, 0, 0))
        
        self.lateral_connect1 = nn.Conv3d(8, 32, kernel_size=(1, 1, 1), stride=(1, 1 ,1), bias=False, padding=(0, 0, 0))
        self.lateral_connect2 = nn.Conv3d(32,64, kernel_size=(1, 3, 3), stride=(1, 2 ,2), bias=False, padding=(0, 1, 1))
        self.lateral_connect3 = nn.Conv3d(64,128, kernel_size=(1, 3, 3), stride=(1, 2 ,2), bias=False, padding=(0, 1, 1))
    
    def forward(self, input):
        #print("input           ",input.size())
        x = self.fast_conv1(input)
        x = self.fast_bn1(x)
        x = self.fast_relu(x)
        #print("x               ",x.size())
        pool1 = self.fast_maxpool(x)
        #print("pool1           ",pool1.size())
        lateral_p = self.lateral_p1(pool1)
        #print("lateral_p       ",lateral_p.size())
        lateral_connect1 = self.lateral_connect1(lateral_p)
        #print("lateral_connect1",lateral_connect1.size())
        res2 = self.fast_res2(pool1)
        #print("res2            ",res2.size())
        lateral_res2 = self.lateral_res2(res2)
        #print("lateral_res2    ",lateral_res2.size())
        lateral_res2 +=lateral_connect1
        lateral_connect2 = self.lateral_connect2(lateral_res2)  
        #print("lateral_connect2",lateral_connect2.size()) 
        res3 = self.fast_res3(res2)
        #print("res3            ",res3.size())
        lateral_res3 = self.lateral_res3(res3)
        #print("lateral_res3    ",lateral_res3.size())
        lateral_res3 +=lateral_connect2
        lateral_connect3 = self.lateral_connect3(lateral_res3)
        #print("lateral_connect3",lateral_connect3.size())
        res4 = self.fast_res4(res3)
        #print("res4            ",res4.size())
        lateral_res4 = self.lateral_res4(res4)
        #print("lateral_res4    ",lateral_res4.size())
        lateral_res4 +=lateral_connect3
        res5 = self.fast_res5(res4)
        #print("res5            ",res5.size())
        x = nn.AdaptiveAvgPool3d(1)(res5)
        x = x.view(-1, x.size(1))
        return x

    def _make_layer_fast(self, block, planes, blocks, stride=1, head_conv=1):
        downsample = None
        if stride != 1 or self.fast_inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.fast_inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=(1,stride,stride),
                    bias=False), nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(block(self.fast_inplanes, planes, stride, downsample, head_conv=head_conv))
        self.fast_inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.fast_inplanes, planes, head_conv=head_conv))
        return nn.Sequential(*layers)


class MultiVideoNet(nn.Module):
    def __init__(self, block=Bottleneck, layers=[3, 4, 6, 3], class_num=10,dropout=0.5):
        super(MultiVideoNet, self).__init__()
        self.planes = 256*21
        self.ResNet = ResNetUnit(block=block, layers=layers)
        self.ResNet2_1 = ResNetUnit(block=block, layers=layers)
        self.ResNet2_2 = ResNetUnit(block=block, layers=layers)
        self.ResNet4_1 = ResNetUnit(block=block, layers=layers)
        self.ResNet4_2 = ResNetUnit(block=block, layers=layers)
        self.ResNet4_3 = ResNetUnit(block=block, layers=layers)
        self.ResNet8_1 = ResNetUnit(block=block, layers=layers)
        self.ResNet8_2 = ResNetUnit(block=block, layers=layers)
        self.ResNet8_3 = ResNetUnit(block=block, layers=layers)
        self.ResNet8_4 = ResNetUnit(block=block, layers=layers)
        self.ResNet16_1 = ResNetUnit(block=block, layers=layers)    
        self.ResNet16_2 = ResNetUnit(block=block, layers=layers)       
        self.ResNet16_3 = ResNetUnit(block=block, layers=layers)       
        self.ResNet16_4 = ResNetUnit(block=block, layers=layers)       
        self.ResNet16_5 = ResNetUnit(block=block, layers=layers)     
        self.ResNet32_1 = ResNetUnit(block=block, layers=layers)    
        self.ResNet32_2 = ResNetUnit(block=block, layers=layers)       
        self.ResNet32_3 = ResNetUnit(block=block, layers=layers)       
        self.ResNet32_4 = ResNetUnit(block=block, layers=layers)       
        self.ResNet32_5 = ResNetUnit(block=block, layers=layers)   
        self.ResNet32_6 = ResNetUnit(block=block, layers=layers)      
        self.dp = nn.Dropout(dropout)
        self.fc = nn.Linear(self.planes, class_num, bias=False)

    def forward(self, input):
        #fast, lateral = self.FastPath(input[:, :, ::2, :, :])

        fast = self.ResNet(input)
        fast2_1 = self.ResNet2_1(input[:, :, ::2, :, :])
        fast2_2  = self.ResNet2_2(input[:, :, ::2, :, :])
        fast4_1  = self.ResNet4_1(input[:, :, ::4, :, :])
        fast4_2  = self.ResNet4_2(input[:, :, ::4, :, :])
        fast4_3  = self.ResNet4_3(input[:, :, ::4, :, :])
        fast8_1  = self.ResNet8_1(input[:, :, ::8, :, :])
        fast8_2  = self.ResNet8_2(input[:, :, ::8, :, :])
        fast8_3  = self.ResNet8_3(input[:, :, ::8, :, :])
        fast8_4  = self.ResNet8_4(input[:, :, ::8, :, :])
        fast16_1  = self.ResNet16_1(input[:, :, ::16, :, :])
        fast16_2  = self.ResNet16_2(input[:, :, ::16, :, :])
        fast16_3  = self.ResNet16_3(input[:, :, ::16, :, :])
        fast16_4  = self.ResNet16_4(input[:, :, ::16, :, :])
        fast16_5  = self.ResNet16_5(input[:, :, ::16, :, :])
        fast32_1  = self.ResNet32_1(input[:, :, ::32, :, :])
        fast32_2  = self.ResNet32_2(input[:, :, ::32, :, :])
        fast32_3  = self.ResNet32_3(input[:, :, ::32, :, :])
        fast32_4  = self.ResNet32_4(input[:, :, ::32, :, :])
        fast32_5  = self.ResNet32_5(input[:, :, ::32, :, :])
        fast32_6  = self.ResNet32_6(input[:, :, ::32, :, :])
        
        # print("fast",fast.size())
        # print("fast1",fast1.size())
        # print("fast2",fast2.size())
        # print("fast3",fast3.size())
        # print("fast4",fast4.size())
        # print("fast5",fast5.size())
        #slow = self.SlowPath(input[:, :, ::16, :, :], lateral)
        x = torch.cat([
            fast,
            fast2_1,
            fast2_2,
            fast4_1,
            fast4_2,
            fast4_3,
            fast8_1,
            fast8_2,
            fast8_3,
            fast8_4,
            fast16_1,
            fast16_2,
            fast16_3,
            fast16_4,
            fast16_5,
            fast32_1,
            fast32_2,
            fast32_3,
            fast32_4,
            fast32_5,
            fast32_6 ], dim=1)
        #x = torch.cat([fast, fast1, fast2, fast3, fast4, fast5], dim=1)

        # # print("x:",x.size())
        # #x = fast1
        x = self.dp(x)
        x = self.fc(x)
        # # print("x:",x.size())
        return x



def resnet50(**kwargs):
    """Constructs a ResNet-50 model.
    """
    model = MultiVideoNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    #model = SlowFast(Bottleneck, [3, 4, 6, 3], **kwargs)
    return model


def resnet101(**kwargs):
    """Constructs a ResNet-101 model.
    """
    model = MultiVideoNet(Bottleneck, [3, 4, 23, 3], **kwargs)
    return model


def resnet152(**kwargs):
    """Constructs a ResNet-101 model.
    """
    model = MultiVideoNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    return model


def resnet200(**kwargs):
    """Constructs a ResNet-101 model.
    """
    model = MultiVideoNet(Bottleneck, [3, 24, 36, 3], **kwargs)
    return model

if __name__ == "__main__":
    num_classes = 101
    # input_tensor = torch.autograd.Variable(torch.rand(1, 3, 64, 112, 112))
    # model = resnet50(class_num=num_classes)
    # output = model(input_tensor)
    # print(output.size())

**Please feel free to pull a request.**

https://github.com/USTC-Video-Understanding/I3D_Finetune

**Note: ActivityNet v1.3, Kinetics-600, Moments in time, AVA will be used at [ActivityNet challenge 2018](http://activity-net.org/challenges/2018/)**

## Video Classification
Dataset | Paper | Website | Category | #Examples |#Classes | Duration | Organizer | SOTA performance
--------|-------|---------|----------|-----------|---------|----------|-----------|-----------------
UCF101  | [PDF][p1] | [Link][l1] | human action | 13,320 | 101 | <10s | UCF | 98% (DeepMind I3D)
HMDB51  | [PDF][p2] | [Link][l2] | human action | 6,766 | 51 | <10s | Brown | 80.7% (DeepMind I3D)
**ActivityNet v1.3**| [PDF][p8] | [Link][l8] | human activities | ~20,000 | 200 | - | ActivityNet | 8.83% err (iBUG)
**Charades** | [PDF][p4] | [Link][l4] | daily human activities | 9,848 | 157 | - | AI2 | 0.3441 mAP (DeepMind I3D)
**Kinetics** | [PDF][p3] | [Link][l3] | human action | ~500,000 | 600 |  10s  | DeepMind  | -
Sports-1M | [PDF][p5] | [Link][l5] | sports | ~1 million | 478 | 5m36s | Google & Stanford | -
YouTube-8M | [PDF][p6] | [Link][l6] | visual contents | ~7 million | 4716 | 120-500s | Google Cloud | 85% GAP (WILLOW)
FCVID | [PDF][p9] | [Link][l9] | visual contents |  91,223 | 239 | 100s+ | Fudan-Columbia | - 
Something-Something | [PDF][p10] | [Link][l10] | action with objects |  108,499 | 174 | ~4s | TwentyBN | - 
**Moments in Time** | [PDF][p7] | [Link][l7] | action or activity | ~1 million | 339 | 3s | MIT-IBM Watson | -
SLAC | [arXiv][p11] | [Link][l11] | recognition and localization | 520K | 200 | ~30.6s | MIT and Facebook | - 
MTSVRC|
youtube-boundingboxes|

## Temporal Action Detection
Dataset | Paper | Website | #Examples | Organizer | SOTA performance
--------|-------|---------|-----------|-----------|-----------------
THUMOS2014 | [PDF][t1] | [Link][d1] | 9.682 | UCF| -
ActivityNet(v1.3) | [PDF][p8] | [Link][l8] | ~20,000 | ActivityNet| 0.344(SJTU & Columbia )
Broad Video Highlights | - | [Link][d2] | 18000 | Baidu | -

## Spatio-temporally Localized Atomic Visual Actions
Dataset | Paper | Website | #Examples |  #Classes | Organizer | SOTA performance
--------|-------|---------|-----------|-----------|-----------|-----------------
**AVA** | [arXiv][s1] | [Link][t1] | 57.6k | 80 | Google & Berkeley| -

## Hand Gestures in Videos
Dataset | Paper | Website | #Examples |  #Classes | Organizer | SOTA performance
--------|-------|---------|-----------|-----------|-----------|-----------------
Jester | - | [Link][h1]  |  148,092  | 27 | TwentyBN | 95.34%(Ke Yang, NUDT_PDL)

## Video Captioning 
Dataset | Paper | Website | Context | #Examples | Organizer | SOTA performance
--------|-------|---------|----------|-----------|-----------|-----------------
MPII-MD |[PDF][v2]| [Link][c2] | movie | 68,337 clips with 68,375 sentences| MPII | -
MSR-VTT |[PDF][v1]| [Link][c1] | 20 categories| 10,000 clips wth 200,000 sentences| MSR | -
Charades |[PDF][p4]| [Link][l4] | human activity| 9,848 clips wth 27,847 sentences| AI2 | -
Densevid |[PDF][v3]| [Link][c3] | event | 20k clips and 100k sentences | Stanford, ActivityNet | -

## Video Question Answering 
Dataset | Paper | Website | Task | #Examples | Organizer | SOTA performance
--------|-------|---------|----------|-----------|-----------|-----------------
MovieQA |[PDF][q1]| [Link][a1] | question-answering in movies | 408 movies & 14944 QAs| UToronto | -
MarioQA |[PDF][q2]| [Link][a2] | reasoning events in game videos | 187,757 examples with 92,874 QAs| POSTECH | -


[p1]: http://crcv.ucf.edu/papers/UCF101_CRCV-TR-12-01.pdf
[l1]: http://crcv.ucf.edu/data/UCF101.php
[P2]: http://cbcl.mit.edu/publications/ps/Kuehne_etal_iccv11.pdf
[L2]: http://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/
[p3]: https://arxiv.org/abs/1705.06950
[l3]: https://deepmind.com/research/open-source/open-source-datasets/kinetics/
[p4]: https://link.springer.com/chapter/10.1007/978-3-319-46448-0_31
[l4]: http://allenai.org/plato/charades/
[p5]: http://cs.stanford.edu/people/karpathy/deepvideo/deepvideo_cvpr2014.pdf
[l5]: http://cs.stanford.edu/people/karpathy/deepvideo/
[p6]: https://arxiv.org/abs/1609.08675
[l6]: https://research.google.com/youtube8m/
[p7]: http://moments.csail.mit.edu/data/moments_paper.pdf
[l7]: http://moments.csail.mit.edu/
[p8]: https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Heilbron_ActivityNet_A_Large-Scale_2015_CVPR_paper.pdf
[l8]: http://activity-net.org/index.html
[p9]: https://arxiv.org/abs/1502.07209
[l9]: http://bigvid.fudan.edu.cn/FCVID/
[p10]: https://arxiv.org/abs/1706.04261
[l10]: https://www.twentybn.com/datasets/something-something
[p11]: https://arxiv.org/abs/1712.09374
[l11]: http://slac.csail.mit.edu/ 

[t1]: http://crcv.ucf.edu/papers/UCF101_CRCV-TR-12-01.pdf
[d1]: http://crcv.ucf.edu/THUMOS14/download.html
[d2]: http://ai.baidu.com/broad/introduction?dataset=video

[h1]: https://www.twentybn.com/datasets/jester

[s1]: https://arxiv.org/abs/1705.08421
[t1]: https://research.google.com/ava/index.html

[v1]: https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/cvpr16.msr-vtt.tmei_-1.pdf
[c1]: http://ms-multimedia-challenge.com/2017/
[v2]: https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Rohrbach_A_Dataset_for_2015_CVPR_paper.pdf
[c2]: https://www.mpi-inf.mpg.de/departments/computer-vision-and-multimodal-computing/research/vision-and-language/mpii-movie-description-dataset/
[v3]: https://arxiv.org/abs/1705.00754
[c3]: https://cs.stanford.edu/people/ranjaykrishna/densevid/

[q1]: http://movieqa.cs.toronto.edu/static/files/CVPR2016_MovieQA.pdf
[a1]: http://movieqa.cs.toronto.edu/home/
[q2]: https://arxiv.org/abs/1612.01669
[a2]: http://cvlab.postech.ac.kr/research/MarioQA/

