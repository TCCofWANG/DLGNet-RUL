import torch
from torch import nn
from layers.AGCNN_base import *

class AGCNN_model(nn.Module):
    def __init__(self, args): #input_len, num_nodes, m, rnn_hidden_size-> hidden_dim, dropout, bidirectional, fcn_hidden_dim):
        super(AGCNN_model, self).__init__()
        self.fw = Feature_Weighting(num_feature=args.num_nodes, m=args.m)
        self.bigru = BGRU(num_feature=args.num_nodes, hidden_size=args.hidden_dim, dropout_rate=args.dropout, bidirectional=args.bidirectional)
        self.cnn = CNN(input_len=args.input_length)
        D = 2 if args.bidirectional else 1
        self.fcn = FCN(input_len=args.input_length, hidden_size=args.fcn_hidden_dim, dropout_rate=args.dropout, rnn_final_hidden_size=args.hidden_dim[-1]*D)

    def forward(self, X, idx_x=None):
        X = self.fw(X)
        X = self.bigru(X)
        X = self.cnn(X)
        X = self.fcn(X)
        return None, X
