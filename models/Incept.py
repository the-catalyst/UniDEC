import torch
import torch.nn as nn
import torch.nn.functional as F
from SimpleSelfAttention import SimpleSelfAttention

class Incept(nn.Module):
    def __init__(self, params, embedding_weights):
        super(Incept, self).__init__()
        
        self.params = params

        conv_stride = 4
        emb_dim = embedding_weights.shape[1]
        hidden_dims = params.hidden_dims
        sequence_length = params.sequence_length
        filter_channels = params.num_filters
        self.filter_sizes = params.filter_sizes
        self.num_filters = len(params.filter_sizes)

        self.lookup = nn.Embedding.from_pretrained(
            torch.from_numpy(embedding_weights), freeze=False, padding_idx = 0
        )
        
        self.conv_layers = nn.ModuleList()

        # self.emb_drop = nn.Dropout(0.2)
        self.conv_drop0 = nn.Dropout(0.25)
        self.conv_drop1 = nn.Dropout(0.25)
        self.conv_drop2 = nn.Dropout(0.25)
        drop_ext = {'WikiSeeAlsoTitles-350K': 0.5, 'AmazonTitles-670K': 0.5, 'WikiTitles-500K': 0.4}
        self.final_drop = nn.Dropout(0.5)
    
        self.conv_layer0 = nn.Conv1d(1, filter_channels, (sequence_length, 1), stride=1)

        for i, fsz in enumerate(self.filter_sizes):
            conv_n = nn.Conv1d(filter_channels, filter_channels, fsz, padding=2*(fsz//conv_stride - 1), stride=conv_stride)
            self.conv_layers.append(conv_n)

        self.conv_layer2 = nn.Conv1d(self.num_filters*filter_channels, filter_channels, 16, stride=conv_stride)

        self.sa_x = SimpleSelfAttention(sequence_length)
        self.sa_cross = SimpleSelfAttention(emb_dim)
        # self.gamma = nn.Parameter(torch.tensor([0.]))

        self.batchnorm0 = nn.BatchNorm1d(filter_channels)
        self.batchnorm1 = nn.BatchNorm1d(self.num_filters*filter_channels)
        self.batchnorm2 = nn.BatchNorm1d(filter_channels)
        self.batchnorm3 = nn.BatchNorm1d(hidden_dims)

        self.l1 = nn.Linear(hidden_dims, hidden_dims)
        self.l2 = nn.Linear(hidden_dims, params.num_labels)

        self.init_weights()
        
    def init_weights(self):
        for i in range(self.num_filters):
            nn.init.xavier_uniform_(self.conv_layers[i].weight)
        
        nn.init.xavier_uniform_(self.conv_layer0.weight)
        nn.init.xavier_uniform_(self.conv_layer2.weight)

        for linlayer in [self.l1, self.l2]:
            nn.init.xavier_uniform_(linlayer.weight)
            nn.init.constant_(linlayer.bias, 0.0)

    def forward(self, x):
        # h_emb = self.emb_drop(self.lookup(x))
        h_emb = self.lookup(x)

        h0_x = self.sa_x(h_emb).permute(0, 2, 1)
        h0_sa = self.sa_cross(h0_x, h_emb.permute(0,2,1)).permute(0, 2, 1)

        h0 = self.batchnorm0(F.relu(torch.squeeze(self.conv_layer0(h0_sa.unsqueeze(1)))))
        h0 = self.conv_drop0(h0) 
        
        h_list = []

        for i in range(len(self.filter_sizes)):
            h_n = self.conv_layers[i](h0)
            h_list.append(h_n)
        
        h1 = self.conv_drop1(self.batchnorm1(F.relu(torch.cat(h_list, 1)))) 
        
        h2 = self.batchnorm2(F.relu(self.conv_layer2(h1)))
        h_f = torch.flatten(h2, 1)
        h2 = self.conv_drop2(h_f)

        h_o = self.batchnorm3(F.relu(self.l1(h2)))
        h_r = self.final_drop(h_o + h_f)
        
        y = self.l2(h_r)
        return y
