import torch
import torch.nn as nn
import torch.nn.functional as F

class TextCnnModel(nn.Module):
    def __init__(self, config):
        super(TextCnnModel, self).__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.embed, padding_idx=config.n_vocab - 1)
        self.convs = nn.ModuleList()
        self.dropout = nn.Dropout(config.dropout)
        self.fc = nn.Linear(config.num_filters * len(config.filter_sizes), config.num_classes)

    def conv_and_pool(self, x, conv):
        x = F.relu(conv(x)).squeeze(3)
        x = F.max_pool1d(x, x.size(2)).squeeze(2)
        return x

    def forward(self, x):
        out = self.embedding(x[0])
        out = out.unsqueeze(1)
        out = torch.cat([self.conv_and_pool(out, conv) for conv in self.convs], 1)
        out = self.dropout(out)
        out = self.fc(out)
        return out