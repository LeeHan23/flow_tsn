import torch
import math
import warnings

warnings.filterwarnings("ignore")

class Identity(torch.nn.Module):
    def forward(self, input):
        return input


class SegmentConsensus(torch.autograd.Function):

    def __init__(self, consensus_type, dim=1):
        #print(consensus_type)
        #self.consensus_type = consensus_type
        self.test = consensus_type
        self.dim = dim
        self.shape = None
        #print(dim)
        #print(self.consensus_typ== 'avg')

    def forward(self, input_tensor):
        self.shape = input_tensor.size()
        #print(self.test)
        #print(str(self.consensus_typ) == 'avg')
        #if self.consensus_typ == 'avg':
        output = input_tensor.mean(dim=1, keepdim=True)
        #elif self.consensus_typ == 'identity':
        #    output = input_tensor
        #else:
         #   output = None

        return output

    def backward(self, grad_output):
        #if self.consensus_typ == 'avg':
        grad_in = grad_output.expand(self.shape) / float(self.shape[1])
        #elif self.consensus_typ == 'identity':
        #    grad_in = grad_output
        #else:
        #    grad_in = None

        return grad_in


class ConsensusModule(torch.nn.Module):

    def __init__(self, consensus_type, dim=1):
        super(ConsensusModule, self).__init__()
        self.consensus_type = consensus_type if consensus_type != 'rnn' else 'identity'
        self.dim = dim

    def forward(self, input):
        return SegmentConsensus(self.consensus_type, self.dim).apply(input)