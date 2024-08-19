import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class FourierEmbedder(nn.Module):
    def __init__(self, num_encoding_functions=10, include_input=True):
        super(FourierEmbedder, self).__init__()
        self.num_encoding_functions = num_encoding_functions
        self.include_input = include_input
        freq_bands = 2.**torch.linspace(0., num_encoding_functions-1, steps=num_encoding_functions)

        self.encoding_functions = [lambda x: x] if include_input else []
        self.encoding_functions += [
            lambda x, freq=freq: torch.sin(freq * x) for freq in freq_bands
        ]
        self.encoding_functions += [
            lambda x, freq=freq: torch.cos(freq * x) for freq in freq_bands
        ]

    def forward(self, x):
        # If input is 1D, add a dimension for compatibility
        if x.dim() == 1:
            x = x.unsqueeze(0)  # Add batch dimension

        # Apply positional encoding
        encoded = torch.cat([fn(x) for fn in self.encoding_functions], dim=-1)
        
        # Remove the added batch dimension if there was none initially
        if encoded.size(0) == 1:
            encoded = encoded.squeeze(0)
        
        return encoded

# Example usage
input_dim = 14
pos_enc = PositionalEncoding(num_encoding_functions=10)
coords = torch.randn(input_dim)  # Example input with dimension 14 and no batch
encoded_coords = pos_enc(coords)
print(encoded_coords.shape)  # Should print torch.Size([294])

        