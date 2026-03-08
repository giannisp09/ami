import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def get_3d_coordinates(num_steps, grid_h, grid_w):
    """
    Creates a mapping of flat indices to (t, h, w) coordinates.
    
    Arguments:
        num_steps (int): Total temporal steps (5 in our case).
        grid_h (int): Number of patches vertically (8 in our case).
        grid_w (int): Number of patches horizontally (8 in our case).
        
    Returns:
        coords (Tensor): A tensor of shape (320, 3) where each row is [t, h, w].
    """
    # We will use torch.meshgrid to create the grid and then stack them.
    steps = torch.arange(num_steps)
    grid_h = torch.arange(grid_h)
    grid_w = torch.arange(grid_w)

    steps, grid_h, grid_w = torch.meshgrid(steps, grid_h, grid_w, indexing='ij')

    grid = torch.stack([steps, grid_h, grid_w], dim=-1)
    print(grid.shape)

    # flatten grid
    grid = grid.flatten(0, 2)
    print(grid.shape)
    

    

    
    return grid

def get_block_indices(coords, start_coord, block_size):
    """
    Finds the flat indices (0-319) of tokens located within a 3D block.

    Args:
        coords (Tensor): Our (320, 3) tensor containing [t, h, w] for each token.
        start_coord (tuple): (t, h, w) of the 'top-left-front' corner of the block.
        block_size (tuple): (dt, dh, dw) showing how many units the block spans.

    Returns:
        selected_indices (Tensor): A 1D tensor of the flat indices that are inside.
    """
    # 1. Unpack our starting points and sizes
    t0, h0, w0 = start_coord
    dt, dh, dw = block_size

    t_coords = coords[:, 0]
    h_coords = coords[:, 1]
    w_coords = coords[:, 2]

    # 2. Create the boundaries (the 'walls' of our box)
    # The box goes from start to (start + size)
    t_mask = (t_coords >= t0) & (t_coords < t0 + dt)
    h_mask = (h_coords >= h0) & (h_coords < h0 + dh)
    w_mask = (w_coords >= w0) & (w_coords < w0 + dw)
    
    
    # 3. Create boolean masks for each dimension (Time, Height, Width)
    # Example for Time: (coords[:, 0] >= t0) & (coords[:, 0] < t0 + dt)

    mask = t_mask & h_mask & w_mask

    # This gives us a list of the 'IDs' for the tokens inside the box
    indices_inside_block = torch.where(mask)[0]

    

    return mask



def apply_mask(tokens, ids_to_keep):
    """
    Physically removes 'masked' tokens from the sequence.
    
    Arguments:
        tokens (Tensor): The full set of embeddings [Batch, 320, 768].
        ids_to_keep (Tensor): The flat indices we want to SAVE.
        
    Returns:
        visible_tokens (Tensor): A shorter sequence [Batch, Len_Context, 768].
    """
    # We need to select the tokens at the specific indices.

    visible_tokens = tokens[:, ids_to_keep, :]
    return visible_tokens

def get_random_start(grid_dim, block_dim):
    # If grid is 8 and block is 3, max start is 5.
    return torch.randint(0, grid_dim - block_dim + 1, (1,)).item()



import torch

class MaskGenerator:
    def __init__(self, grid_dims=(5, 8, 8), min_block_size=(2, 2, 2)):
        self.grid_dims = grid_dims
        self.min_block_size = min_block_size
        self.num_tokens = grid_dims[0] * grid_dims[1] * grid_dims[2]

    def generate(self, coords, batch_size):
        device = coords.device
        
        # 1. Pick a RANDOM block size for this specific batch
        # This ensures all videos in the batch have the SAME shape (tensor-friendly)
        # but every training step is different.
        dt = torch.randint(self.min_block_size[0], self.grid_dims[0] // 2 + 1, (1,)).item()
        dh = torch.randint(self.min_block_size[1], self.grid_dims[1] // 2 + 1, (1,)).item()
        dw = torch.randint(self.min_block_size[2], self.grid_dims[2] // 2 + 1, (1,)).item()
        
        # 2. Generate random starts based on the NEW dynamic size
        t_starts = torch.randint(0, self.grid_dims[0] - dt + 1, (batch_size, 1), device=device)
        h_starts = torch.randint(0, self.grid_dims[1] - dh + 1, (batch_size, 1), device=device)
        w_starts = torch.randint(0, self.grid_dims[2] - dw + 1, (batch_size, 1), device=device)

        # 3. Create the mask
        t_mask = (coords[:, 0] >= t_starts) & (coords[:, 0] < t_starts + dt)
        h_mask = (coords[:, 1] >= h_starts) & (coords[:, 1] < h_starts + dh)
        w_mask = (coords[:, 2] >= w_starts) & (coords[:, 2] < w_starts + dw)
        
        target_mask = t_mask & h_mask & w_mask
        
        return target_mask

if __name__ == "__main__":
    coords = get_3d_coordinates(5, 8, 8)

    start_coord = (0, 0, 0)
    block_size = (1, 2, 2)
    get_block_indices(coords, start_coord, block_size)