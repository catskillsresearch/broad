import torch

def soft_rank(x, temperature=1.0):
    x_sorted, _ = torch.sort(x, dim=1, descending=True)
    pairwise_diff = x.unsqueeze(2) - x_sorted.unsqueeze(1)
    soft_rank = torch.sigmoid(pairwise_diff / temperature).sum(dim=2)
    return soft_rank

if __name__=="__main__":
    # Create a sample tensor
    x = torch.tensor([[5.0, 2.0, 8.0, 1.0, 3.0],
                      [9.0, 4.0, 6.0, 7.0, 2.0]])
    
    # Apply soft_rank function
    result = soft_rank(x, temperature=0.1)
    
    print("Input tensor:")
    print(x)
    print("\nSoft rank result:")
    print(result)