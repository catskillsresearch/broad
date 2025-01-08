import torch
import torch.nn as nn

class MLPRegressor(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=[1024, 512, 256]):
        super(MLPRegressor, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.model = nn.Sequential(*layers)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, x):
        return self.model(x)

    def predict(self, _X):
        self.model.eval()
        self.model.to(self.device)
        X = torch.FloatTensor(_X)
        X = X.to(self.device).float() 
        with torch.no_grad():
            preds_all = self.forward(X)
        preds_all = preds_all.to("cpu").float().numpy()
        return preds_all
