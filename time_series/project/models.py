"""Bu veri setine ait MLP, CNN ve GRU mimarileri."""
from torch import nn


class MLP(nn.Module):
    """24 saatlik gecmisten talep tahmini icin MLP."""
    def __init__(self, input_size, output_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size),
        )

    def forward(self, x):
        return self.layers(x)


class TimeSeriesCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 24, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.layers(x)


class TimeSeriesGRU(nn.Module):
    """(batch, 1, saat) girdisinden sonraki saatin talebini tahmin eder."""

    def __init__(self, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # Ortak veri yukleyicisi (batch, kanal, saat) dondurur;
        # GRU ise (batch, saat, ozellik) bekler.
        _, hidden = self.gru(x.transpose(1, 2))
        return self.head(hidden[-1])
