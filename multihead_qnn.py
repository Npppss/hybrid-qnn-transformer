import math
import torch
import torch.nn as nn

def make_hadamard(n: int) -> torch.Tensor:
    """Membuat matriks Sylvester-Hadamard ternormalisasi ukuran n x n (n harus pangkat 2)."""
    H = torch.tensor([[1.0]])
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)

class ConstrainedMixer(nn.Module):
    """M = Lambda_2 * H * Lambda_1 sesuai Persamaan (1) di paper"""
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("H", make_hadamard(dim))
        self.lambda1 = nn.Parameter(torch.ones(dim))
        self.lambda2 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., D]
        out = x * self.lambda1  # Lambda_1
        out = torch.matmul(out, self.H)  # H
        return out * self.lambda2  # Lambda_2

class QuantumHeadBank(nn.module):
        """
        Simulator Statevector 8-qubit di PyTorch CUDA untuk k heads secara paralel.
        Setiap head menerima d_h = 2 * n_q * L = 64 fitur.
        """
        def __init__(self, k_heads: int, n_qubits: int = 8, n_layers: int = 4, m_obs: int = 64):
            super().__init__()
            self.k = k_heads
            self.nq = n_qubits
            self.L = n_layers
            self.dh = 2 * n_qubits * n_layers #64
            self.m = m_obs

            # Trainable affine encoding: a * x + b (inisialisasi sesuai Appendix A3.2)
            self.enc_a = nn.Parameter(torch.full((k_heads, n_layers, n_qubits, 2), math.pi))
            self.enc_b = nn.Parameter(torch.zeros(k_heads, n_layers, n_qubits, 2))

            # Variational Rx dan Entangler Rzz (open chain: nq - 1 = 7)
            self.theta_rx = nn.Parameter(0.1 * torch.randn(k_heads, n_layers, n_qubits))
            self.gamma_rzz = nn.Parameter(0.1 * torch.randn(k_heads, n_layers, n_qubits - 1))

            # Precompute tanda eigenvalue ZZ (+1 atau -1) untuk semua 2^nq basis state
            state = torch.arange(1 << n_qubits)
            bits = ((state.unsqueeze(1) >> torch.arange(n_qubits)) & 1).float() # [256, 8]
            z_vals = 1 - 2 * bits # |0> -> +1, |1> -> -1
            zz_signs = z_vals[:, :-1] * z_vals[:, 1:] # [256, 7] untuk pasangan tetangga
            self.register_buffer("z_vals", z_vals) # [256, 7]
            self.register_buffer("zz_signs", zz_signs) # [256, 7]

            # Learned Readout per head: [k, d_h, m]
            # Untuk contoh cepat ini, kita gunakan 16 observabel dasar (8 Z + 7 ZZ + 1 I)
            # lalu diproyeksikan (atau kamu bisa perluas ke 64 Pauli X/Y/Z penuh)
            self.n_meas = n_qubits + (n_qubits - 1) + 1 # 8 + 7 + 1 = 16
            self.readout = nn.Parameter(0.1 * torch.randn(k_heads, self.dh, self.n_meas)) # [k, 16, 64]

        def _apply_1q_gate(self, psi: torch.Tensor, q: int, u00, u01, u10, u11):
                # psi: [N, k, 2^nq] -> reshape untuk mengisolasi qubit q
                N, k, _  = psi.shape
                psi = psi.view(N, k, 1 << (self.nq -1 -q), 2, 1 << q) # [N, k, 2^(nq-1-q), 2, 2^q]
                p0, p1 = psi[..., 0, :], psi[..., 1, :] # [N, k, 2^(nq-1-q), 2^q]
                # Broadcast u: [N, k, 1, 1]
                u00, u01 = u00.unsqueeze(-1).unsqueeze(-1), u01.unsqueeze(-1).unsqueeze(-1)
                u10, u11 = u10.unsqueeze(-1).unsqueeze(-1), u11.unsqueeze(-1).unsqueeze(-1)
                new_p0 = u00 * p0 + u01 * p1
                new_p1 = u10 * p0 + u11 * p1
                return torch.stack([new_p0, new_p1], dim=3).view(N, k, 1 << self.nq) # [N, k, 2^nq]
        def forward(self, x: torch.Tensor) -> torch.Tensor:
             # x: [B, T, D] -> flatten ke [N, k, L, nq, 2]
             B, T, D = x.shape
             N = B * T
             x_in = x.reshape(N, self.k, self.L, self.nq, 2) # [N, k, L, nq, 2]
             angles = x_in * self.enc_a.unsqueeze(0) + self.enc_b.unsqueeze(0) # [N, k, L, nq, 2]

             # Inisialisasi |00000000> di CUDA (complex64)
             psi = torch.zeros((N, self.k, 1 << self.nq), dtype=torch.complex64, device=x.device)
             psi[..., 0] = 1.0 + 0.0j # |00000000> state